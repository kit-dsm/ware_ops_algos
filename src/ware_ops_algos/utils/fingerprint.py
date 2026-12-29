"""Fingerprints that change when the code of an algorithm changes.

The code is only read, not run. A fingerprint covers

- the class and its base classes,
- the functions, classes and constants of the same package that this code names, and those that
  they name in turn,
- the methods and properties that this code uses on other objects, such as ``route.n_picks``. The
  class of the object is not known, so all of this name count, except those of other algorithms.

Comments, docstrings, type hints and formatting do not count. Neither do other packages, nor
algorithms that are passed as an argument. They have their own fingerprint.
"""

import ast
import copy
import hashlib
import importlib
import importlib.util
import inspect
import pkgutil
import symtable
import textwrap
from collections import defaultdict
from collections.abc import Container
from functools import lru_cache
from pathlib import Path

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


@lru_cache(maxsize=None)
def fingerprint(cls: type, *, length: int = 12) -> str:
    """Hash of a class and of everything in its package that it uses."""
    package = _package(cls.__module__.split(".")[0])
    parts = "\x00".join(sorted(package.parts(cls)))
    return hashlib.sha256(parts.encode()).hexdigest()[:length]


class _Normalizer(ast.NodeTransformer):
    """Removes docstrings and type hints. A field of a class stays a field."""

    def _visit_scope(self, node: ast.AST) -> ast.AST:
        if ast.get_docstring(node, clean=False) is not None:
            node.body = node.body[1:]
        self.generic_visit(node)
        node.body = node.body or [ast.Pass()]
        return node

    visit_Module = _visit_scope

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        for part in node.body:
            if isinstance(part, ast.AnnAssign):
                part.annotation = ast.Constant(...)
        # Algorithm[Job, Solution] is a type hint as well.
        node.bases = [base.value if isinstance(base, ast.Subscript) else base for base in node.bases]
        return self._visit_scope(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.returns = None
        return self._visit_scope(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.annotation = None
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST | None:
        self.generic_visit(node)
        if getattr(node.annotation, "value", None) is ...:
            return node
        return ast.Assign([node.target], node.value, lineno=0) if node.value else None


def _global_names(node: ast.AST) -> set[str]:
    """The names in the code of ``node`` that are not its own variables."""
    names = set()
    work = [symtable.symtable(ast.unparse(node), "<code>", "exec")]
    top = work[0]
    while work:
        table = work.pop()
        work += table.get_children()
        names |= {symbol.get_name() for symbol in table.get_symbols()
                  if symbol.is_referenced() and (table is top or symbol.is_global())}
    return names


def _is_self(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and node.id in {"self", "cls"}
            or isinstance(node, ast.Call) and getattr(node.func, "id", None) == "super")


def _attributes(node: ast.AST, methods: Container[str]) -> tuple[set[str], set[str]]:
    """The attributes that the code reads on ``self`` and on other objects."""
    own, other = set(), set()
    for child in ast.walk(node):
        if isinstance(child, ast.Attribute):
            (own if _is_self(child.value) else other).add(child.attr)
        elif isinstance(child, ast.Call):
            if getattr(child.func, "id", None) == "getattr" and isinstance(child.args[1], ast.Constant):
                (own if _is_self(child.args[0]) else other).add(child.args[1].value)
            # self.seed_criterion(orders) calls an object. Classes are created with keywords.
            elif (isinstance(child.func, ast.Attribute) and _is_self(child.func.value)
                  and child.args and child.func.attr not in methods):
                other.add("__call__")
    return own, other


class _Module:
    """The definitions and imports of one file."""

    def __init__(self, name: str, source: str, is_package: bool):
        self.name = name
        self.parent = name if is_package else name.rpartition(".")[0]
        self.definitions = defaultdict(list)  # name -> statements
        self.imports = {}  # name -> (module, name in this module or None)
        self.stars = []
        self._read(_Normalizer().visit(ast.parse(source)).body)

    def _read(self, body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.add_import(node)
            elif isinstance(node, (*FUNCTIONS, ast.ClassDef)):
                self.definitions[node.name].append(node)
            elif isinstance(node, (ast.If, ast.Try, ast.With)):
                for part in ("body", "orelse", "finalbody"):
                    self._read(getattr(node, part, []))
                for handler in getattr(node, "handlers", []):
                    self._read(handler.body)
            else:  # also TABLE["a"] = 1 and TABLE.update(...)
                for child in ast.walk(node):
                    target = child.func if isinstance(child, ast.Call) else child
                    if isinstance(child, ast.Call) or isinstance(getattr(child, "ctx", None), ast.Store):
                        while isinstance(target, (ast.Attribute, ast.Subscript)):
                            target = target.value
                        is_new = isinstance(child, ast.Name)
                        if isinstance(target, ast.Name) and (is_new or target.id in self.definitions):
                            if node not in self.definitions[target.id]:
                                self.definitions[target.id].append(node)

    def add_import(self, node: ast.Import | ast.ImportFrom) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name if alias.asname else alias.name.split(".")[0]
                self.imports[alias.asname or name] = name, None
            return
        module = importlib.util.resolve_name("." * node.level + (node.module or ""), self.parent)
        for alias in node.names:
            if alias.name == "*":
                self.stars.append(module)
            else:
                self.imports[alias.asname or alias.name] = module, alias.name


class _Package:
    """All files of a package and what their code uses."""

    def __init__(self, name: str):
        self.name = name
        self.modules = {}
        self.classes = {}  # (module, name) -> definition
        self.members = defaultdict(list)  # name of a method -> [(class, method)]
        spec = importlib.util.find_spec(name) if name != "__main__" else None
        for folder in map(Path, spec and spec.submodule_search_locations or []):
            for path in sorted(folder.rglob("*.py")):
                parts = path.relative_to(folder).with_suffix("").parts
                is_package = parts[-1] == "__init__"
                self._add(".".join((name, *(parts[:-1] if is_package else parts))),
                          path.read_text(encoding="utf-8"), is_package)
        for key, node in self.classes.items():
            for method in node.body:
                if isinstance(method, FUNCTIONS):
                    self.members[method.name].append((key, method))
        self.bases = {key: [found for base in node.bases if (found := self._class_of(key[0], base))]
                      for key, node in self.classes.items()}
        self.children = defaultdict(list)
        for key, bases in self.bases.items():
            for base in bases:
                self.children[base].append(key)

    def _add(self, name: str, source: str, is_package: bool) -> None:
        module = self.modules[name] = _Module(name, source, is_package)
        for key, nodes in module.definitions.items():
            if isinstance(nodes[-1], ast.ClassDef):
                self.classes[name, key] = nodes[-1]

    def _class_of(self, module: str, base: ast.expr) -> tuple[str, str] | None:
        found = None
        if isinstance(base, ast.Name):
            found = self.find(module, base.id)
        elif isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name):
            holder = self.find(module, base.value.id)
            found = holder and holder[1] is None and self.find(holder[0], base.attr)
        return found if found in self.classes else None

    def find(self, module: str, name: str, seen: frozenset = frozenset()) -> tuple | None:
        """Where a name of a module is defined: (module, name), or (module, None) for a module."""
        if module not in self.modules or (module, name) in seen:
            return None
        seen, file = seen | {(module, name)}, self.modules[module]
        if name in file.definitions:
            return module, name
        if name in file.imports:
            source, original = file.imports[name]
            if original is None:
                return (source, None) if source in self.modules else None
            return self.find(source, original, seen)
        for star in reversed(file.stars):
            if found := self.find(star, name, seen):
                return found
        return (f"{module}.{name}", None) if f"{module}.{name}" in self.modules else None

    def _related(self, key: tuple[str, str], graph: dict) -> set[tuple[str, str]]:
        related, work = set(), [key]
        while work:
            if (current := work.pop()) not in related:
                related.add(current)
                work += graph.get(current, [])
        return related

    def parts(self, cls: type) -> set[str]:
        """The code of a class and of everything it uses."""
        parts, done, work = set(), {}, []  # work: (module, class or None, code)
        used_names = set()
        own = [c for c in cls.__mro__ if c.__module__.split(".")[0] == self.name]
        for c in own:
            if c.__module__ not in self.modules:  # a script or a class of a test
                source = inspect.getsource(inspect.getmodule(c))
                self.modules[c.__module__] = _Module(c.__module__, source, False)
            tree = ast.parse(textwrap.dedent(inspect.getsource(c)))
            work.append((c.__module__, None, _Normalizer().visit(tree).body[0]))
        # The methods of other algorithms do not count, although they have the same names.
        root = (own[-1].__module__, own[-1].__qualname__)
        family = self._related(root, self.children) if root in self.classes else set()

        while work:
            module, owner, node = work.pop()
            if id(node) in done:
                continue
            done[id(node)] = node
            if isinstance(node, ast.ClassDef) and owner:
                node = self._core(node)
            names, (own_attributes, attributes) = _global_names(node), _attributes(node, self.members)
            parts.add(ast.unparse(node))
            for found in [self.find(module, name) for name in names] + self._local_imports(module, node):
                if found and found[1] is None:
                    for attribute in attributes:
                        work += self._definitions(self.find(found[0], attribute), family)
                else:
                    work += self._definitions(found, family)
            if owner:
                work.append((module, owner, self.classes[owner]))
                relatives = self._related(owner, self.bases) | self._related(owner, self.children)
                work += [(key[0], key, method) for name in own_attributes
                         for key, method in self.members.get(name, ()) if key in relatives]
            for name in attributes - used_names:
                work += [(key[0], key, method) for key, method in self.members.get(name, ())
                         if key not in family]
            used_names |= attributes
        return parts

    def _definitions(self, found: tuple | None, family: set) -> list[tuple]:
        if not found or found[1] is None:
            return []
        module, name = found
        if found in family:  # another algorithm that the code names counts as a whole
            return [(key[0], None, self.classes[key]) for key in self._related(found, self.bases)]
        owner = found if found in self.classes else None
        return [(module, owner, node) for node in self.modules[module].definitions[name]]

    def _local_imports(self, module: str, node: ast.AST) -> list[tuple | None]:
        """What the imports inside of a function bring."""
        local = _Module(module, "", False)
        local.parent = self.modules[module].parent
        for child in ast.walk(node):
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                local.add_import(child)
        return [self.find(source, name) if name else (source, None)
                for source, name in local.imports.values()]

    @staticmethod
    def _core(node: ast.ClassDef) -> ast.ClassDef:
        """A class without its methods, except for those like __init__."""
        core = copy.copy(node)
        core.body = [part for part in node.body if not isinstance(part, FUNCTIONS)
                     or part.name.startswith("__")] or [ast.Pass()]
        return core


@lru_cache(maxsize=None)
def _package(name: str) -> _Package:
    return _Package(name)


def import_all(package) -> None:
    """Import every submodule so __subclasses__() sees all algorithms. Skip this
    if your package __init__ already imports them."""
    for m in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
        importlib.import_module(m.name)


def inheritors(base: type) -> set[type]:
    seen: set[type] = set()
    work = [base]
    while work:
        for child in work.pop().__subclasses__():
            if child not in seen:
                seen.add(child)
                work.append(child)
    return seen


def build_map(base: type) -> dict[str, str]:
    """{qualified name -> hash} for every subclass of `base`."""
    return {
        f"{c.__module__}.{c.__qualname__}": fingerprint(c)
        for c in sorted(inheritors(base), key=lambda c: (c.__module__, c.__qualname__))
    }

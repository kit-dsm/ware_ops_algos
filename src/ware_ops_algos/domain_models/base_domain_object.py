from abc import ABC
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass
class BaseDomainObject(ABC, Generic[T]):
    tpe: T

    def get_type_value(self) -> str:
        return str(self.tpe.value)

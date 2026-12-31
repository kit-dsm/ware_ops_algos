from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Any
import yaml


@dataclass
class DataCard:
    """Describes a set of instances for the selection of the algorithms.

    Each part of the warehouse has a type and features. A feature has the name of the field in the domain model. Its
    value is stated if an algorithm depends on it, otherwise it is `True`.
    """
    name: str
    problem_class: str
    objective: str
    layout: dict[str, Any]
    articles: dict[str, Any]
    orders: dict[str, Any]
    resources: dict[str, Any]
    storage: dict[str, Any]
    warehouse_info: dict[str, Any]
    sources: Optional[dict[str, Any]] = None


def load_and_flatten_data_card(card_path: str | Path) -> DataCard:
    with open(card_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    def flatten_domain(domain: dict) -> dict:
        features = {}
        for obj in domain.get("objects", []):
            for feat in obj.get("features", []):
                name = feat["name"]
                if "value" in feat:
                    features[name] = feat["value"]
                else:
                    features[name] = True
            features.update(flatten_domain(obj))
        return features

    def section(domain: dict) -> dict:
        return {
            "type": domain.get("type"),
            "features": flatten_domain(domain),
        }

    return DataCard(
        name=raw.get("name", ""),
        problem_class=raw.get("problem_class", ""),
        objective=raw.get("objective", ""),
        layout=section(raw.get("layout", {})),
        articles=section(raw.get("articles", {})),
        orders=section(raw.get("orders", {})),
        resources=section(raw.get("resources", {})),
        storage=section(raw.get("storage", {})),
        warehouse_info=section(raw.get("warehouse_info", {})),
    )


def save_card_yaml(card: DataCard, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(card.__dict__, f, sort_keys=False)

def load_card_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        dc = yaml.safe_load(f)
    return dc

def build_domain_from_card_path(card_path: str | Path) -> DataCard:
    with open(card_path, "r", encoding="utf-8") as f:
        card = yaml.safe_load(f)
    return card

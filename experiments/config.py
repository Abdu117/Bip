from dataclasses import dataclass, fields
import json
from pathlib import Path
from typing import get_type_hints, Self


@dataclass
class Config:
    name: str
    group: str
    seed: int


    @classmethod
    def from_json(cls, path: str | Path) -> Self:
        """Load a config from a JSON file."""
        with Path(path).open(encoding="utf-8") as file:
            data = json.load(file)

        from .base import Experiment # We avoid cyclic dependencies by importing here

        hints = get_type_hints(cls)
        for field in fields(cls):
            # Load cached experiments from their references, don't touch the rest
            annotation = hints.get(field.name)
            if (
                isinstance(annotation, type)
                and issubclass(annotation, Experiment)
                and isinstance(data.get(field.name), str)
            ):
                data[field.name] = cls._experiment_from_reference(
                    annotation,
                    data[field.name]
                )

        return cls(**data)


    @staticmethod
    def _experiment_from_reference(experiment_type: type, reference: str) -> "Experiment":
        """Load an experiment from its ``group/name:hash`` cache reference."""
        from .base import RESULTS_DIR # We avoid cyclic dependencies by importing here

        path_part, separator, config_hash = reference.rpartition(":")
        if not separator:
            raise ValueError(f"Invalid experiment reference: {reference}")

        group, separator, name = path_part.rpartition("/")
        if not separator:
            raise ValueError(f"Invalid experiment reference: {reference}")

        result_parent = RESULTS_DIR / group / name
        matches = [
            path
            for path in result_parent.iterdir()
            if path.is_dir() and path.name.rsplit("-", 1)[-1] == config_hash
        ] if result_parent.is_dir() else []

        if not matches:
            raise FileNotFoundError(
                f"No cached result found for experiment reference {reference}"
            )

        # Returns the lastest corresponding cached experiment
        return experiment_type.from_json(max(matches) / "config.json")

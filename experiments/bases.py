from abc import abstractmethod
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum, auto
from datetime import datetime
import hashlib
import json
import numpy as np
from pathlib import Path
import random
from typing import get_type_hints, Self, Literal, Final

import torch
from torch.utils.data import DataLoader


RESULTS_DIR = Path(".results")
WEIGHTS_FILE = "weights.pth"
MEASURES_FILE = "measures.json"
CONFIG_FILE = "config.json"

class Log(Enum):
    PRINT = auto()
    MUTE = auto()
    MUTE_IF_CACHED = auto()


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

        # Returns the most recent corresponding cached experiment
        return experiment_type.from_json(max(matches) / "config.json")



class Experiment:
    torch_initialized: bool = False
    device: torch.device

    def __init__(self, config: Config):
        """Store the experiment configuration and initialise its measures container."""
        # Fields to use in child classes
        self.train_loader: DataLoader
        self.test_loader: DataLoader
        self.val_loader: DataLoader | None = None
        self.model: torch.nn.Module
        self.config = config

        # Fields to avoid manipulating in child classes
        self.unique_measures: dict[str, object] = {}
        self.measures: dict[str, list] = {}
        self._result_dir: Path | None = None # Needs to be stored since it contains a timestamp
        self.mute_logs: bool = False
        self.nested_depth: int = 0 # Some experiments execute others when conducted. This field helps with indentation during logging


    @classmethod
    def from_kwargs(cls, **kwargs) -> Self:
        """Create an experiment from its config constructor arguments, by calling its config's ``from_kwargs`` function."""
        config_type = get_type_hints(cls.__init__).get("config")
        return cls(config_type(**kwargs))


    @classmethod
    def from_json(cls, path: str | Path) -> Self:
        """Create an experiment from a cached JSON config file."""
        config_type = get_type_hints(cls.__init__).get("config")
        config = config_type.from_json(path)
        return cls(config)


    @abstractmethod
    def init_dataloaders(self) -> None:
        """Create the training and test dataloaders for the experiment."""
        raise NotImplementedError()
    
    @abstractmethod
    def train_model(self) -> None:
        """Train the experiment's model and log its measures."""
        raise NotImplementedError()
    
    @abstractmethod
    def evaluate_model(self, validation: bool = False) -> float | dict[str, float]:
        """Return the model's accuracy, overall or per class, as a percentage."""
        raise NotImplementedError()

    @abstractmethod
    def init_model(self) -> torch.nn.Module:
        """Create and return the model used by the experiment."""
        raise NotImplementedError()


    @property
    def result_parent(self) -> Path:
        """Directory containing the cached runs of this experiment."""
        return RESULTS_DIR / self.config.group / self.config.name

    @property
    def result_dir(self) -> Path:
        """Directory where the current run is stored."""
        if self._result_dir is None:
            self._result_dir = self.new_result_dir()
        return self._result_dir

    @property
    def weights_path(self) -> Path:
        """Path to the model weights."""
        return self.result_dir / WEIGHTS_FILE

    @property
    def measures_path(self) -> Path:
        """Path to the measures file."""
        return self.result_dir / MEASURES_FILE

    @property
    def config_path(self) -> Path:
        """Path to the configuration file."""
        return self.result_dir / CONFIG_FILE


    def conduct_full(self, log_state: Log = Log.PRINT):
        """Run the experiment and cache it to the disk, or replay the stored results when cached."""
        if not Experiment.torch_initialized:
            Experiment.init_torch()
            Experiment.torch_initialized = True

        self.mute_logs = log_state == Log.MUTE
        self.log(f"Starting experiment '{self.config.name}'. Environment seed: {self.config.seed}.")
        
        self._conduct_nested_experiments(Log.MUTE if self.mute_logs else Log.MUTE_IF_CACHED)

        # Check cache
        cached_exp = False
        cached_dir = self.find_cached_result_dir()
        if cached_dir is not None:
            self._result_dir = cached_dir
            self.refresh_result_dir()
            cached_exp = self.conduct_from_cache()

        will_mute_logs = cached_exp if log_state == Log.MUTE_IF_CACHED else log_state == Log.MUTE
        if log_state == Log.MUTE_IF_CACHED:
            if cached_exp:
                self.log(f"Experiment '{self.config.name}' detected in cache.")
                self.log("")
            else:
                self.log(f"Experiment '{self.config.name}' not detected in cache.")
        self.mute_logs = will_mute_logs

        if cached_exp:
            self.nested_log(f"Experiment '{self.config.name}' detected in cache. Printing stored results:")
            self.log_stored_measures()
            self.log("")
            return

        # Conduct if not cached
        self.seed_environment()

        self.nested_log("Loading datasets...")
        self.init_dataloaders()
        self.nested_log(f"Training samples: {len(self.train_loader.dataset)}")
        self.nested_log(f"Test samples: {len(self.test_loader.dataset)}")
        if self.val_loader is not None:
            self.nested_log(f"Validation samples: {len(self.val_loader.dataset)}")

        self.nested_log("Training model...")
        self.train_model()

        self.record_accuracy("final_test_accuracy")

        self.nested_log("Saving experiment (config, measures, model)...")
        self.save_to_disk()
        self.nested_log("Experiment saved successfully!")
        self.log("")


    def _conduct_nested_experiments(self, log_state: Log) -> None:
        """Run the experiments stored in this experiment's config."""
        def iter(value: Experiment | list | dict) -> None:
            if isinstance(value, Experiment):
                value.nested_depth = self.nested_depth + 1
                value.conduct_full(log_state)
                value.nested_depth = 0
            elif isinstance(value, (list, tuple)):
                for elt in value:
                    iter(elt)
            elif isinstance(value, dict):
                for elt in value.values():
                    iter(elt)

        for field in fields(self.config):
            value = getattr(self.config, field.name)
            iter(value)


    def conduct_from_cache(self) -> bool:
        """Load cached measures, dataloaders and model, returning whether the cache is valid."""
        # Measures
        try:
            with self.measures_path.open(encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(data, dict):
            return False
        self.unique_measures = data.pop("unique_measures", {})
        if not isinstance(self.unique_measures, dict):
            return False
        self.measures = data

        # Dataloaders
        self.init_dataloaders()

        # Model
        self.model = self.init_model()
        state = torch.load(self.weights_path, map_location=Experiment.device)
        self.model.load_state_dict(state)
        self.model.eval()

        return True


    @staticmethod
    def init_torch():
        """Select the computation device and store it on the Experiment class."""
        Experiment.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Using device:", Experiment.device)
        torch.use_deterministic_algorithms(True)


    def seed_environment(self):
        """Seed Python, NumPy and PyTorch for reproducible runs."""
        seed = self.config.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


    @staticmethod
    def config_to_dict(config: Config) -> dict:
        """Convert a config dataclass into a JSON-serialisable dictionary."""
        def value_to_dict(value):
            """Recursively convert a config value into a JSON-serialisable value."""
            if is_dataclass(value):
                return Experiment.config_to_dict(value)

            # Nested experiments are identified by their result path and config
            # hash instead of duplicating their whole config in the parent config.
            if isinstance(value, Experiment):
                return f"{value.config.group}/{value.config.name}:{value.config_hash()}"

            if isinstance(value, (list, tuple)):
                return [value_to_dict(item) for item in value]

            return value

        return {
            field.name: value_to_dict(getattr(config, field.name))
            for field in fields(config)
        }


    def config_hash(self) -> str:
        """Return a short stable hash of the config contents, used to tag results."""
        payload = json.dumps(
            Experiment.config_to_dict(self.config),
            sort_keys=True
        )
        return hashlib.md5(payload.encode("utf-8")).hexdigest()[:10]


    def new_result_dir(self) -> Path:
        """Return a fresh result directory named with the current date and config hash."""
        timestamp = datetime.now().strftime("%y%m%d-%H%M%S")
        return self.result_parent / f"{timestamp}-{self.config_hash()}"


    def find_cached_result_dir(self) -> Path | None:
        """Return the newest cached directory whose hash matches this config, if any."""
        config_hash = self.config_hash()
        config_paths = (
            RESULTS_DIR / self.config.group / self.config.name
        ).glob(f"*-{config_hash}/config.json")
        newest_config = max(config_paths, default=None)

        return newest_config.parent if newest_config is not None else None


    def refresh_result_dir(self) -> Path:
        """Rename the result directory to the current date and return it."""
        result_dir = self.new_result_dir()
        self._result_dir.rename(result_dir)
        self._result_dir = result_dir
        return result_dir


    def log(self, message: str, added_nested_depth: int = 0) -> None:
        """Print a message when logging is not mute."""
        if self.mute_logs:
            return

        nested_depth = self.nested_depth + added_nested_depth
        prefix = ". " + "  " * (nested_depth - 1) if nested_depth >= 1 else ""
        print(prefix + message.replace("\n", "\n" + prefix))

    def nested_log(self, message: str) -> None:
        self.log(message, added_nested_depth=1)


    def record_measure(self, **values: int | float | dict) -> None:
        """Append one value per measure and print the formatted row."""
        if "unique_measures" in values:
            raise ValueError("'unique_measures' is reserved for unique measures.")

        for name, value in values.items():
            self.measures.setdefault(name, []).append(value)

        self.log_formatted_measure(values)

    def record_unique_measure(self, **values: int | float | dict) -> None:
        """Record one value per unique measure and print the formatted set."""
        if "unique_measures" in values:
            raise ValueError("'unique_measures' is reserved for unique measures.")

        for name, value in values.items():
            self.unique_measures[name] = value

        self.log_formatted_measure(values)

    def record_accuracy(self, title: str) -> None:
        """Record and log the model's test accuracy under a title."""
        name = title.lower().replace(" ", "_")
        self.record_unique_measure(**{name: self.evaluate_model()})


    @staticmethod
    def format_value(value) -> str:
        """Return a human-readable representation of a measure value."""
        if isinstance(value, dict):
            return "{" + ", ".join(
                f"{key}: {Experiment.format_value(item)}"
                for key, item in value.items()
            ) + "}"

        if isinstance(value, float):
            return f"{value:.4f}"

        return str(value)


    def log_formatted_measure(self, measure: dict) -> str:
        """Return a one-line, human-readable representation of a measure."""
        parts = []
        for name, value in measure.items():
            label = name.replace("_", " ").capitalize()
            parts.append(f"{label}: {self.format_value(value)}")

        self.log(" | ".join(parts), added_nested_depth=2)


    def log_stored_measures(self) -> None:
        """Print every stored measure using the common formatter."""
        for name, value in self.unique_measures.items():
            self.log_formatted_measure({name: value})

        nb_measures = max(
            (len(values) for values in self.measures.values()),
            default=0
        )

        for index in range(nb_measures):
            measure = {
                name: values[index]
                for name, values in self.measures.items()
                if index < len(values)
            }
            self.log_formatted_measure(measure)


    def save_to_disk(self) -> None:
        """Save the config, measures and model weights to the result directory."""
        # Config
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        with self.config_path.open("w", encoding="utf-8") as file:
            json.dump(Experiment.config_to_dict(self.config), file, indent=4)

        # Measures
        self.measures_path.parent.mkdir(parents=True, exist_ok=True)
        with self.measures_path.open("w", encoding="utf-8") as file:
            json.dump(
                {**self.measures, "unique_measures": self.unique_measures},
                file,
                indent=4,
            )

        # Model
        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            self.model.state_dict(),
            self.weights_path
        )

from dataclasses import dataclass

import torch

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

from experiments import Experiment, Config, MnistPretrained


@dataclass(kw_only=True)
class MnistConfig(Config):
    batch_size: int
    learning_rate: float
    pretrained: MnistPretrained
    all_classes: list[int] # all between 0 and 9
    streamed_classes: list[int] # all between 0 and 9, included in ``all_classes``
    samples_per_class: int
    val_samples_per_class: int = 400
    test_samples_per_class: int = 200


class MnistUsecase(Experiment):
    def __init__(self, config: MnistConfig):
        # For type checking
        super().__init__(config)
        self.config = config

        missing = set(config.streamed_classes) - set(config.all_classes)
        if missing:
            raise ValueError(
                "streamed_classes must be included in all_classes. "
                f"Missing: {sorted(missing)}"
            )

        missing = set(config.pretrained.config.classes_kept) - set(config.all_classes)
        if missing:
            raise ValueError(
                "pretrained classes must be included in all_classes. "
                f"Missing: {sorted(missing)}"
            )


    def init_dataloaders(self):
        """Build disjoint train, validation and test loaders."""
        full_train_dataset, full_test_dataset = self._load_mnist()
        train_dataset, val_dataset = self._training_subsets(full_train_dataset)
        test_dataset = self._test_subset(full_test_dataset)

        self.train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True)
        self.val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False)
        self.test_loader = DataLoader(test_dataset, batch_size=self.config.batch_size, shuffle=False)


    def evaluate_model(self, validation: bool = False) -> float | dict[str, float]:
        """Return validation accuracy if ``validation``, otherwise test accuracy."""
        loader = self.val_loader if validation else self.test_loader

        self.model.eval()

        correct = {label: 0 for label in self.config.all_classes}
        total = {label: 0 for label in self.config.all_classes}

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(Experiment.device)
                labels = labels.to(Experiment.device)

                outputs = self.model(images)
                predictions = outputs.argmax(dim=1)

                for index, label in enumerate(self.config.all_classes):
                    mask = labels == index
                    correct[label] += (predictions[mask] == labels[mask]).sum().item()
                    total[label] += mask.sum().item()

        accuracy = {
            str(label): 100 * correct[label] / total[label]
            for label in self.config.all_classes
            if total[label] > 0
        }

        nb_correct = sum(correct.values())
        nb_total = sum(total.values())
        accuracy["global"] = 100 * nb_correct / nb_total

        return accuracy


    def _load_mnist(self) -> tuple[datasets.MNIST, datasets.MNIST]:
        """Load the MNIST datasets with digit-to-model-index remapping."""
        transform = transforms.ToTensor()
        label_to_index = self._label_to_index()
        target_transform = lambda label: label_to_index[label]

        full_train_dataset = datasets.MNIST(
            root="./.data",
            train=True,
            download=True,
            transform=transform,
            target_transform=target_transform
        )

        full_test_dataset = datasets.MNIST(
            root="./.data",
            train=False,
            download=True,
            transform=transform,
            target_transform=target_transform
        )

        return full_train_dataset, full_test_dataset


    def _label_to_index(self) -> dict[int, int]:
        """Map the model's classes to their contiguous output indices."""
        return {
            label: index
            for index, label in enumerate(self.config.all_classes)
        }


    def _training_subsets(
        self,
        full_train_dataset: datasets.MNIST,
    ) -> tuple[Subset, Subset]:
        """Select disjoint streamed training and validation samples."""
        targets = full_train_dataset.targets

        # Images used by the pretrained experiment are excluded from both splits.
        available = torch.ones(len(targets), dtype=torch.bool)
        available[self.config.pretrained.train_loader.dataset.indices] = False

        train_indices = []
        val_indices = []
        for digit in sorted(set(self.config.all_classes)):
            candidates = torch.where(available & (targets == digit))[0]
            count_train = (
                min(self.config.samples_per_class, len(candidates))
                if digit in self.config.streamed_classes
                else 0
            )
            count_val = self.config.val_samples_per_class

            if count_train + count_val > len(candidates):
                raise ValueError(
                    f"Digit {digit} has only {len(candidates)} available images, "
                    f"but {count_train} training and {count_val} validation are needed."
                )

            generator = torch.Generator().manual_seed(self.config.seed + digit)
            selected = candidates[torch.randperm(len(candidates), generator=generator)]
            train_indices += selected[:count_train].tolist()
            val_indices += selected[count_train:count_train + count_val].tolist()

        return Subset(full_train_dataset, train_indices), Subset(full_train_dataset, val_indices)


    def _test_subset(self, full_test_dataset: datasets.MNIST) -> Subset:
        """Select up to ``test_samples_per_class`` test images per class."""
        targets = full_test_dataset.targets
        test_indices = []
        for digit in sorted(set(self.config.all_classes)):
            candidates = torch.where(targets == digit)[0]
            generator = torch.Generator().manual_seed(self.config.seed + 1000 + digit)
            permutation = torch.randperm(len(candidates), generator=generator)
            count = min(self.config.test_samples_per_class, len(candidates))
            test_indices += candidates[permutation[:count]].tolist()

        return Subset(full_test_dataset, test_indices)

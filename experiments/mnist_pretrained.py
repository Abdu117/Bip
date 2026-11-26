from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

from experiments import Experiment, Config
from models import CNN


@dataclass
class MNISTPretrainedConfig(Config):
    batch_size: int
    epochs: int
    samples_per_class: int
    learning_rate: int


class MNISTPretrained(Experiment):
    # Stores the settings with their MNIST-specific type.
    def __init__(self, config: MNISTPretrainedConfig):
        """For type checking"""
        super().__init__(config)
        self.config = config


    # Creates the training loader (shuffled) and test loader (not shuffled) using the configured batch size.
    def init_dataloaders(self):
        full_train_dataset, test_dataset = MNISTPretrained._load_MNIST()
        train_dataset = self._halve_MNIST(full_train_dataset)

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True
        )

        self.test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False
        )


    # Creates a new model and trains it for the configured epochs (5 in main.py), printing progress after each.
    # Progress is checked on the validation set when there is one, otherwise on the test set.
    def train_model(self):
        self.model, criterion, optimizer = self._init_training_objects()

        for epoch in range(self.config.epochs):
            loss, train_accuracy = self._train_one_epoch(criterion, optimizer)

            if self.val_loader is None:
                check_name, check_accuracy = "Test", self.evaluate_model()
            else:
                check_name, check_accuracy = "Validation", self.evaluate_model(self.val_loader)

            print(
                f"    Epoch [{epoch + 1}/{self.config.epochs}] "
                f"Loss: {loss:.4f} | "
                f"Train Accuracy: {train_accuracy:.2f}% | "
                f"{check_name} Accuracy: {check_accuracy:.2f}%"
            )


    # Returns the percentage of images predicted correctly, taking the highest score as each prediction.
    # Uses the test set unless another loader is given, such as the validation set.
    def evaluate_model(self, loader: DataLoader | None = None) -> float:
        if loader is None:
            loader = self.test_loader

        self.model.eval()

        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(Experiment.device)
                labels = labels.to(Experiment.device)

                outputs = self.model(images)
                predictions = outputs.argmax(dim=1)

                correct += (predictions == labels).sum().item()
                total += labels.size(0)

        accuracy = 100 * correct / total
        return accuracy


    # Loads MNIST into ./.data, downloading it if needed: 60000 training and 10000 test images.
    @staticmethod
    def _load_MNIST() -> tuple[datasets.MNIST, datasets.MNIST]:
        transform = transforms.ToTensor()

        full_train_dataset = datasets.MNIST(
            root="./.data",
            train=True,
            download=True,
            transform=transform
        )

        test_dataset = datasets.MNIST(
            root="./.data",
            train=False,
            download=True,
            transform=transform
        )

        return full_train_dataset, test_dataset


    # Picks samples_per_class random images for each digit in classes (all 10 by default).
    # main.py uses 100 per digit in use case 1 and 3000 per digit in use case 2.
    # The selection depends only on seed + digit, so a given seed always picks the same images.
    def _halve_MNIST(self, full_train_dataset: datasets.MNIST, classes: Iterable[int] = range(10)) -> Subset:
        selected_indices = []

        targets = full_train_dataset.targets

        for digit in classes:
            digit_indices = torch.where(targets == digit)[0]

            # Randomly select 3000 images from this digit
            generator = torch.Generator().manual_seed(self.config.seed + digit)

            selected = digit_indices[
                torch.randperm(
                    len(digit_indices),
                    generator=generator
                )[:self.config.samples_per_class]
            ]

            selected_indices.extend(selected.tolist())

        train_dataset = Subset(
            full_train_dataset,
            selected_indices
        )

        return train_dataset


    # Creates the CNN, the cross-entropy loss, and the Adam optimizer (learning rate 0.001 in main.py).
    def _init_training_objects(self) -> tuple[nn.Module, nn.modules.loss._Loss, optim.Optimizer]:
        model = CNN().to(Experiment.device)

        criterion = nn.CrossEntropyLoss()

        optimizer = optim.Adam(
            model.parameters(),
            lr=self.config.learning_rate
        )

        return model, criterion, optimizer


    # Does one pass over the training data, updating the weights after each batch (64 images in main.py).
    # Returns the average loss and the training accuracy as a percentage.
    def _train_one_epoch(self, criterion: nn.modules.loss._Loss, optimizer: optim.Optimizer) -> tuple[float, float]:
        self.model.train()

        total_loss = 0
        correct = 0
        total = 0

        for images, labels in self.train_loader:
            images = images.to(Experiment.device)
            labels = labels.to(Experiment.device)

            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        accuracy = 100 * correct / total
        avg_loss = total_loss / len(self.train_loader)

        return avg_loss, accuracy

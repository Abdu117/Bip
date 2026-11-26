from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, Subset

from experiments import Experiment, MNISTPretrained, MNISTPretrainedConfig
from models import ExStreamBuffer


@dataclass
class MNISTExStreamConfig(MNISTPretrainedConfig):
    pretrain_classes: list[int]
    stream_classes: list[int]
    stream_samples_per_class: int
    val_samples_per_class: int
    buffer_capacity: int
    stream_learning_rate: float
    eval_every: int
    use_replay: bool  # False gives the paper's "No Buffer" baseline


class MNISTExStream(MNISTPretrained):
    """Pretrains the CNN, freezes its convolutional layers, then keeps training the
    classifier from a stream of unseen samples, one sample at a time."""

    # Stores the settings. The stream loader is created later in init_dataloaders.
    def __init__(self, config: MNISTExStreamConfig):
        """For type checking"""
        super().__init__(config)
        self.config = config
        self.stream_loader: DataLoader


    # Creates the pretraining, stream, validation, and test loaders, using batch size 64 in main.py.
    # Validation uses val_samples_per_class (400 in main.py) training images per digit that are in
    # neither pretraining nor the stream. Picking them last keeps the training data unchanged.
    # Validation and test only cover the digits in this use case: 10000 test images in use case 1
    # and 2948 for 0, 3 -> 6 in use case 2.
    def init_dataloaders(self):
        full_train_dataset, full_test_dataset = MNISTPretrained._load_MNIST()
        pretrain_dataset = self._halve_MNIST(full_train_dataset, self.config.pretrain_classes)

        # Only classes the model is expected to know by the end are validated and tested
        known_classes = sorted(set(self.config.pretrain_classes + self.config.stream_classes))

        stream_dataset = self._select_unused(
            full_train_dataset,
            pretrain_dataset.indices,
            self.config.stream_classes,
            self.config.stream_samples_per_class,
            seed_offset=0
        )
        val_dataset = self._select_unused(
            full_train_dataset,
            pretrain_dataset.indices + stream_dataset.indices,
            known_classes,
            self.config.val_samples_per_class,
            seed_offset=100
        )

        test_indices = torch.where(torch.isin(full_test_dataset.targets, torch.tensor(known_classes)))[0]

        self.train_loader = DataLoader(
            pretrain_dataset,
            batch_size=self.config.batch_size,
            shuffle=True
        )

        self.stream_loader = DataLoader(
            stream_dataset,
            batch_size=self.config.batch_size,
            shuffle=True
        )

        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False
        )

        self.test_loader = DataLoader(
            Subset(full_test_dataset, test_indices.tolist()),
            batch_size=self.config.batch_size,
            shuffle=False
        )


    # Main flow: pretrain, freeze the convolution layers, fill the buffer if replay is on, then learn from the stream.
    # Prints accuracy per digit before and after streaming.
    def train_model(self):
        super().train_model()
        self._print_accuracy_per_class("Accuracy before streaming")

        for parameter in self.model.features.parameters():
            parameter.requires_grad_(False)

        buffer = None
        if self.config.use_replay:
            buffer = ExStreamBuffer(self.config.buffer_capacity)
            self._fill_buffer_from_pretraining_data(buffer)

        self._learn_from_stream(buffer)
        self._print_accuracy_per_class("Accuracy after streaming")


    # Picks samples_per_class random training images for each digit in classes, skipping used_indices.
    # Used for the stream (1000 per digit in use case 1, 2000 in use cases 2 and 3) and validation (400).
    # The selection depends only on seed + seed_offset + digit, so a given seed always picks the same images.
    # Raises an error if a digit doesn't have enough unused images left.
    def _select_unused(
        self,
        full_train_dataset,
        used_indices: list[int],
        classes: list[int],
        samples_per_class: int,
        seed_offset: int
    ) -> Subset:
        targets = full_train_dataset.targets
        unused = torch.ones(len(targets), dtype=torch.bool)
        unused[used_indices] = False

        selected_indices = []
        for digit in classes:
            digit_indices = torch.where((targets == digit) & unused)[0]
            if len(digit_indices) < samples_per_class:
                raise ValueError(
                    f"Digit {digit} has only {len(digit_indices)} unused training images, "
                    f"but {samples_per_class} are needed."
                )

            generator = torch.Generator().manual_seed(self.config.seed + seed_offset + digit)
            selected = digit_indices[
                torch.randperm(
                    len(digit_indices),
                    generator=generator
                )[:samples_per_class]
            ]
            selected_indices.extend(selected.tolist())

        return Subset(full_train_dataset, selected_indices)


    # Passes the pretraining images through the buffer without training, so old digits have prototypes to replay.
    def _fill_buffer_from_pretraining_data(self, buffer: ExStreamBuffer):
        """Old classes need prototypes too, or a new class would have nothing to replay against."""
        for images, labels in self.train_loader:
            for feature, label in zip(self._extract_features(images), labels.tolist()):
                buffer.add(feature, label)


    # Learns from one stream image at a time, training only the classifier (Adam, learning rate 0.0003 in main.py, or 0.0001 without a buffer in use cases 2 and 3).
    # With a buffer it stores the image and replays all prototypes; without one it trains on that image alone.
    # Prints validation accuracy every eval_every images: 2000 in use case 1 and 500 in use cases 2 and 3.
    def _learn_from_stream(self, buffer: ExStreamBuffer | None):
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(
            self.model.classifier.parameters(),
            lr=self.config.stream_learning_rate
        )

        seen = 0
        for images, labels in self.stream_loader:
            features = self._extract_features(images)
            labels = labels.to(Experiment.device)

            for feature, label in zip(features, labels):
                if buffer is None:
                    self._update_classifier(feature.unsqueeze(0), label.unsqueeze(0), criterion, optimizer)
                else:
                    buffer.add(feature, label.item())
                    self._rehearse(buffer, criterion, optimizer)

                seen += 1
                if seen % self.config.eval_every == 0:
                    print(
                        f"    Stream samples seen: {seen} | "
                        f"Validation Accuracy: {self.evaluate_model(self.val_loader):.2f}%"
                    )


    # Replays every stored prototype once in random order, in groups of up to 64 in main.py.
    # At most that is 500 prototypes in use case 1 (10 digits x 50) and 1000 in use cases 2 and 3 (10 digits x 100).
    def _rehearse(self, buffer: ExStreamBuffer, criterion: nn.modules.loss._Loss, optimizer: optim.Optimizer):
        """Replays every stored prototype once, in random order."""
        prototypes, labels = buffer.all_prototypes()
        order = torch.randperm(len(labels), device=labels.device)

        for batch in order.split(self.config.batch_size):
            self._update_classifier(prototypes[batch], labels[batch], criterion, optimizer)


    # Does one training step on the classifier layers using the given features and labels.
    def _update_classifier(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        criterion: nn.modules.loss._Loss,
        optimizer: optim.Optimizer
    ):
        optimizer.zero_grad()
        loss = criterion(self.model.classifier(features), labels)
        loss.backward()
        optimizer.step()


    # Turns images into feature vectors of 1568 numbers using the frozen convolution layers.
    def _extract_features(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.model.features(images.to(Experiment.device)).flatten(1)


    # Prints the test accuracy of each digit in the test set, for example 6: 98.75%.
    def _print_accuracy_per_class(self, title: str):
        self.model.eval()

        correct = torch.zeros(10)
        total = torch.zeros(10)

        with torch.no_grad():
            for images, labels in self.test_loader:
                predictions = self.model(images.to(Experiment.device)).argmax(dim=1).cpu()

                for digit in labels.unique():
                    is_digit = labels == digit
                    correct[digit] += (predictions[is_digit] == digit).sum()
                    total[digit] += is_digit.sum()

        per_class = " | ".join(
            f"{digit}: {100 * correct[digit] / total[digit]:.2f}%"
            for digit in range(10) if total[digit] > 0
        )
        print(f"  {title}: {per_class}")

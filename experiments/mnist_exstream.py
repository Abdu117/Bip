from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from experiments import Experiment, MnistUsecase, MnistConfig
from models import MnistCnn, ExStream


@dataclass
class MnistExStreamConfig(MnistConfig):
    buffer_size_per_class: int # 0 disables replay
    rehearsal_batch_size: int


class MnistExStream(MnistUsecase):
    """ExStream on the shared pretrained CNN.

    Freezes the convolutional features and trains only the classifier from the
    unseen streamed samples, one sample at a time.
    """

    def __init__(self, config: MnistExStreamConfig):
        super().__init__(config)
        self.config = config
        self.model: ExStream


    def init_model(self) -> ExStream:
        """Adapt the pretrained backbone and wrap it in ExStream."""
        return ExStream(
            MnistCnn.from_cnn(
                self.config.pretrained.model,
                new_classes=self.config.all_classes,
            ),
            buffer_size_per_class=self.config.buffer_size_per_class,
            rehearsal_batch_size=self.config.rehearsal_batch_size,
        ).to(Experiment.device)


    def train_model(self):
        """Fill the buffer, then learn from the stream one batch at a time."""
        self.model, criterion, optimizer = self._init_training_objects()

        if self.config.buffer_size_per_class > 0:
            self.nested_log("Filling the ExStream buffer from pretraining data...")
            self._fill_buffer_from_pretraining_data()

        initial_accuracy = self.evaluate_model()
        self.nested_log(f"Number of batches: {len(self.train_loader)}")
        self.nested_log(f"Initial test accuracy: {self.format_value(initial_accuracy)}")

        for batch, (images, labels) in enumerate(self.train_loader, start=1):
            images = images.to(Experiment.device)
            labels = labels.to(Experiment.device)
            loss, train_accuracy = self._train_on_batch(criterion, optimizer, images, labels)

            self.record_measure(
                batch=batch,
                loss=loss,
                train_accuracy=train_accuracy,
                test_accuracy=self.evaluate_model(),
                buffer_length=self.model.buffer_length,
            )


    def _init_training_objects(
        self,
    ) -> tuple[ExStream, nn.modules.loss._Loss, optim.Optimizer]:
        """Create the ExStream model, loss function and classifier optimizer."""
        model = self.init_model()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.trainable_parameters(), lr=self.config.learning_rate)
        return model, criterion, optimizer


    def _train_on_batch(
        self,
        criterion: nn.modules.loss._Loss,
        optimizer: optim.Optimizer,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[float, dict[str, float]]:
        """Process one stream batch, one sample at a time, and return its measures."""
        features = self.model.extract_features(images)

        with torch.no_grad():
            predictions = self.model.classify(features).argmax(dim=1)

        total_loss = 0.0
        self.model.train()

        for feature, label in zip(features, labels):
            feature = feature.unsqueeze(0)
            label = label.unsqueeze(0)

            if self.config.buffer_size_per_class > 0:
                self.model.add_to_buffer(feature, label)
                loss = 0.0
                for replay_features, replay_labels in self.model.rehearsal_batches():
                    loss = self._update(
                        replay_features,
                        replay_labels,
                        criterion,
                        optimizer,
                    )
                total_loss += loss
            else:
                total_loss += self._update(
                    feature,
                    label,
                    criterion,
                    optimizer,
                )

        train_accuracy = {}
        for index in torch.unique(labels).tolist():
            mask = labels == index
            train_accuracy[str(self.config.all_classes[index])] = (
                100 * (predictions[mask] == labels[mask]).sum().item()
                / mask.sum().item()
            )
        train_accuracy["global"] = (
            100 * (predictions == labels).sum().item() / labels.size(0)
        )

        return total_loss / len(labels), train_accuracy


    def _update(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        criterion: nn.modules.loss._Loss,
        optimizer: optim.Optimizer,
    ) -> float:
        """Run one classifier update and return its loss."""
        optimizer.zero_grad()
        loss = criterion(self.model.classify(features), labels)
        loss.backward()
        optimizer.step()
        return loss.item()


    def _fill_buffer_from_pretraining_data(self) -> None:
        """Store prototypes of the pretraining images before streaming starts."""
        full_train_dataset = self.train_loader.dataset.dataset
        pretrained_indices = self.config.pretrained.train_loader.dataset.indices
        loader = DataLoader(
            Subset(full_train_dataset, pretrained_indices),
            batch_size=self.config.rehearsal_batch_size,
            shuffle=True,
        )

        for images, labels in loader:
            features = self.model.extract_features(images)
            self.model.add_to_buffer(features, labels)

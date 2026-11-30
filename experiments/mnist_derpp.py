from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from experiments import Experiment, MnistUsecase, MnistConfig
from models import MnistCnn, Der


@dataclass
class MnistDerppConfig(MnistConfig):
    buffer_size: int
    alpha: float
    beta: float
    prefill: bool = field(default=False, kw_only=True)


class MnistDerpp(MnistUsecase):
    def __init__(self, config: MnistDerppConfig):
        # For type checking and Experiment.from_kwargs
        super().__init__(config)
        self.config = config
        self.model: Der


    def init_model(self) -> nn.Module:
        """Adapt the pretrained backbone to the model class set and wrap it in DER++."""
        backbone = MnistCnn.from_cnn(
            self.config.pretrained.model,
            new_classes=self.config.all_classes,
        ).to(Experiment.device)

        return Der(backbone, self.config.buffer_size).to(Experiment.device)


    def train_model(self):
        """Train and log the measures of each batch."""
        self.model, criterion, optimizer = self._init_training_objects()

        if self.config.prefill:
            self._prefill_replay_buffer()

        initial_accuracy = self.evaluate_model()
        self.nested_log(f"Number of batches: {len(self.train_loader)}")
        self.nested_log(f"Initial test accuracy: {self.format_value(initial_accuracy)}")

        for batch, (images, labels) in enumerate(self.train_loader, start=1):
            loss, train_accuracy = self._train_on_batch(
                criterion, optimizer, images, labels
            )

            test_accuracy = self.evaluate_model()
            buffer_length = self.model.buffer_length

            self.record_measure(
                batch=batch,
                loss=loss,
                train_accuracy=train_accuracy,
                test_accuracy=test_accuracy,
                buffer_length=buffer_length
            )


    def _prefill_replay_buffer(self) -> None:
        """Seed the reservoir with random samples from the pretrained classes."""
        classes = self.config.pretrained.config.classes_kept
        if self.config.buffer_size <= 0 or not classes:
            return

        count = max(1, self.config.buffer_size // len(classes))
        samples = self._pretrained_samples(count)
        if not samples:
            return

        images = torch.stack([image for image, _ in samples])
        images = images.to(Experiment.device)
        labels = torch.tensor(
            [label for _, label in samples],
            dtype=torch.long,
            device=Experiment.device,
        )

        with torch.no_grad():
            logits = self.model(images)

        self.model.add_to_buffer(images, labels, logits)


    def _init_training_objects(self) -> tuple[nn.Module, nn.modules.loss._Loss, optim.Optimizer]:
        """Create the model, loss function and optimizer for training."""
        model = self.init_model()

        criterion = nn.CrossEntropyLoss()

        optimizer = optim.Adam(
            model.parameters(),
            lr=self.config.learning_rate
        )

        return model, criterion, optimizer


    def _train_on_batch(
        self,
        criterion: nn.modules.loss._Loss,
        optimizer: optim.Optimizer,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[float, dict[str, float]]:
        """Run one optimisation step and return loss and accuracy."""
        self.model.train()

        images = images.to(Experiment.device)
        labels = labels.to(Experiment.device)

        optimizer.zero_grad()

        outputs = self.model(images)
        loss = criterion(outputs, labels)

        # DER++ Algorithm 2 samples two independent replay batches, one for
        # logit distillation (alpha) and one for replay cross-entropy (beta).
        if self.config.alpha != 0:
            replay_mse = self.model.sample_buffer(images.size(0))
            if replay_mse is not None:
                replay_images, _, replay_logits = replay_mse
                current_replay_logits = self.model(replay_images)
                loss = loss + self.config.alpha * F.mse_loss(
                    current_replay_logits,
                    replay_logits,
                )

        if self.config.beta != 0:
            replay_ce = self.model.sample_buffer(images.size(0))
            if replay_ce is not None:
                replay_images, replay_labels, _ = replay_ce
                current_replay_logits = self.model(replay_images)
                loss = loss + self.config.beta * criterion(
                    current_replay_logits,
                    replay_labels,
                )

        loss.backward()
        optimizer.step()

        # Store the logits computed before the update
        self.model.add_to_buffer(images, labels, outputs.detach())

        predictions = outputs.argmax(dim=1)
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

        return loss.item(), train_accuracy

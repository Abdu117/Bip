from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from experiments import Experiment, MnistUsecase, MnistConfig
from models import MnistCnn


@dataclass
class MnistEwcConfig(MnistConfig):
    ewc_lambda: float
    fisher_samples: int


class MnistEwc(MnistUsecase):
    """Elastic Weight Consolidation on top of the shared pretrained CNN.

    Before every training step on the streamed classes, the loss
    gets the EWC penalty

        (ewc_lambda / 2) * sum(fisher * (weight - anchor) ** 2)

    so the weights that mattered for the pretrained classes are expensive to
    move, while weights that are irrelevant for them stay free to change.
    """

    def __init__(self, config: MnistEwcConfig):
        # For type checking and Experiment.from_kwargs
        super().__init__(config)
        self.config = config

        # Filled by _compute_fisher() when ewc_lambda > 0
        self.fisher: dict[str, torch.Tensor] = {}
        self.anchor: dict[str, torch.Tensor] = {}


    def init_model(self) -> nn.Module:
        """Adapt the pretrained backbone to the model class set."""
        return MnistCnn.from_cnn(
            self.config.pretrained.model,
            new_classes=self.config.all_classes,
        ).to(Experiment.device)


    def train_model(self):
        """Estimate the Fisher information, then train with the EWC penalty."""
        self.model, criterion, optimizer = self._init_training_objects()

        if self.config.ewc_lambda > 0:
            self.nested_log("Computing Fisher information...")
            self._compute_fisher()

        initial_accuracy = self.evaluate_model()
        self.nested_log(f"Number of batches: {len(self.train_loader)}")
        self.nested_log(f"Initial test accuracy: {self.format_value(initial_accuracy)}")

        for batch, (images, labels) in enumerate(self.train_loader, start=1):
            loss, train_accuracy, penalty = self._train_on_batch(criterion, optimizer, images, labels)
            self.record_measure(
                batch=batch,
                loss=loss,
                train_accuracy=train_accuracy,
                test_accuracy=self.evaluate_model(),
                ewc_penalty=penalty,
            )


    def _init_training_objects(self):
        """Create the model, loss function and optimizer for training."""
        model = self.init_model()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=self.config.learning_rate)
        return model, criterion, optimizer


    def _compute_fisher(self) -> None:
        """Estimate the Fisher information on the pretrained model and map it.

        The Fisher is measured before the output head is extended, so the rows
        of new classes are not anchored to their random initialisation.
        """
        base_model = self.config.pretrained.model
        parameters = list(base_model.named_parameters())

        base_fisher = {name: torch.zeros_like(p) for name, p in parameters}
        base_anchor = {name: p.detach().clone() for name, p in parameters}
        loader = DataLoader(self.config.pretrained.train_loader.dataset, batch_size=1, shuffle=True)

        base_model.eval()
        count = 0
        for images, _ in loader:
            base_model.zero_grad()
            log_probs = F.log_softmax(base_model(images.to(Experiment.device)), dim=1)
            # torch.multinomial is not deterministic on CUDA, so sample on CPU
            label = torch.multinomial(log_probs.exp().detach().cpu(), 1).item()
            (-log_probs[0, label]).backward()

            for name, parameter in parameters:
                if parameter.grad is not None:
                    base_fisher[name] += parameter.grad ** 2
            count += 1
            if count >= self.config.fisher_samples:
                break

        for name in base_fisher:
            base_fisher[name] /= max(count, 1)
        base_model.zero_grad()

        self.fisher, self.anchor = self._map_to_adapted_model(base_fisher, base_anchor)


    def _map_to_adapted_model(
        self,
        base_fisher: dict[str, torch.Tensor],
        base_anchor: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Move Fisher/anchor from the pretrained head to the extended head.

        New-class rows keep a zero Fisher, so the penalty does not constrain them.
        """
        pretrained_classes = self.config.pretrained.config.classes_kept
        class_to_index = {label: index for index, label in enumerate(self.config.all_classes)}

        fisher: dict[str, torch.Tensor] = {}
        anchor: dict[str, torch.Tensor] = {}

        for name, parameter in self.model.named_parameters():
            base_values = base_fisher[name]

            if base_values.shape == parameter.shape:
                fisher[name] = base_values.clone()
                anchor[name] = base_anchor[name].clone()
                continue

            new_indices = [class_to_index[label] for label in pretrained_classes]
            mapped_fisher = torch.zeros_like(parameter)
            mapped_fisher[new_indices] = base_values
            mapped_anchor = parameter.detach().clone()
            mapped_anchor[new_indices] = base_anchor[name]
            fisher[name], anchor[name] = mapped_fisher, mapped_anchor

        return fisher, anchor


    def _ewc_penalty(self) -> torch.Tensor:
        """Penalise movements of weights that were important for the old task."""
        return sum(
            (self.fisher[name] * (parameter - self.anchor[name]) ** 2).sum()
            for name, parameter in self.model.named_parameters()
        )


    def _train_on_batch(
        self,
        criterion: nn.modules.loss._Loss,
        optimizer: optim.Optimizer,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[float, dict[str, float], float]:
        """Run one optimisation step and return loss, accuracy and penalty."""
        self.model.train()

        images = images.to(Experiment.device)
        labels = labels.to(Experiment.device)

        optimizer.zero_grad()

        outputs = self.model(images)
        loss = criterion(outputs, labels)

        penalty = torch.zeros((), device=Experiment.device)
        if self.config.ewc_lambda > 0:
            penalty = self._ewc_penalty()
            loss += (self.config.ewc_lambda / 2) * penalty

        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=1)
        train_accuracy = {}
        for index in torch.unique(labels).tolist():
            mask = labels == index
            train_accuracy[str(self.config.all_classes[index])] = 100 * (predictions[mask] == labels[mask]).sum().item() / mask.sum().item()

        train_accuracy["global"] = 100 * (predictions == labels).sum().item() / labels.size(0)

        return loss.item(), train_accuracy, float(penalty.detach())

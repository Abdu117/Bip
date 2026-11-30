from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from experiments import Experiment, MnistUsecase, MnistConfig
from models import MnistCnn
from models.o2s_a2er import O2sA2er


@dataclass
class MnistO2sA2erConfig(MnistConfig):
    fifo_size: int
    rs_size: int
    alpha_0: float
    beta_0: float
    rho: float
    priority_smoothing: float
    aux_learning_rate: float
    q_values: list[float]
    rejection_probability: float


class MnistO2sA2er(MnistUsecase):
    def __init__(self, config: MnistO2sA2erConfig):
        # For type checking and Experiment.from_kwargs
        super().__init__(config)
        self.config = config
        self.model: O2sA2er


    def init_model(self) -> nn.Module:
        """Adapt the pretrained backbone and wrap it in the O2S/A2ER model."""
        backbone = MnistCnn.from_cnn(
            self.config.pretrained.model,
            new_classes=self.config.all_classes,
        ).to(Experiment.device)
        return O2sA2er(
            backbone,
            self.config.fifo_size,
            self.config.rs_size,
            self.config.q_values,
            self.config.rejection_probability,
        ).to(Experiment.device)


    def train_model(self):
        """Train and log the measures of each batch."""
        self.model, criterion, optimizer = self._init_training_objects()
        self._alpha_raw = self._inverse_softplus(self.config.alpha_0)
        self._beta_logit = self._logit(self.config.beta_0)
        self._delta_q: float | None = None

        initial_accuracy = self.evaluate_model()
        self.nested_log(f"Number of batches: {len(self.train_loader)}")
        self.nested_log(f"Initial test accuracy: {self.format_value(initial_accuracy)}")

        for batch, (images, labels) in enumerate(self.train_loader, start=1):
            loss, train_accuracy = self._train_on_batch(criterion, optimizer, images, labels)
            self.record_measure(
                batch=batch,
                loss=loss,
                train_accuracy=train_accuracy,
                test_accuracy=self.evaluate_model(),
                buffer_length=self.model.buffer_length,
                alpha=self._alpha(),
                beta=self._beta(),
                delta_q=self._delta_q or 0.0,
            )


    def _init_training_objects(self):
        """Create the model, loss function and optimizer for training."""
        model = self.init_model()
        return model, nn.CrossEntropyLoss(), optim.Adam(
            model.parameters(), lr=self.config.learning_rate
        )


    @staticmethod
    def _inverse_softplus(value: float) -> float:
        return math.log(math.expm1(max(value, 1e-8)))


    @staticmethod
    def _logit(value: float) -> float:
        value = min(max(value, 1e-6), 1 - 1e-6)
        return math.log(value / (1 - value))


    def _alpha(self) -> float:
        return float(F.softplus(torch.tensor(self._alpha_raw)))


    def _beta(self) -> float:
        return float(torch.sigmoid(torch.tensor(self._beta_logit)))


    def _update_adaptation(self, ce_rs, ce_fifo, delta_rs, delta_q) -> tuple[float, float]:
        """Auto-tune alpha and beta from the two A2ER constraints."""
        beta = self._beta()
        ce_difference = float(ce_rs.detach() - ce_fifo.detach())
        delta_difference = float(delta_rs.detach() - delta_q)

        self._beta_logit = min(max(
            self._beta_logit + self.config.aux_learning_rate * ce_difference * beta * (1 - beta),
            -10,
        ), 10)
        self._alpha_raw = min(max(
            self._alpha_raw + self.config.aux_learning_rate * delta_difference
            * float(torch.sigmoid(torch.tensor(self._alpha_raw))),
            -10,
        ), 10)

        return self._alpha(), self._beta()


    def _correct_replay(self, rs_outputs, rs_logits, refs) -> tuple[torch.Tensor, float]:
        """Adapt delta_q, correct old logits and update replay priorities."""
        delta = 0.5 * ((rs_outputs - rs_logits) ** 2).mean(dim=1)
        quantile = float(torch.quantile(delta.detach(), self.config.rho))
        gamma = min(1.0, len(refs) / max(1, self.model.rs_capacity))
        self._delta_q = (
            quantile if self._delta_q is None
            else (1 - gamma) * self._delta_q + gamma * quantile
        )

        delta_q = max(self._delta_q, 1e-8)
        delta_bar = delta_q / max(self.config.rho, 1e-6)
        eta = 1 - (
            (delta.detach().clamp(delta_q, delta_bar) - delta_q)
            / (delta_bar - delta_q + 1e-8)
        )
        rates = 1 - torch.sqrt(
            (eta * delta.detach() + (1 - eta) * delta_q) / (delta.detach() + 1e-8)
        )
        rates = torch.where(
            delta.detach() > delta_q, rates, torch.zeros_like(rates)
        ).clamp(0, 1)

        corrected = (
            (1 - rates).unsqueeze(1) * rs_logits
            + rates.unsqueeze(1) * rs_outputs.detach()
        )
        self.model.update_rs(
            refs, corrected, rates, self.config.priority_smoothing
        )
        return delta.mean(), delta_q


    def _train_on_batch(self, criterion, optimizer, images, labels) -> tuple[float, dict[str, float]]:
        """Run one optimisation step and return loss and accuracy."""
        self.model.train()
        images = images.to(Experiment.device)
        labels = labels.to(Experiment.device)
        optimizer.zero_grad()

        outputs = self.model(images)
        self.model.add_to_buffer(images, labels, outputs.detach())

        fifo = self.model.sample_fifo(images.size(0))
        if fifo is None:
            loss = criterion(outputs, labels)
        else:
            ce_fifo = criterion(self.model(fifo[0]), fifo[1])
            rs = self.model.sample_rs(images.size(0))
            if rs is None:
                loss = ce_fifo
            else:
                rs_inputs, rs_labels, rs_logits, refs = rs
                rs_outputs = self.model(rs_inputs)
                ce_rs = criterion(rs_outputs, rs_labels)
                delta_rs, delta_q = self._correct_replay(rs_outputs, rs_logits, refs)
                alpha, beta = self._update_adaptation(ce_rs, ce_fifo, delta_rs, delta_q)
                loss = (1 - beta) * ce_fifo + beta * ce_rs + alpha * delta_rs

        loss.backward()
        optimizer.step()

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

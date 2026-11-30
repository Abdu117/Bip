from collections import deque
from dataclasses import dataclass, field
import math
import random

import torch
import torch.nn as nn


@dataclass
class O2sReservoir:
    """One reservoir layer of the O2S memory."""

    capacity: int
    q: float
    inputs: list[torch.Tensor] = field(default_factory=list)
    labels: list[torch.Tensor] = field(default_factory=list)
    logits: list[torch.Tensor] = field(default_factory=list)
    priorities: list[float] = field(default_factory=list)
    seen: int = 0


    def __len__(self) -> int:
        return len(self.inputs)


class O2sA2er(nn.Module):
    """A2ER learner with a plural O2S reservoir memory."""

    def __init__(
        self,
        backbone: nn.Module,
        fifo_size: int,
        rs_size: int,
        q_values: list[float],
        rejection_probability: float,
    ):
        super().__init__()

        if not q_values:
            raise ValueError("q_values must contain at least one value")
        if not 0 <= rejection_probability <= 1:
            raise ValueError("rejection_probability must be in [0, 1]")

        self.backbone = backbone
        self.fifo_size = fifo_size
        self.fifo_inputs: deque[torch.Tensor] = deque()
        self.fifo_labels: deque[torch.Tensor] = deque()
        self.fifo_logits: deque[torch.Tensor] = deque()

        self.rejection_probability = rejection_probability
        self.epsilon = 1e-5
        self.nu = (
            0.0 if rejection_probability == 0
            else -math.log(1 - math.sqrt(1 - rejection_probability)) / math.log(2)
        )

        base, remainder = divmod(rs_size, len(q_values))
        self.layers = [
            O2sReservoir(base + int(index < remainder), q)
            for index, q in enumerate(q_values)
        ]


    @property
    def fifo_length(self) -> int:
        return len(self.fifo_inputs)


    @property
    def buffer_length(self) -> int:
        return self.fifo_length + sum(len(layer) for layer in self.layers)


    @property
    def rs_capacity(self) -> int:
        return sum(layer.capacity for layer in self.layers)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


    @staticmethod
    def _q_log_counter(n: int, capacity: int, q: float) -> int:
        if capacity <= 0 or n <= capacity:
            return n

        x = 1 + (n - capacity) / capacity
        ln_q = math.log(x) if abs(q - 1) < 1e-8 else (x ** (1 - q) - 1) / (1 - q)
        return capacity + math.floor(capacity * ln_q)


    @torch.no_grad()
    def add_to_buffer(self, inputs: torch.Tensor, labels: torch.Tensor, logits: torch.Tensor) -> None:
        for item in zip(inputs, labels, logits):
            item = tuple(tensor.detach().clone() for tensor in item)
            evicted = None

            if self.fifo_size:
                if self.fifo_length >= self.fifo_size:
                    evicted = (
                        self.fifo_inputs.popleft(),
                        self.fifo_labels.popleft(),
                        self.fifo_logits.popleft(),
                        1.0,
                    )
                self.fifo_inputs.append(item[0])
                self.fifo_labels.append(item[1])
                self.fifo_logits.append(item[2])
            else:
                evicted = (*item, 1.0)

            if evicted is not None:
                self._push_through_layers(evicted)


    def _push_through_layers(self, item: tuple) -> None:
        for layer_index, layer in enumerate(self.layers):
            if layer_index > 0 and random.random() < self._rejection_probability(
                layer_index - 1, layer_index, item[3]
            ):
                return
            item = self._add_to_layer(layer, *item)
            if item is None:
                return


    @torch.no_grad()
    def _add_to_layer(self, layer: O2sReservoir, inputs, labels, logits, priority: float):
        layer.seen += 1
        capacity = layer.capacity

        if capacity == 0:
            return None

        if layer.seen <= capacity:
            layer.inputs.append(inputs)
            layer.labels.append(labels)
            layer.logits.append(logits)
            layer.priorities.append(priority)
            return None

        counter = self._q_log_counter(layer.seen, capacity, layer.q)
        index = random.randint(1, max(counter, 1))
        if index > capacity:
            return None

        index -= 1
        evicted = (
            layer.inputs[index], layer.labels[index],
            layer.logits[index], layer.priorities[index],
        )
        layer.inputs[index] = inputs
        layer.labels[index] = labels
        layer.logits[index] = logits
        layer.priorities[index] = priority
        return evicted


    def _layer_rejection(self, layer_index: int, priority: float) -> float:
        priorities = self.layers[layer_index].priorities
        if not priorities:
            return 0.0

        low, high = min(priorities), max(priorities)
        if high - low < self.epsilon:
            return 0.0

        ratio = min(max((high - priority) / (high - low), 0.0), 1.0)
        return min(max(ratio ** self.nu, 0.0), 1.0)


    def _rejection_probability(self, previous: int, current: int, priority: float) -> float:
        if self.rejection_probability == 0:
            return 0.0
        return 1 - (
            (1 - self._layer_rejection(previous, priority))
            * (1 - self._layer_rejection(current, priority))
        )


    @torch.no_grad()
    def sample_fifo(self, batch_size: int):
        length = self.fifo_length
        if not length:
            return None

        indices = torch.randperm(length)[:min(batch_size, length)].tolist()
        return (
            torch.stack([self.fifo_inputs[index] for index in indices]),
            torch.stack([self.fifo_labels[index] for index in indices]),
        )


    @torch.no_grad()
    def _sample_layer(self, layer: O2sReservoir, batch_size: int):
        if not layer.inputs:
            return None

        indices = torch.multinomial(
            torch.tensor(layer.priorities, dtype=torch.float32).clamp_min(1e-6),
            min(batch_size, len(layer.inputs)),
            replacement=False,
        ).tolist()
        return (
            torch.stack([layer.inputs[index] for index in indices]),
            torch.stack([layer.labels[index] for index in indices]),
            torch.stack([layer.logits[index] for index in indices]),
            indices,
        )


    @torch.no_grad()
    def sample_rs(self, batch_size: int):
        active = [index for index, layer in enumerate(self.layers) if layer.inputs]
        if not active:
            return None

        per_layer = max(1, batch_size // len(active))
        samples, refs = [], []
        for layer_index in active:
            sample = self._sample_layer(self.layers[layer_index], per_layer)
            if sample is not None:
                samples.append(sample[:3])
                refs.extend((layer_index, index) for index in sample[3])

        if not samples:
            return None

        inputs, labels, logits = (
            torch.cat([sample[part] for sample in samples])
            for part in range(3)
        )
        return inputs, labels, logits, refs


    @torch.no_grad()
    def update_rs(self, refs: list, corrected_logits, correction_rates, priority_smoothing: float):
        for position, (layer_index, index) in enumerate(refs):
            layer = self.layers[layer_index]
            layer.logits[index] = corrected_logits[position].detach().clone()
            layer.priorities[index] = max(
                (1 - priority_smoothing) * layer.priorities[index]
                + priority_smoothing * float(1 - correction_rates[position]),
                1e-6,
            )

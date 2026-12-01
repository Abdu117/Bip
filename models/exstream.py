import torch
import torch.nn as nn

from .mnist_cnn import MnistCnn


class ExStream(nn.Module):
    """ExStream learner: a frozen CNN backbone with class-prototype buffers.

    The convolutional features are frozen and kept in evaluation mode when the
    module is created. Only the classifier is trained. Each class stores at most
    ``buffer_size_per_class`` prototypes; when a class buffer is full, the two
    closest prototypes are merged into their count-weighted mean and the new
    sample takes the freed slot.
    """

    def __init__(
        self,
        backbone: MnistCnn,
        buffer_size_per_class: int,
        rehearsal_batch_size: int,
    ):
        super().__init__()

        if buffer_size_per_class != 0 and buffer_size_per_class < 2:
            raise ValueError(
                "buffer_size_per_class must be 0 (no replay) or at least 2."
            )

        self.backbone = backbone
        self.buffer_size_per_class = buffer_size_per_class
        self.rehearsal_batch_size = rehearsal_batch_size

        for parameter in self.backbone.features.parameters():
            parameter.requires_grad_(False)
        self.backbone.features.eval()

        self._prototypes: dict[int, torch.Tensor] = {}
        self._counts: dict[int, torch.Tensor] = {}


    def train(self, mode: bool = True):
        """Set training mode while keeping the frozen features in eval mode."""
        super().train(mode)
        self.backbone.features.eval()
        return self


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


    @property
    def buffer_length(self) -> int:
        """Total number of stored prototypes across all classes."""
        return sum(len(prototypes) for prototypes in self._prototypes.values())


    def trainable_parameters(self):
        """Parameters updated during streaming (the classifier only)."""
        return self.backbone.classifier.parameters()


    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Turn images into the frozen convolutional features."""
        with torch.no_grad():
            return self.backbone.features(images).flatten(1)


    def classify(self, features: torch.Tensor) -> torch.Tensor:
        """Return classifier logits for extracted features."""
        return self.backbone.classifier(features)


    @torch.no_grad()
    def add_to_buffer(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        """Add a batch of features and labels to their class buffers."""
        for feature, label in zip(features, labels):
            self._add(feature, label.item())


    def _add(self, feature: torch.Tensor, label: int) -> None:
        """Store a feature vector for a class, merging a pair when full."""
        if label not in self._prototypes:
            self._prototypes[label] = feature.unsqueeze(0).clone()
            self._counts[label] = torch.ones(1, device=feature.device)
            return

        prototypes = self._prototypes[label]
        counts = self._counts[label]

        if len(prototypes) < self.buffer_size_per_class:
            self._prototypes[label] = torch.cat([prototypes, feature.unsqueeze(0)])
            self._counts[label] = torch.cat([counts, torch.ones(1, device=feature.device)])
            return

        i, j = self._closest_pair(prototypes)
        prototypes[i] = (
            counts[i] * prototypes[i] + counts[j] * prototypes[j]
        ) / (counts[i] + counts[j])
        counts[i] += counts[j]
        prototypes[j] = feature
        counts[j] = 1


    def rehearsal_batches(self):
        """Yield all stored prototypes, in random order, in rehearsal batches."""
        prototypes = torch.cat(list(self._prototypes.values()))
        labels = torch.cat([
            torch.full(
                (len(class_prototypes),),
                label,
                device=class_prototypes.device,
            )
            for label, class_prototypes in self._prototypes.items()
        ])

        order = torch.randperm(len(labels), device=labels.device)
        for batch in order.split(self.rehearsal_batch_size):
            yield prototypes[batch], labels[batch]


    @staticmethod
    def _closest_pair(prototypes: torch.Tensor) -> tuple[int, int]:
        """Return the positions of the two closest prototypes by euclidian distance."""
        # Compute on the CPU: cdist on CUDA is not guaranteed to be
        # deterministic under torch.use_deterministic_algorithms(True), and the
        # per-class buffers are small.
        cpu_prototypes = prototypes.detach().cpu()
        distances = torch.cdist(cpu_prototypes, cpu_prototypes)
        distances.fill_diagonal_(float("inf"))

        index = int(distances.argmin())
        i, j = divmod(index, distances.size(1))
        return i, j

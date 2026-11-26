import torch.nn as nn


class CNN(nn.Module):
    """Small CNN for MNIST: input (N, 1, 28, 28), output (N, 10)."""

    # Builds the layers. Features: two convolution blocks with 16 and 32 filters (kernel size 3, pooling by 2).
    # Classifier: flattens to 32 x 7 x 7 = 1568 numbers, then narrows to 128 and finally 10 digit scores.
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    # Runs images through the features and classifier and returns 10 raw scores per image, with no softmax.
    def forward(self, x):
        return self.classifier(self.features(x))

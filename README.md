# Continual Learning on MNIST with ExStream

This project tests **ExStream**, a memory-efficient rehearsal method for continual learning
from Hayes, Cahill and Kanan, ["Memory Efficient Experience Replay for Streaming
Learning"](https://arxiv.org/abs/1809.05922) (2019), on a small CNN trained on MNIST.

A network that keeps training on new data tends to forget what it learned before
(*catastrophic forgetting*). ExStream keeps a small, fixed number of prototypes per class,
merging the two most similar ones when a class's buffer is full, and replays them while the
network learns from a stream of new images.

## How an experiment works

1. **Pretrain** the whole CNN on an initial set of digits (5 epochs).
2. **Freeze** the convolution layers. Only the classifier keeps learning.
3. **Fill the buffer** with prototypes of the pretraining images (ExStream only).
4. **Stream** new images one at a time. For each image, ExStream adds it to its class
   buffer and replays every stored prototype to the classifier.

Each experiment also runs a **no-buffer baseline**, which trains on each stream image alone.

## Use cases

| Use case | Pretraining | Stream |
|---|---|---|
| 1: improve known digits | 100 images per digit, all 10 digits | 1,000 new images per digit |
| 2: learn new digits | 3,000 images per known digit | 2,000 images of each new digit only |
| 3: new digits, old mixed in | Same as use case 2 | New digits plus 2,000 new images of each old digit |

Use cases 2 and 3 are run for seven digit combinations, such as "know 0 and 3, learn 6" and
"know 0–8, learn 9". They are listed in `USECASE_2_COMBINATIONS` in `main.py`.

## Results

Test accuracy with seed 42, after streaming:

| Use case | ExStream | No buffer |
|---|---|---|
| 1: improve known digits | 95.89% | 92.82% |
| 2: learn new digits (range over 7 combinations) | 94.92–99.11% | 31.57–49.22% |
| 3: new digits, old mixed in (range over 7 combinations) | 98.17–99.68% | 96.39–99.52% |

Without a buffer, use case 2 forgets the old digits almost completely. When old digits keep
appearing in the stream (use case 3), learning without a buffer also works well.

Buffer size and stream learning rate were chosen with a sweep scored on a validation set
(400 unused training images per digit). The test set was only used for the final results.

| Setting | Use case 1 | Use cases 2 and 3 |
|---|---|---|
| Buffer size (prototypes per digit) | 50 | 100 |
| Stream learning rate, ExStream | 0.0003 | 0.0003 |
| Stream learning rate, no buffer | 0.0003 | 0.0001 |

## Running

The project uses Python 3.13 and [uv](https://docs.astral.sh/uv/). PyTorch is installed from
the CUDA 13.0 wheel index (see `pyproject.toml`).

```bash
uv sync
uv run python main.py
```

This runs all 30 experiments (use case 1, and the seven combinations of use cases 2 and 3,
each with and without a buffer) and prints per-digit accuracy before and after streaming.
MNIST is downloaded to `.data/` on the first run, and trained weights are saved to `.out/`.

Runs are reproducible: the seed is fixed and PyTorch's deterministic mode is enabled, so the
same seed gives identical output on the same machine.

## Project structure

| Path | Contents |
|---|---|
| `main.py` | Settings for every use case, and the entry point |
| `experiments/base.py` | `Experiment` base class: device, seeding, deterministic mode, saving |
| `experiments/mnist_pretrained.py` | Standard MNIST training and evaluation |
| `experiments/mnist_exstream.py` | Data splits, pretraining, streaming with or without the buffer |
| `models/cnn.py` | The CNN (feature extractor + classifier, 206,922 parameters) |
| `models/exstream.py` | The ExStream buffer |

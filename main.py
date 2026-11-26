from dataclasses import replace
from pathlib import Path
from experiments import MNISTExStream, MNISTExStreamConfig


# Builds the settings for use case 1: improve digits the model already knows.
# Pretrains on 100 images per digit (5 epochs, batch size 64, learning rate 0.001),
# then streams 1000 unseen images per digit at learning rate 0.0003 (chosen by validation, for both methods).
# The buffer keeps up to 50 prototypes per digit (chosen by validation), and validation accuracy prints every 2000 stream images.
# Validation uses 400 unused training images per digit; the test set is only used before and after streaming.
# use_replay=False gives the no-buffer baseline.
def usecase_1_config(use_replay: bool) -> MNISTExStreamConfig:
    """Improve all digits: pretrain on few samples, then stream unseen samples of the same digits."""
    return MNISTExStreamConfig(
        name=f"Usecase 1 - improve known classes ({'ExStream' if use_replay else 'no buffer'})",
        seed=42,
        model_weights_filepath=Path(f".out/usecase_1_{'exstream' if use_replay else 'no_buffer'}.pth"),

        batch_size=64,
        epochs=5,
        learning_rate=0.001,
        samples_per_class=100,

        pretrain_classes=list(range(10)),
        stream_classes=list(range(10)),
        stream_samples_per_class=1000,
        val_samples_per_class=400,
        buffer_capacity=50,
        stream_learning_rate=0.0003,
        eval_every=2000,
        use_replay=use_replay,
    )


# Pairs of (digits to pretrain on, new digits to learn) for use case 2.
USECASE_2_COMBINATIONS = [
    ([0, 3], [6]),           # the original combination
    ([0, 3], [8]),           # new digit with similar curves to both known digits
    ([0, 3], [1]),           # new digit with a very different shape
    ([1, 7], [4]),           # straight-stroke digits learning another one
    ([0, 1, 2, 3, 4], [5]),  # more known digits to protect
    ([0, 3], [6, 8]),        # two new digits at once, mixed in one stream
    ([0, 1, 2, 3, 4, 5, 6, 7, 8], [9]),  # every digit known except one
]


# Builds the settings for use case 2: learn new digits.
# Pretrains on 3000 images of each pretrain digit (5 epochs, batch size 64, learning rate 0.001),
# then streams 2000 images of each new digit only (no old digits). With several new digits,
# their images are mixed in random order. Learning rate 0.0003 with a buffer, 0.0001 without (chosen by validation).
# The buffer keeps up to 100 prototypes per digit (chosen by validation), and validation accuracy prints every 500 stream images.
# Validation uses 400 unused training images per digit; the test set is only used before and after streaming.
# use_replay=False gives the no-buffer baseline.
def usecase_2_config(pretrain_classes: list[int], stream_classes: list[int], use_replay: bool) -> MNISTExStreamConfig:
    """Learn new digits: pretrain on some digits, then stream only the new ones."""
    method = "exstream" if use_replay else "no_buffer"
    known = "".join(map(str, pretrain_classes))
    new = "".join(map(str, stream_classes))

    return MNISTExStreamConfig(
        name=f"Usecase 2 - know {pretrain_classes}, learn {stream_classes} ({'ExStream' if use_replay else 'no buffer'})",
        seed=42,
        model_weights_filepath=Path(f".out/usecase_2_know_{known}_learn_{new}_{method}.pth"),

        batch_size=64,
        epochs=5,
        learning_rate=0.001,
        samples_per_class=3000,

        pretrain_classes=pretrain_classes,
        stream_classes=stream_classes,
        stream_samples_per_class=2000,
        val_samples_per_class=400,
        buffer_capacity=100,
        stream_learning_rate=0.0003 if use_replay else 0.0001,
        eval_every=500,
        use_replay=use_replay,
    )


# Builds the settings for use case 3: the same as use case 2, but the stream also contains old digits.
# Streams 2000 images of each new digit plus 2000 images of each old digit, all mixed in random order.
# The old-digit images in the stream were never used in pretraining.
# All other settings, including the 100-prototype buffer and 400 validation images per digit, are the same as use case 2.
def usecase_3_config(pretrain_classes: list[int], new_classes: list[int], use_replay: bool) -> MNISTExStreamConfig:
    """Learn new digits from a stream that mixes them with new images of the old digits."""
    method = "exstream" if use_replay else "no_buffer"
    known = "".join(map(str, pretrain_classes))
    new = "".join(map(str, new_classes))

    return replace(
        usecase_2_config(pretrain_classes, pretrain_classes + new_classes, use_replay),
        name=f"Usecase 3 - know {pretrain_classes}, learn {new_classes} with old digits mixed in ({'ExStream' if use_replay else 'no buffer'})",
        model_weights_filepath=Path(f".out/usecase_3_know_{known}_learn_{new}_{method}.pth"),
    )


# Runs use case 1 and every use case 2 and 3 combination, each with ExStream and then with no buffer.
# That is 2 + 7 x 2 + 7 x 2 = 30 experiments in total.
def main():
    for use_replay in (True, False):
        MNISTExStream(usecase_1_config(use_replay)).conduct_full()

    for pretrain_classes, stream_classes in USECASE_2_COMBINATIONS:
        for use_replay in (True, False):
            MNISTExStream(usecase_2_config(pretrain_classes, stream_classes, use_replay)).conduct_full()

    # Use case 3 reuses the use case 2 combinations
    for pretrain_classes, new_classes in USECASE_2_COMBINATIONS:
        for use_replay in (True, False):
            MNISTExStream(usecase_3_config(pretrain_classes, new_classes, use_replay)).conduct_full()


if __name__ == "__main__":
    main()

from dataclasses import asdict

from experiments import (
    MnistPretrained,
    MnistConfig,
    MnistDerpp,
    MnistO2sA2er,
    MnistExStream,
    MnistEwc,
)

def conduct_all():
    all_digits = list(range(10))
    buffer_sizes = [20, 50, 100]
    classes_kept = [[0, 3],    [0, 3],    [0, 3],    [1, 7],    list(range(5)), [0, 3],       list(range(9))]
    all_classes =  [[0, 3, 6], [0, 3, 8], [0, 3, 1], [1, 7, 4], list(range(6)), [0, 3, 6, 8], all_digits]

    for buffer_size in buffer_sizes:
        _conduct_one("usecase1", buffer_size, all_digits, all_digits, all_digits)

        for (ck, ac) in zip(classes_kept, all_classes):
            streamed_usecase2 = list(set(ac) - set(ck))
            _conduct_one("usecase2", buffer_size, ck, ac, streamed_usecase2)
            _conduct_one("usecase3", buffer_size, ck, ac, ac)


def _conduct_one(
    name: str,
    buffer_size: int,
    classes_kept: list[int],
    all_classes: list[int],
    streamed_classes: list[str]
):
    # Pretrained model
    pretrained_exp = MnistPretrained.from_kwargs(
        name=f"pretrained",
        group="mnist",
        seed=42,

        batch_size=64,
        epochs=3,
        learning_rate=0.001,
        samples_per_class=1000,
        classes_kept=classes_kept
    )


    # Shared config between approaches
    config = MnistConfig(
        name=f"{name}_",
        group=name,
        seed=42,

        batch_size=32 if name != "usecase1" else 200, # too long otherwise
        learning_rate=0.001,
        samples_per_class=300,
        pretrained=pretrained_exp,
        all_classes=all_classes,
        streamed_classes=streamed_classes
    )
    config_args = asdict(config)
    config_args.pop("name")

    # Conducting the different approaches using the pretrained model

    # DER (Buzzega et al., 2020)
    MnistDerpp.from_kwargs(
        **config_args,
        name=config.name + "der",
        buffer_size=buffer_size,
        alpha=0.5,
        beta=0.0,
        prefill=True,
    ).conduct_full()

    # DER++ (Buzzega et al., 2020)
    MnistDerpp.from_kwargs(
        **config_args,
        name=config.name + "derpp",
        buffer_size=buffer_size,
        alpha=0.5,
        beta=0.5,
        prefill=True,
    ).conduct_full()

    # O2S over A2ER (Kobayashi, 2025)
    MnistO2sA2er.from_kwargs(
        **config_args,
        name=config.name + "o2s_a2er",
        fifo_size=buffer_size // 4,
        rs_size=buffer_size * 3 // 4,
        rho=0.5,
        priority_smoothing=0.5,
        aux_learning_rate=3,
        q_values=[1.0, 0.5],
        rejection_probability=0.2
    ).conduct_full()

    # ExStream (Hayes et al., 2019)
    MnistExStream.from_kwargs(
        **config_args,
        name=config.name + "exstream",
        buffer_size_per_class=buffer_size // len(all_classes),
        rehearsal_batch_size=64,
    ).conduct_full()
    
    # EWC (Kirkpatrick et al., 2017)
    MnistEwc.from_kwargs(
        **config_args,
        name=config.name + "ewc",
        ewc_lambda=500_000.0,
        fisher_samples=2000,
    ).conduct_full()

    # derpp_config_path = max(
    #     Path(".results/usecase1/usecase1_derpp").glob("*-be96e611c6/config.json")
    # )
    # MnistDerpp.from_json(derpp_config_path).conduct_full()

# Bip - a Continual Learning framework for image classification

## Features

### 1. Usecases
* MNIST batch-stream CL from MNIST pre-trained CNN

### 2. CL Approaches
* EWC (Kirkpatrick et al., 2017)
* ExStream (Hayes et al., 2019)
* DER++ (Buzzega et al., 2020)
* O2S over A2ER (Kobayashi, 2025)

### 3. Datasets
* MNIST


## Usage

### 1. Prerequisites
* uv (tested on version `0.9.9`)

### 2. Install
```sh
uv venv
uv sync
```

### 3. Run
On Windows:
```sh
./.venv/Scripts/activate
python main.py
```

On Linux:
```sh
./.venv/bin/activate
python main.py
```

To change the experiment pipeline, edit the file `./experiment_pipeline.py`.

## TODO
* Datasets should be passed along a `Config` object to instantiate an `Experiment` object.
Right now MNIST is hardcoded in every experiment.
* Experiment pipelines should be their own class so the same sequence of experiments can easily be conducted with variations in the configurations.
Right now the main pipeline is hardcoded in the file `./experiment_pipeline.py`.


## Architecture

### 1. Experiments - `./experiments`
`Experiment` is an abstract class, initialized from a `Config` object with the following abstract methods:
* `init_dataloaders`
Create the training and test dataloaders for the experiment.
* `train_model`
Train the experiment's model and log its measures.
* `evaluate_model`
Return the model's accuracy, overall or per class, as a percentage.
* `init_model`
Create and return the model used by the experiment.

Every experiment contains a model, loaders and its configuration.

To conduct an `Experiment` object, run the method `conduct_full`.
Experiments that are conducted are saved automatically in the `./.results` folder.
They are cached from there, so the same experiment with the same configuration is not conducted twice.

### 2. Models - `./models`
Contains the `nn.Module` objects used by the experiments.

### 3. Datasets - TO IMPLEMENT
Passed along a `Config` object to initialize an `Experiment` object.
Stored in the `./.data` folder.

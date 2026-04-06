# Predicting MGMT methylation status for brain tumor with MRIs

Glioblastoma multiforme is the most common type of primary brain tumor in adults characterized by high aggressivity and lethality. Surgical resection followed by radiotherapy and temozolomide chemotherapy are the current therapeutic strategy. Nevertheless, the median survival remains low with 12.1 months for radiotherapy alone and 14.6 months for radiotherapy and chemotherapy. Cancerous cells expressing the O6-methylguanine-DNA methyltransferase protein show resistance to alkylating agents present in temozolomide chemotherapy. Methylation status of its promoter is a biomarker used in clinical trials to predict the response of tumor cells against chemotherapy. Obtaining this biomarker is time-expensive and not without risks for the patient. Characterizing cancer from brain imaging alone without an invasive procedure will be a major steppingstone in precise medicine. While using a single MRI sequence to train a model, the best model reaches an accuracy of 0.6458 and an AUC score of 0.6422 on the validation set. By combining multiple sequences to train a model, performance does not improve.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Environment Setup](#environment-setup)
3. [Dataset](#dataset)
4. [Running the Scripts](#running-the-scripts)
5. [Project Structure](#project-structure)
6. [References](#references)

## Prerequisites

Before installing this project, make sure you have the following installed on your machine:

- [Python 3.8](https://www.python.org/downloads/)
- [Git](https://git-scm.com/) (optional, but recommended)

## Dataset

The dataset is freely accessible but must be requested. Instructions can be found at: http://braintumorsegmentation.org/

## Environment Setup

To clone the Git repository:

```bash
git clone https://github.com/freddy-oulia/MGMT_Promoter_Methylation_Prediction.git
cd MGMT_Promoter_Methylation_Prediction
```

## Running the Scripts

This project includes several scripts, each designed for a specific task. Below are instructions for running each script.

### 1. Loading Dataset

`MRIDataset.py` is used to load the dataset in the main scripts.

```bash
python scripts/MRIDataset.py
```

### 2. CNN Model

The `vgg16.py` script contains the architecture of the VGG-16 model. With this scrit, it is possible to load pre-learned parameters in the model.
Furthermore, regarding the number of modalities forwarded in the model, the architecture is adapted to process multimodal images with early fusion, intermediate fusion or late fusion.

```bash
python scripts/vgg16.py
```

### 3. Pre-processing

In our work, the dataset is a priori pre-processed and saved as `.npy` files to run multiple experiments more easily and more faster. Files will be save in the `Dataset/` folder.
The pre-processed steps are already defined in the code and can be run with:

```bash
python scripts/pre_processing.py
```

### 4. Train the model with an unimodal approach

The script to train the VGG-16 model with an unimodal approach, i.e., with a single sequence of MRI, is located in the `unimodal_run.py`.
With this file, the model will be train with every modality possible and with different number of slices, image orientation, ... Therefore, multiprocessing is used to reduce computing time.
Ground truth and prediction of each model will be saved in `raw_results/` folder.

```bash
python scripts/unimodal_run.py
```

### 5. Train the model with a multimodal approach

The script to train the VGG-16 model with a multimodal approach, i.e., with a combination of multiple MRI sequences, is located in the `multimodal.py`.
With this file, the model will be train with every combinations of modaltiies possible and with different number of slices, image orientation, ... As for the unimodal approach, multiprocessing is used to reduce computing time.
Ground truth and prediction of each model will be saved in `raw_results/` folder.

```bash
python scripts/multimodal_run.py
```

## Project structure

Here’s an overview of the project structure to help you navigate between the various files and folders:

```bash
MGMT_Promoter_Methylation_Prediction/
│
│
├── raw_results/                        # Generated  results
│   └── vgg-16
│       ├── unimodal_approach
│           ├── ...
│           └── ...
│       └── multimodal_approach
│           ├── ...
│           └── ...
│
│   # Files
├── train_labels.csv                    # Labels for the dataset
│
│   # Scripts
├── MRIDataset.py
├── vgg16.py
├── pre_processing.py
├── unimodal_run.py
├── multimodal_run.py
│
├── README.md               # Project documentation
└── LICENSE-CC-BY.md        # Project license
```

## References

TODO

## License

The code in this repository is licensed under the Creative Commons Attribution 4.0 International License. See the [LICENSE-CC-BY.md](./LICENSE-CC-BY.md) file for more details.

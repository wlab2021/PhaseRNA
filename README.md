# PhaseRNA

- [Overview](##overview)
- [System Requirements](##system-requirements)
- [Installation Guide](##installation-guide)
- [Usage](##Usage)
- [License](##license)

## Overview
PhaseRNA is an interpretable deep learning framework for predicting RNA phase separation propensity directly from primary sequence. The toolkit takes RNA sequences as input and produces both a global phase separation score and nucleotide-level attribution scores, enabling fine-grained interpretation of position-specific contributions.
By coupling predictive modeling with sequence-level interpretability, PhaseRNA supports quantitative assessment of RNA phase separation potential and facilitates mechanistic analysis of sequence-encoded regulatory signals.

## System Requirements

### Hardware environment
+ Physical Memory: 503GB.   
+ GPU: NVIDIA-A800.

### Software requirements
#### OS Requirements
The package development version is tested on Linux operating systems. The developmental version of the package has been tested on the following systems:

+ Linux: (Ubuntu 20.04.3 LTS)

#### Python Dependencies
`PhaseRNA` mainly depends on the Python scientific stack.
The recommended requirements for PhaseRNA are specified as follows:
```
python: 3.8
numpy: 1.23.5
pytorch：2.0.1
```
For specific setting, please see <a href="https://github.com/wlab2021/PhaseRNA/blob/main/requirements.txt">requirements</a> or <a href="https://github.com/wlab2021/PhaseRNA/blob/main/PhaseRNA.yml">yml</a>.

## Installation Guide:

Here is how you can create a conda environment with the specified versions of Python and required packages:
```
$ conda create -n PhaseRNA python=3.8
$ conda activate PhaseRNA
$ pip install -r requirements.txt
```
You can also create the required environment for PhaseRNA by using the provided environment.yml file:
```
$ conda env create -f PhaseRNA.yml 
```
+ **Installation time**: ~10m, depending on download speed.

## Usage

### Data Preprocessing
First, we preprocess the raw `XLSX-format` data using the following command to prepare it for subsequent model training and analysis:
```
$ python data_generator.py \
    --data data/raw/all.xlsx \
    --saved data/processed/all.pickle
```
+ *Preprocessing runtime: ~26m*

### Model Training and Testing
After data preprocessing, the model can be trained and evaluated on the test set using the following command:
```
$ python run_llps.py \
    --data data/processed/all.pickle \
    --mode train \
    --epoch 60
```
+ *Training and testing runtime: ~54m* 

After training, you can validate the model using the following command:
```
$ python run_llps.py \
    --data data/processed/all.pickle \
    --mode test \
    --model_path models/PhaseRNA_trained_all.pt
```
+ *--mode test: run the model in test mode only (no training)*
+ *--model_path: path to the pre-trained model checkpoint*

This step will display the model’s performance metrics on the test set (e.g., Accuracy, F1-score).

### Training and Testing with FA Data
If the data file is saved in `FA format`, you can train and test the model directly using the following command:
```
$ python run_llps_SG.py \
    --posi data/SG/enriched_RNA.fa \
    --nega data/SG/control_RNA.fa \
    --mode train \
    --epoch 60 \
    --model_path models/PhaseRNA_trained_SG_test.pt

$ python run_llps_SG.py \
    --posi data/SG/enriched_RNA.fa \
    --nega data/SG/control_RNA.fa \
    --mode test \
    --model_path models/PhaseRNA_trained_SG.pt
```
+ *Training and testing runtime: ~103m*

## License
This project is covered under the **MIT License**.

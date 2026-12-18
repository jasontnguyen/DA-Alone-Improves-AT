# Data Augmentation Alone Can Improve Adversarial Training
This repository contains the code of data augmentation algorithms, **Cropshift** and **IDBH**, and pre-trained models from the paper "[Data Augmentation Alone Can Improve Adversarial Training](https://openreview.net/forum?id=y4uc4NtTWaq)" published at ICLR 2023.

# Pre-trained Models

Please find the pre-trained models through this OneDrive [sharepoint.](https://emckclac-my.sharepoint.com/:f:/g/personal/k19010102_kcl_ac_uk/EnVH6skz4q1FoamAcrPRkdgBpNEDkpL9cSIgttJDjKs1AQ)

# Files

* `data/`: dataset
* `model/`: model checkpoints
  * `trained/`: saved model checkpoints
* `output/`: experiment logs
* `src/`: source code
  * `train.py`: training models
  * `adversary.py`: evaluating adversarial robustness
  * `utils`: shared utilities such as training, evaluation, log, printing, adversary, multiprocessing distribution
  * `model/`: model architectures
  * `data/`: data processing
    * `idbh.py`: **the implementation of Cropshift and IDBH**
  * `config/`: configurations for training and adversarial evaluation
    * `config.py`: hyper-parameters shared between `src/train.py` and `src/adversary.py`
    * `train.py`: training specific configurations
    * `adversary.py`: evaluation specific configurations



# Requirements

The development environment is:

1. Python 3.8.13
2. PyTorch 1.11.0 + torchvision 0.12.0

The remaining dependencies are specified in the file `requirements.txt` and can be easily installed via the command:

```p
pip install -r requirements.txt
```

To prepare the involved dataset, an optional parameter `--download` should be specified in the running command. The program will download the required files automatically. This functionality currently doesn't support the dataset Tiny ImageNet.

# Dependencies

* The training script is based on [Combating-RO-AdvLC](https://github.com/TreeLLi/Combating-RO-AdvLC)
* the code of Wide ResNet is a revised version of [wide-resnet.pytorch](https://github.com/meliketoy/wide-resnet.pytorch).
* the code of PreAct ResNet is from [Alleviate-Robust_Overfitting](https://github.com/VITA-Group/Alleviate-Robust-Overfitting)
* Stochastic Weight Averaging (SWA): [Alleviate-Robust_Overfitting](https://github.com/VITA-Group/Alleviate-Robust-Overfitting)
* Hessian spectrum computation: [PyHessian](https://github.com/amirgholami/PyHessian)

# Training

To train a PreAct ResNet18 on CIFAR10 using PGD10 with IDBH-strong, run:

```python
python src/train.py -a paresnet --depth 18 --max_iter 10 --idbh cifar10-strong
```

To train a Wide ResNet34-10 on CIFAR10 using PGD10 with IDBH-weak and SWA , run:

```python
python src/train.py --depth 34 --width 10 --max_iter 10 --idbh cifar10-weak --swa 0 0.001 1
```

Please refer to the specific configuration file for the details of hyperparameters. Particularly, `--swa 0 0.001 1` means that SWA begins from the 0th epoch, the decay weight is 0.001, and models are averaged every 1 iteration.

# Evaluation

For each training, the checkpoints will be saved in `model/trained/{log}` where {log} is the name of the experiment logbook (by default, is `log`). Each instance of training is tagged with a unique identifier, found in the logbook `output/log/{log}.json`, and that id is later used to load the well-trained model for the evaluation.

To evaluate the robustness of the "best" checkpoint against PGD50, run:

```
python src/adversary.py 0000 -v pgd -a PGD --max_iter 50
```

Similarly against AutoAttack (AA), run:

```
python src/adversary.py 0000 -v pgd -a AA
```

where "0000" should be replaced the real identifier to be evaluated.

# Reproducing CSCI 567 Experiments

Run all commands from the repository root. Install the
additional dependency and create the results directory:

```bash
pip install hyperopt
mkdir -p results
```

## IDBH-Strong (200 Epochs)

```bash
python -u src/train.py \
  -a paresnet \
  --depth 18 \
  --max_iter 10 \
  --idbh cifar10-strong \
  --epochs 200 \
  --annealing 100 150 \
  -l idbh_strong_200 \
  2>&1 | tee results/idbh_strong_200.log
```

## Untuned AutoAugment (200 Epochs)

```bash
python -u src/train.py \
  -a paresnet \
  --depth 18 \
  --max_iter 10 \
  --augmentation autoaugment \
  --aug-params '{"app_mag":1.0,"app_prob":1.0,"geo_mag":1.0,"geo_prob":1.0}' \
  --epochs 200 \
  --annealing 100 150 \
  --hyperopt-validation \
  --seed 0 \
  -l autoaugment_baseline_200 \
  --metrics-out results/autoaugment_baseline_200.metrics.jsonl \
  2>&1 | tee results/autoaugment_baseline_200.log
```

## Hyperparameter Optimization

Run the Hyperopt search using 40 trials, 50 epochs per
trial, 10 startup trials, and seed 0. The objective is
final validation PGD accuracy.

```bash
python hyperopt_search.py --help
```

## Tuned AutoAugment: Trial 8 (200 Epochs)

```bash
python -u src/train.py \
  -a paresnet \
  --depth 18 \
  --max_iter 10 \
  --augmentation autoaugment \
  --aug-params '{"app_mag":1.00673678103431,"app_prob":1.4072709735381352,"geo_mag":0.05073961477357808,"geo_prob":0.2392998662459473}' \
  --epochs 200 \
  --annealing 100 150 \
  --hyperopt-validation \
  --seed 0 \
  -l autoaugment_trial8_200 \
  --metrics-out results/autoaugment_trial8_200.metrics.jsonl \
  2>&1 | tee results/autoaugment_trial8_200.log
```

## Tuned AutoAugment: Trial 29 (200 Epochs)

```bash
python -u src/train.py \
  -a paresnet \
  --depth 18 \
  --max_iter 10 \
  --augmentation autoaugment \
  --aug-params '{"app_mag":0.9552607491285142,"app_prob":0.4456202375555368,"geo_mag":1.4378324181857374,"geo_prob":0.118917301908122}' \
  --epochs 200 \
  --annealing 100 150 \
  --hyperopt-validation \
  --seed 0 \
  -l autoaugment_trial29_200 \
  --metrics-out results/autoaugment_trial29_200.metrics.jsonl \
  2>&1 | tee results/autoaugment_trial29_200.log
```

## Tuned AutoAugment: Trial 6 (200 Epochs)

```bash
python -u src/train.py \
  -a paresnet \
  --depth 18 \
  --max_iter 10 \
  --augmentation autoaugment \
  --aug-params '{"app_mag":1.0429460226578695,"app_prob":1.2180302941705363,"geo_mag":0.9341615590632046,"geo_prob":1.4975270644973617}' \
  --epochs 200 \
  --annealing 100 150 \
  --hyperopt-validation \
  --seed 0 \
  -l autoaugment_trial6_200 \
  --metrics-out results/autoaugment_trial6_200.metrics.jsonl \
  2>&1 | tee results/autoaugment_trial6_200.log
```

## AutoAttack Evaluation

Evaluate the best-PGD checkpoint of each trained model:

```bash
python src/adversary.py 0000 -v pgd -a AA -l idbh_strong_200

python src/adversary.py 0000 -v pgd -a AA -l autoaugment_baseline_200

python src/adversary.py 0000 -v pgd -a AA -l autoaugment_trial8_200

python src/adversary.py 0000 -v pgd -a AA -l autoaugment_trial29_200

python src/adversary.py 0000 -v pgd -a AA -l autoaugment_trial6_200
```

Replace `0000` with the corresponding checkpoint identifier
if multiple training runs exist under the same logbook.

## Generate Report Figures

```bash
pip install matplotlib pandas jinja2
python plot_results.py
```

Figures and tables are saved in `figures/`.
# Vision Datasets for Quantification

This project provides scripts to train neural network models on various vision datasets and extract features, predictions, and logits for use in quantification tasks.

## Supported Datasets
- MNIST
- FashionMNIST
- CIFAR-10
- CIFAR-100
- CIFAR-100 Coarse
- SVHN

## Supported Models
- ResNet18 (for CIFAR and SVHN)
- BasicCNN (for all datasets)

## Requirements
- Python 3.x
- PyTorch
- PyTorch Lightning
- Torchvision
- NumPy

Install dependencies:
```
pip install torch torchvision pytorch-lightning numpy
```

## Usage

Run the training and extraction script:

```bash
python train_and_extract.py --dataset <dataset_name> --model <model_name>
```

Example:
```bash
python train_and_extract.py --dataset cifar10 --model resnet18
```

This will train the model, extract features from train/val/test sets, and save outputs in `.npz` files along with an info file and a zip archive.

## Output
- `{dataset}_{model}_train_out.npz`: Training features, predictions, targets, logits
- `{dataset}_{model}_val_out.npz`: Validation features, predictions, targets, logits
- `{dataset}_{model}_test_out.npz`: Test features, predictions, targets, logits
- `info_{dataset}_{model}.txt`: Dataset and model information, accuracies, loading instructions
- `{dataset}_{model}.zip`: Zip file containing all outputs

## Loading Data
See the generated `info_{dataset}_{model}.txt` for detailed loading instructions in Python using NumPy.

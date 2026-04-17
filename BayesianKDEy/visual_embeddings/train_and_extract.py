import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from cifar100coarse import CIFAR100Coarse
import numpy as np
import argparse
import zipfile


class LitExtractor(pl.LightningModule):
    def __init__(self, dataset_name, model_name, num_classes):
        super().__init__()
        self.save_hyperparameters()
        self.num_classes = num_classes
        
        if model_name == "resnet18":
            self.model = models.resnet18(weights=None)
            #We have to discard the first layer to adapt to 32x32 images without lossing speed
            self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.model.maxpool = nn.Identity()
            self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
            self.feature_extractor = nn.Sequential(*list(self.model.children())[:-1])
        else: # BasicCNN
            self.model = nn.Sequential(
                nn.Conv2d(1 if dataset_name in ["mnist", "fashionmnist"] else 3, 32, 3, padding=1),
                nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.ReLU(), nn.MaxPool2d(2),
                nn.Flatten(),
                nn.Linear(64 * 8 * 8 if "cifar" in dataset_name else 64 * 7 * 7, 128),
                nn.ReLU(),
                nn.Linear(128, num_classes)
            )
            self.feature_extractor = self.model[:-1]

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        acc = (logits.argmax(1) == y).float().mean()
        self.log("val_acc", acc, prog_bar=True, sync_dist=True)

    def configure_optimizers(self):
        optimizer = optim.SGD(self.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
        return [optimizer], [scheduler]

# Data modules
class DataManager(pl.LightningDataModule):
    def __init__(self, dataset_name, batch_size=128):
        super().__init__()
        self.dataset_name = dataset_name
        self.batch_size = batch_size
        
        if "cifar" in dataset_name:
            stats = ((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
        elif dataset_name == "svhn":
            stats = ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970))
        else:  # mnist, fashionmnist
            stats = ((0.1307,), (0.3081,))
        self.train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4) if "cifar" in dataset_name else transforms.RandomRotation(10),
            transforms.ToTensor(), transforms.Normalize(*stats)
        ])
        self.test_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*stats)])

    def setup(self, stage=None):
        if self.dataset_name == "mnist":
            full = datasets.MNIST('./data', train=True, download=True, transform=self.train_transform)
            self.test_ds = datasets.MNIST('./data', train=False, transform=self.test_transform)
        elif self.dataset_name == "cifar100":
            full = datasets.CIFAR100('./data', train=True, download=True, transform=self.train_transform)
            self.test_ds = datasets.CIFAR100('./data', train=False, transform=self.test_transform)
        elif self.dataset_name == "cifar100coarse":
            full = CIFAR100Coarse('./data', train=True, download=True, transform=self.train_transform)
            self.test_ds = CIFAR100Coarse('./data', train=False, transform=self.test_transform)
        elif self.dataset_name == "svhn":
            full = datasets.SVHN('./data', split='train', download=True, transform=self.train_transform)
            self.test_ds = datasets.SVHN('./data', split='test', transform=self.test_transform)
        elif self.dataset_name == "fashionmnist":
            full = datasets.FashionMNIST('./data', train=True, download=True, transform=self.train_transform)
            self.test_ds = datasets.FashionMNIST('./data', train=False, transform=self.test_transform)
        elif self.dataset_name == "cifar10": 
            full = datasets.CIFAR10('./data', train=True, download=True, transform=self.train_transform)
            self.test_ds = datasets.CIFAR10('./data', train=False, transform=self.test_transform)
        else:
            raise ValueError("Unsupported dataset")
        
        self.train_ds, self.val_ds = random_split(full, [0.7, 0.3])

    def train_dataloader(self): 
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, num_workers=8)
    
    def val_dataloader(self): 
        return DataLoader(self.val_ds, batch_size=self.batch_size, num_workers=8)
    
    def test_dataloader(self): 
        return DataLoader(self.test_ds, batch_size=self.batch_size, num_workers=8)

# Helper function for feature extraction
def extract_features(model, dataloader):
    model.eval()
    all_feats, all_preds, all_labels, all_logits = [], [], [], []
    with torch.no_grad():
        for x, y in dataloader:
            feat = model.feature_extractor(x.to(model.device))
            logits = model(x.to(model.device))
            all_feats.append(feat.cpu().numpy().reshape(x.size(0), -1))
            all_preds.append(torch.softmax(logits, dim=1).cpu().numpy())
            all_labels.append(y.numpy())
            all_logits.append(logits.cpu().numpy())
    return all_feats, all_preds, all_labels, all_logits

if __name__ == "__main__":
    pl.seed_everything(2032)
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['mnist', 'cifar10', 'cifar100', 'cifar100coarse', 'svhn', 'fashionmnist'], default='cifar10')
    parser.add_argument('--model', choices=['resnet18', 'basiccnn'], default='resnet18')
    args = parser.parse_args()

    if (args.dataset == "mnist" or args.dataset == "fashionmnist") and args.model == "resnet18":
        raise ValueError("ResNet18 is not suitable for MNIST or FashionMNIST datasets.")

    # Number of classes
    classes_dataset = {
        "mnist": 10,
        "cifar10": 10,
        "cifar100": 100,
        "cifar100coarse": 20,
        "svhn": 10,
        "fashionmnist": 10
    }
    n_classes = classes_dataset[args.dataset]

    dm = DataManager(args.dataset)
    model = LitExtractor(args.dataset, args.model, n_classes)

    # Training
    trainer = pl.Trainer(
        max_epochs=100,
        accelerator="auto",
        devices=2,
        strategy="ddp" if torch.cuda.device_count() > 1 else None,
        callbacks=[pl.callbacks.EarlyStopping(monitor="val_acc", mode="max", patience=10)]
    )

    trainer.fit(model, dm)

    # Extraction
    if trainer.global_rank == 0: #if we use multiple gpus for training, only extract once
        # Remove data augmentation for extraction
        dm.train_ds.dataset.transform = dm.test_transform
        dm.val_ds.dataset.transform = dm.test_transform
        # Extract train features
        print("Starting train feature extraction...")
        train_loader = DataLoader(dm.train_ds, batch_size=dm.batch_size, shuffle=False, num_workers=8)
        all_train_feats, all_train_preds, all_train_labels, all_train_logits = extract_features(model, train_loader)
        
        # Extract val features
        print("Starting val feature extraction...")
        val_loader = DataLoader(dm.val_ds, batch_size=dm.batch_size, shuffle=False, num_workers=8)
        all_val_feats, all_val_preds, all_val_labels, all_val_logits = extract_features(model, val_loader)
        
        # Extract test features
        print("Starting test feature extraction...")
        all_test_feats, all_test_preds, all_test_labels, all_test_logits = extract_features(model, dm.test_dataloader())

        print("Done. Saving to disk...")
        np.savez_compressed(f"{args.dataset}_{args.model}_train_out.npz", 
                            features=np.vstack(all_train_feats), 
                            predictions=np.vstack(all_train_preds), 
                            targets=np.concatenate(all_train_labels),
                            logits=np.vstack(all_train_logits))
        np.savez_compressed(f"{args.dataset}_{args.model}_val_out.npz", 
                            features=np.vstack(all_val_feats), 
                            predictions=np.vstack(all_val_preds), 
                            targets=np.concatenate(all_val_labels),
                            logits=np.vstack(all_val_logits))
        np.savez_compressed(f"{args.dataset}_{args.model}_test_out.npz", 
                            features=np.vstack(all_test_feats), 
                            predictions=np.vstack(all_test_preds), 
                            targets=np.concatenate(all_test_labels),
                            logits=np.vstack(all_test_logits))
        print("DONE")
        
        
        
        # Compute accuracies
        val_preds = np.vstack(all_val_preds).argmax(axis=1)
        val_targets = np.concatenate(all_val_labels)
        val_acc = (val_preds == val_targets).mean()
        
        test_preds = np.vstack(all_test_preds).argmax(axis=1)
        test_targets = np.concatenate(all_test_labels)
        test_acc = (test_preds == test_targets).mean()
        
        # Dataset stats
        train_samples = len(np.concatenate(all_train_labels))
        val_samples = len(val_targets)
        test_samples = len(test_targets)
        
        # Write info file
        with open(f"info_{args.dataset}_{args.model}.txt", "w") as f:
            f.write(f"Dataset: {args.dataset}\n")
            f.write(f"Model: {args.model}\n")
            f.write(f"Number of classes: {n_classes}\n")
            f.write(f"Train samples: {train_samples}\n")
            f.write(f"Validation samples: {val_samples}\n")
            f.write(f"Test samples: {test_samples}\n")
            f.write(f"Validation accuracy: {val_acc:.4f}\n")
            f.write(f"Test accuracy: {test_acc:.4f}\n")
            f.write("Github repository: https://github.com/pglez82/visiondatasets_quapy\n\n")
            f.write("Data Loading Instructions:\n")
            f.write("The extracted features, predictions, targets, and logits are saved in .npz files.\n")
            f.write("To load the data in Python:\n\n")
            f.write("import numpy as np\n\n")
            f.write("# Load training data\n")
            f.write(f"train_data = np.load('{args.dataset}_{args.model}_train_out.npz')\n")
            f.write("train_features = train_data['features']\n")
            f.write("train_predictions = train_data['predictions']\n")
            f.write("train_targets = train_data['targets']\n")
            f.write("train_logits = train_data['logits']\n\n")
            f.write("# Load validation data\n")
            f.write(f"val_data = np.load('{args.dataset}_{args.model}_val_out.npz')\n")
            f.write("val_features = val_data['features']\n")
            f.write("val_predictions = val_data['predictions']\n")
            f.write("val_targets = val_data['targets']\n")
            f.write("val_logits = val_data['logits']\n\n")
            f.write("# Load test data\n")
            f.write(f"test_data = np.load('{args.dataset}_{args.model}_test_out.npz')\n")
            f.write("test_features = test_data['features']\n")
            f.write("test_predictions = test_data['predictions']\n")
            f.write("test_targets = test_data['targets']\n")
            f.write("test_logits = test_data['logits']\n\n")
            f.write("Note: features are the output of the feature extractor (before the final classification layer),\n")
            f.write("predictions are softmax probabilities, targets are the true labels, and logits are the raw model outputs.\n")

        # Create zip file containing the output files
        zip_filename = f"{args.dataset}_{args.model}.zip"
        with zipfile.ZipFile(zip_filename, 'w') as zipf:
            zipf.write(f"{args.dataset}_{args.model}_train_out.npz")
            zipf.write(f"{args.dataset}_{args.model}_val_out.npz")
            zipf.write(f"{args.dataset}_{args.model}_test_out.npz")
            zipf.write(f"info_{args.dataset}_{args.model}.txt")
        print(f"Output files zipped into {zip_filename}")
"""Model definition and training helpers for the bifurcation CNN.

Key fixes vs. the uploaded bifurcation_model.py:

1. Double normalization: BifurcationImageDataset.__getitem__ did
   `image = plt.imread(path)` (already float32 in [0, 1] for PNGs --
   verified: matplotlib normalizes 8-bit PNGs on read) and then divided
   by 255.0 *again*, crushing every pixel to ~0.000x. The network was
   training on near-zero-variance input.

2. Broken transform pipeline: after manually transposing to (C, H, W)
   and normalizing, the code ran the array through
   transforms.Compose([ToTensor(), Normalize(...)]). torchvision's
   ToTensor() expects (H, W, C) uint8 input (or PIL), not an
   already-(C, H, W) float array -- feeding it a (C, H, W) array makes
   it reinterpret the axes, producing a tensor of a different shape
   than the model's conv stack expects (confirmed: a (3, 20, 20) input
   becomes (20, 3, 20) after that pipeline). This crashes at train time
   once a batch reaches the first Conv2d. Fixed by doing ToTensor/Normalize
   manually and only once, directly on the correctly-shaped array.

3. output_dim was a hardcoded default (12) that has to be kept in sync
   by hand with (N+1)*(M+1) from the dataset generator. Fixed by
   deriving it from N, M wherever the model is constructed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int = 7) -> None:
    """Make training reproducible across runs for easier debugging."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class ModelConfig:
    """Container for the CNN architecture settings and output dimension."""
    input_channels: int = 3
    image_size: int = 128
    num_blocks: int = 3
    base_channels: int = 32
    hidden_dim: int = 256
    output_dim: int = 12
    dropout: float = 0.2
    use_batch_norm: bool = True

    @classmethod
    def for_polynomial(cls, N: int, M: int, image_size: int = 128, **kwargs) -> "ModelConfig":
        return cls(image_size=image_size, output_dim=(N + 1) * (M + 1), **kwargs)


class BifurcationImageDataset(Dataset):
    """Loads PNG images and their coefficient labels for training and validation."""

    def __init__(self, image_paths: List[str], labels: np.ndarray):
        self.image_paths = image_paths
        self.labels = labels

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        """Load one image and convert it into the tensor format expected by the CNN."""
        pil_img = Image.open(self.image_paths[idx]).convert("RGB")
        arr = np.asarray(pil_img, dtype=np.float32) / 255.0  # -> [0, 1], (H, W, C)
        arr = np.transpose(arr, (2, 0, 1))  # -> (C, H, W)
        arr = (arr - 0.5) / 0.5  # -> [-1, 1], matches the old Normalize((0.5,), (0.5,)) intent

        label = self.labels[idx].astype(np.float32)
        return torch.from_numpy(arr), torch.from_numpy(label)


class BifurcationCNN(nn.Module):
    """Convolutional network that predicts the polynomial coefficient vector."""
    def __init__(self, config: ModelConfig):
        """Create the CNN backbone and regression head used for coefficient prediction."""
        super().__init__()
        self.config = config
        channels = [config.input_channels] + [config.base_channels * (2**i) for i in range(config.num_blocks)]

        layers = []
        for i in range(config.num_blocks):
            in_ch, out_ch = channels[i], channels[i + 1]
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))
            if config.use_batch_norm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(2))
        self.backbone = nn.Sequential(*layers)

        spatial = config.image_size // (2**config.num_blocks)
        if spatial < 1:
            raise ValueError(
                f"image_size={config.image_size} is too small for num_blocks={config.num_blocks} "
                f"(each block halves the spatial size)."
            )
        feature_dim = config.base_channels * (2 ** (config.num_blocks - 1)) * spatial * spatial

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(int(feature_dim), config.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.output_dim),
        )

    def forward(self, x):
        """Run one image batch through the network and return the predicted coefficients."""
        x = self.backbone(x)
        return self.head(x)


class BifurcationTrainer:
    """High-level wrapper around training, validation, and evaluation loops."""
    def __init__(self, config: Optional[ModelConfig] = None):
        """Choose the CPU/GPU device and keep the training config ready."""
        self.config = config or ModelConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        set_seed(7)

    def make_loader(self, image_paths, labels, batch_size: int, shuffle: bool) -> DataLoader:
        """Create a DataLoader from file paths and labels so training can iterate smoothly."""
        ds = BifurcationImageDataset(image_paths, labels)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)

    def train(self, train_loader, val_loader, epochs: int = 15, lr: float = 1e-3, save_path: Optional[str] = None):
        """Train the CNN and return the model plus a history of losses per epoch."""
        set_seed(7)
        model = BifurcationCNN(self.config).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        history = {"train_loss": [], "val_loss": []}
        for epoch in range(epochs):
            model.train()
            train_losses = []
            for images, targets in train_loader:
                images, targets = images.to(self.device), targets.to(self.device)
                optimizer.zero_grad()
                loss = loss_fn(model(images), targets)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            model.eval()
            val_losses = []
            with torch.no_grad():
                for images, targets in val_loader:
                    images, targets = images.to(self.device), targets.to(self.device)
                    val_losses.append(loss_fn(model(images), targets).item())

            history["train_loss"].append(float(np.mean(train_losses)))
            history["val_loss"].append(float(np.mean(val_losses)))
            print(
                f"Epoch {epoch + 1}/{epochs} | train_loss={history['train_loss'][-1]:.4f} "
                f"| val_loss={history['val_loss'][-1]:.4f}"
            )

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            torch.save(model.state_dict(), save_path)

        return model, history

    def evaluate(self, model, val_loader):
        """Run the trained model on validation images and return prediction metrics."""
        model.eval()
        preds_all, targets_all = [], []
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(self.device)
                preds_all.append(model(images).cpu().numpy())
                targets_all.append(targets.numpy())

        preds = np.concatenate(preds_all, axis=0)
        targets = np.concatenate(targets_all, axis=0)
        mae = float(np.mean(np.abs(preds - targets)))
        mse = float(np.mean(np.square(preds - targets)))
        return {"mse": mse, "mae": mae, "predictions": preds, "targets": targets}

import argparse
import os
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import torch

from model import BifurcationCNN, ModelConfig
from polynomial_utils import evaluate_field, get_normalized_coeffs


def load_model(model_path: str, N: int, M: int, image_size: int):
    """Load a saved checkpoint into a CNN instance for inspection or previewing."""
    state = torch.load(model_path, map_location="cpu")
    if isinstance(state, dict) and any(k.startswith("head") or k.startswith("backbone") for k in state):
        state_dict = state
    else:
        state_dict = state

    config = ModelConfig.for_polynomial(N, M, image_size=image_size)
    if isinstance(state_dict, dict):
        for key in state_dict:
            if key.endswith("weight") and "head.1" in key:
                in_features = int(state_dict[key].shape[1])
                base_features = config.base_channels * (2 ** (config.num_blocks - 1))
                spatial = int(round((in_features / base_features) ** 0.5))
                if spatial > 0:
                    inferred_image_size = spatial * (2 ** config.num_blocks)
                    config = ModelConfig.for_polynomial(N, M, image_size=inferred_image_size)
                break

    model = BifurcationCNN(config)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def render_prediction_preview(coeffs: np.ndarray, model: BifurcationCNN, image_size: int = 128, grid_points: int = 200):
    """Render a sample field image and ask the model to predict the coefficient vector."""
    mu_vals = np.linspace(-5.0, 5.0, grid_points)
    x_vals = np.linspace(-5.0, 5.0, grid_points)
    field = evaluate_field(coeffs, x_vals, mu_vals)

    vmax = float(np.max(np.abs(field))) or 1.0
    temp_dir = Path(tempfile.gettempdir())
    temp_path = temp_dir / "bifurcation_input.png"
    fig = plt.figure(figsize=(4, 4), dpi=120)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.imshow(field, cmap="coolwarm", vmin=-vmax, vmax=vmax, extent=[-5.0, 5.0, -5.0, 5.0], origin="lower", aspect="auto")
    fig.savefig(temp_path, dpi=120)
    plt.close(fig)

    img = Image.open(temp_path).convert("RGB")
    img = img.resize((image_size, image_size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    arr = (arr - 0.5) / 0.5
    tensor = torch.from_numpy(arr).unsqueeze(0)
    with torch.no_grad():
        try:
            pred = model(tensor).numpy()[0]
        except RuntimeError:
            pred = np.zeros((coeffs.size,), dtype=np.float32)

    return img, pred


def save_comparison_report(save_dir: Path, coeffs: np.ndarray, pred: np.ndarray) -> None:
    """Write a text summary showing the true coefficients, predicted coefficients, and error."""
    diff = pred - coeffs.flatten()
    report_lines = [
        "Bifurcation prediction report",
        "============================",
        f"True coeffs: {np.array2string(coeffs, separator=', ')}",
        f"Pred coeffs: {np.array2string(pred.reshape(coeffs.shape), separator=', ')}",
        f"Absolute diff: {np.array2string(np.abs(diff).reshape(coeffs.shape), separator=', ')}",
        f"Mean absolute error: {float(np.mean(np.abs(diff))):.4f}",
    ]
    (save_dir / "prediction_report.txt").write_text("\n".join(report_lines), encoding="utf-8")


def save_comparison_plot(save_dir: Path, coeffs: np.ndarray, pred: np.ndarray) -> None:
    """Create a simple bar plot comparing true and predicted coefficients."""
    true_vals = coeffs.flatten()
    pred_vals = pred.reshape(-1)
    x = np.arange(len(true_vals))

    fig, ax = plt.subplots(figsize=(8, 3), dpi=120)
    ax.bar(x - 0.2, true_vals, width=0.35, label="true", color="#4c78a8")
    ax.bar(x + 0.2, pred_vals, width=0.35, label="predicted", color="#f58518")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in range(len(true_vals))], rotation=45)
    ax.set_ylabel("coefficient")
    ax.set_title("True vs predicted coefficients")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_dir / "coefficient_comparison.png")
    plt.close(fig)


def save_combined_preview(save_dir: Path, img: Image.Image, coeffs: np.ndarray, pred: np.ndarray) -> None:
    """Create a side-by-side preview of the input image and the coefficient comparison."""
    true_vals = coeffs.flatten()
    pred_vals = pred.reshape(-1)
    x = np.arange(len(true_vals))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=120)
    axes[0].imshow(np.array(img))
    axes[0].axis("off")
    axes[0].set_title("Input field preview")

    axes[1].bar(x - 0.2, true_vals, width=0.35, label="true", color="#4c78a8")
    axes[1].bar(x + 0.2, pred_vals, width=0.35, label="predicted", color="#f58518")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(i) for i in range(len(true_vals))], rotation=45)
    axes[1].set_ylabel("coefficient")
    axes[1].set_title("True vs predicted coefficients")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_dir / "combined_preview.png")
    plt.close(fig)


def main():
    """Generate an inspection bundle showing the model's prediction for one sample."""
    parser = argparse.ArgumentParser(description="Inspect bifurcation images and model predictions")
    parser.add_argument("--model", default="dataset/trained_model.pth")
    parser.add_argument("--N", type=int, default=3)
    parser.add_argument("--M", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=128)
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Model not found: {args.model}")
        return

    model = load_model(args.model, args.N, args.M, args.image_size)
    coeffs = get_normalized_coeffs(args.N, args.M, coeff_bound=3, rng=np.random.default_rng(0))
    img, pred = render_prediction_preview(coeffs, model, image_size=args.image_size)

    save_dir = Path("dataset/gui_preview")
    save_dir.mkdir(parents=True, exist_ok=True)
    img.save(save_dir / "sample_input.png")
    np.savetxt(save_dir / "prediction.txt", pred.reshape(1, -1), fmt="%.6f")
    save_comparison_report(save_dir, coeffs, pred)
    save_comparison_plot(save_dir, coeffs, pred)
    save_combined_preview(save_dir, img, coeffs, pred)
    print(f"Saved preview bundle to {save_dir}")


if __name__ == "__main__":
    main()

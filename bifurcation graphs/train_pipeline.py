"""End-to-end training pipeline.

1. Generate train/val images, register each in the SQLite DB (dataset_db.py)
2. Train the CNN (model.py) reading straight from the DB-recorded paths
3. Evaluate on val, writing per-sample predictions/errors back to the DB
4. Print the by-bifurcation-type error breakdown -- this is the "which
   bifurcations is the network not getting" report Rafael asked for.
   Re-run db.error_by_type(run_name) any time later for the same report
   without retraining.
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset_db import BifurcationDB
from dataset_generator import BifurcationDatasetGenerator
from model import BifurcationTrainer, ModelConfig


def plot_history(history, save_path: str) -> None:
    """Save a simple loss curve so training progress can be inspected visually."""
    plt.figure(figsize=(8, 4))
    plt.plot(history["train_loss"], label="train_loss")
    plt.plot(history["val_loss"], label="val_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def main():
    """Run the full pipeline: generate data, train, evaluate, and save results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=os.path.dirname(__file__))
    parser.add_argument("--train-samples", type=int, default=2000)
    parser.add_argument("--val-samples", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--N", type=int, default=3)
    parser.add_argument("--M", type=int, default=2)
    parser.add_argument("--coeff-bound", type=int, default=4)
    parser.add_argument("--run-name", default="run1")
    args = parser.parse_args()

    data_dir = os.path.join(args.root, "dataset")
    os.makedirs(data_dir, exist_ok=True)
    db = BifurcationDB(os.path.join(data_dir, "bifurcations.db"))

    generator = BifurcationDatasetGenerator(
        N=args.N, M=args.M, coeff_bound=args.coeff_bound, image_size=args.image_size
    )

    print(f"Generating {args.train_samples} training images...")
    generator.generate_dataset(args.train_samples, os.path.join(data_dir, "train"), db, split="train")

    print(f"Generating {args.val_samples} validation images...")
    generator.generate_dataset(args.val_samples, os.path.join(data_dir, "val"), db, split="val")

    train_ids, train_paths, train_labels, _ = db.fetch_split("train")
    val_ids, val_paths, val_labels, val_types = db.fetch_split("val")
    print(f"Loaded {len(train_paths)} train / {len(val_paths)} val samples from the DB.")

    config = ModelConfig.for_polynomial(args.N, args.M, image_size=args.image_size)
    trainer = BifurcationTrainer(config)

    train_loader = trainer.make_loader(train_paths, train_labels, batch_size=args.batch_size, shuffle=True)
    val_loader = trainer.make_loader(val_paths, val_labels, batch_size=args.batch_size, shuffle=False)

    model, history = trainer.train(
        train_loader,
        val_loader,
        epochs=args.epochs,
        save_path=os.path.join(data_dir, "trained_model.pth"),
    )
    plot_history(history, os.path.join(data_dir, "training_history.png"))

    metrics = trainer.evaluate(model, val_loader)
    print(f"Final val MSE={metrics['mse']:.4f} MAE={metrics['mae']:.4f}")

    # Log every val sample's prediction/error to the DB, tied to this run name.
    per_sample_mae = abs(metrics["predictions"] - metrics["targets"]).mean(axis=1)
    per_sample_mse = ((metrics["predictions"] - metrics["targets"]) ** 2).mean(axis=1)
    for sample_id, pred, mae, mse in zip(val_ids, metrics["predictions"], per_sample_mae, per_sample_mse):
        db.add_eval_result(sample_id, args.run_name, pred, float(mae), float(mse))

    print("\nError by bifurcation type (lower is better):")
    for bif_type, mean_mae, n in db.error_by_type(args.run_name):
        print(f"  {bif_type:15s} mean_mae={mean_mae:.4f}  n={n}")

    db.close()
    print("\nTraining pipeline complete.")


if __name__ == "__main__":
    main()

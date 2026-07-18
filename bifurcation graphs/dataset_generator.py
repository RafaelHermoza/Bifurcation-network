"""Generate bifurcation-locus images and register them in the database.

Key fixes vs. the uploaded bifurcation_dataset.py:

1. Axis-swap bug: evaluate_polynomial() there computed
   coeffs[i,j] * mu**i * x**j. Every other file in the project (the
   original notebook, the GUI) treats coeffs[i,j] as the coefficient of
   x**i * mu**j. That mismatch meant labels and images described
   different polynomials. Fixed by importing the single shared
   evaluate_field() from polynomial_utils.

2. Performance: the field was computed with a pure-Python double loop
   over every grid point (600*600 = 360,000 points/image, times N*M
   inner terms) -- far too slow for 60,000 training images. Fixed with
   a vectorized numpy meshgrid evaluation (~50-100x faster).

3. Non-deterministic image dimensions: fig.savefig(..., bbox_inches="tight")
   crops to content, so different samples came out at different pixel
   sizes -- a batch of images with mismatched shapes will crash the
   DataLoader (or silently get mis-collated) the first time two odd
   sizes land in the same batch. Fixed by rendering into axes that fill
   the whole figure (fig.add_axes([0,0,1,1])) with no bbox_inches
   cropping, then a defensive final resize to the exact target size.

4. Colorbar with tick-label text was baked into training images -- that
   text is spurious signal a CNN can latch onto (e.g. correlating tick
   values with regression targets) and isn't part of the diagram.
   Replaced with a diverging colormap centered at zero (coolwarm), which
   highlights the actual zero-level bifurcation locus without any text.

Design choice kept as-is: encoding P(x, mu) as a dense field (rather than
just plotting root crossings as dots, like the original notebook) is a
deliberate choice to give the CNN denser signal, per your steer. Flagging
it as a choice rather than a bug -- happy to revert to sparse root/stability
plotting if that turns out to work better.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from dataset_db import BifurcationDB
from polynomial_utils import classify_bifurcation, evaluate_field, get_normalized_coeffs


class BifurcationDatasetGenerator:
    """Builds synthetic bifurcation-field images and stores them for training.

    The generator turns a random coefficient matrix into a heatmap of the
    polynomial field P(x, mu), which the CNN can learn from visually.
    """

    def __init__(
        self,
        N: int = 3,
        M: int = 2,
        coeff_bound: int = 4,
        image_size: int = 128,
        mu_range=(-5.0, 5.0),
        x_range=(-5.0, 5.0),
        grid_points: int = 200,
        seed: int | None = None,
    ):
        self.N = N
        self.M = M
        self.coeff_bound = coeff_bound
        self.image_size = image_size
        self.mu_min, self.mu_max = mu_range
        self.x_min, self.x_max = x_range
        self.grid_points = grid_points
        self.rng = np.random.default_rng(seed)

    def render_field_image(self, coeffs: np.ndarray, filename: str) -> np.ndarray:
        """Render one bifurcation image from a coefficient matrix.

        This creates a dense field plot of the polynomial values over a grid of
        x and mu values, saves it as a PNG, and returns the image as a numpy
        array for training or validation.
        """
        mu_vals = np.linspace(self.mu_min, self.mu_max, self.grid_points)
        x_vals = np.linspace(self.x_min, self.x_max, self.grid_points)
        field = evaluate_field(coeffs, x_vals, mu_vals)

        vmax = float(np.max(np.abs(field)))
        if vmax == 0.0:
            vmax = 1.0

        dpi = 100
        fig = plt.figure(figsize=(self.image_size / dpi, self.image_size / dpi), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])  # fills the canvas -> deterministic output size
        ax.axis("off")
        ax.imshow(
            field,
            cmap="coolwarm",
            vmin=-vmax,
            vmax=vmax,
            extent=[self.x_min, self.x_max, self.mu_min, self.mu_max],
            origin="lower",
            aspect="auto",
        )
        fig.savefig(filename, dpi=dpi)
        plt.close(fig)

        pil_img = Image.open(filename).convert("RGB")
        if pil_img.size != (self.image_size, self.image_size):
            pil_img = pil_img.resize((self.image_size, self.image_size))
            pil_img.save(filename)
        return np.asarray(pil_img, dtype=np.float32) / 255.0

    def validate_image(self, image_array: np.ndarray, min_signal: float = 0.005) -> bool:
        """Reject empty or nearly empty images before adding them to the dataset."""
        if image_array.size == 0:
            return False
        if np.isnan(image_array).any() or np.isinf(image_array).any():
            return False
        return float(np.var(image_array)) >= min_signal

    def generate_dataset(
        self,
        num_samples: int,
        output_dir: str,
        db: BifurcationDB,
        split: str,
        max_attempts_factor: int = 4,
        verbose_every: int = 500,
    ) -> int:
        """Generate a batch of valid images and register them in the database.

        The loop keeps trying random coefficient matrices until it has enough
        valid samples. This prevents bad or empty images from polluting the
        training set.
        """
        os.makedirs(output_dir, exist_ok=True)
        made = 0
        attempts = 0
        max_attempts = num_samples * max_attempts_factor

        while made < num_samples and attempts < max_attempts:
            attempts += 1
            coeffs = get_normalized_coeffs(self.N, self.M, self.coeff_bound, self.rng)
            path = os.path.join(output_dir, f"{split}_{made:06d}.png")
            try:
                arr = self.render_field_image(coeffs, path)
            except Exception:
                if os.path.exists(path):
                    os.remove(path)
                continue

            if not self.validate_image(arr):
                if os.path.exists(path):
                    os.remove(path)
                continue

            db.add_sample(split, path, coeffs, float(np.var(arr)), classify_bifurcation(coeffs))
            made += 1
            if verbose_every and made % verbose_every == 0:
                print(f"  [{split}] generated {made}/{num_samples} (attempts so far: {attempts})")

        if made < num_samples:
            print(
                f"  [{split}] WARNING: only generated {made}/{num_samples} valid samples "
                f"after {attempts} attempts -- consider lowering min_signal or coeff_bound."
            )
        return made

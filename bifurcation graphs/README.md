# Bifurcation-to-Coefficients: debugged pipeline

## What changed and why

Your uploads split into two disconnected generations of the project:

- **Legacy / Colab (`bifurcation_to_coefficients_start.py`, `gemini-code-...py`, `new.py`, `launch.py`)** — TensorFlow/Keras training, hand-built PyTorch GUI that loads Keras weights out of a `.npz` file via a hacky transpose, dot-plot bifurcation diagrams colored by stability.
- **Newer refactor (`bifurcation_dataset.py`, `bifurcation_model.py`, `train_pipeline.py`)** — pure PyTorch, saves `.pth` checkpoints, dense-field heatmap images instead of dot plots.

**These two pipelines are incompatible with each other**: the GUI (`gemini-code-...py`) only knows how to load `.npz` Keras weights, but the new training pipeline saves a PyTorch `state_dict` via `torch.save(...)` — it can never load what the new trainer produces. I did not try to reconcile these two into one GUI; I rebuilt the *generation → database → training → error-analysis* path (the part your message described), using the newer pipeline as the base. The dot-plot GUI in `gemini-code-1783713859336.py` is left untouched and still only compatible with the legacy Keras export — flag if you want that reconnected to the new model, it's a separate task.

### Real bugs fixed (confirmed by running them, not just reading)

1. **Axis-swap in `evaluate_polynomial`** (`bifurcation_dataset.py`): it computed `coeffs[i,j] * mu**i * x**j`, but every other file (`classify_bifurcation`, the notebook's `generate_bifurcation_image`, the GUI) treats `coeffs[i,j]` as the coefficient of `x**i * mu**j`. Confirmed with a saddle-node test case: expected `f(x=1, mu=2) = 1`, uploaded code returned `-3.0`. This meant the rendered images and the coefficient labels described *different* polynomials — the network was being trained against the wrong ground truth. Fixed by centralizing polynomial evaluation in `polynomial_utils.py`, imported everywhere.

2. **Double image normalization** (`bifurcation_model.py`): `plt.imread` already returns PNG pixels as float32 in `[0, 1]` (verified directly), but `BifurcationImageDataset.__getitem__` divided by 255 again, crushing every pixel to ~0.0004 — near-zero signal.

3. **Broken transform pipeline** (`bifurcation_model.py`): the code manually transposed to `(C, H, W)` and normalized, then ran the array through `torchvision.transforms.Compose([ToTensor(), Normalize(...)])`. `ToTensor()` expects `(H, W, C)` input and will re-permute whatever it's given — confirmed a `(3, 20, 20)` array comes out as `(20, 3, 20)`. This crashes the first `Conv2d` once shapes stop lining up by coincidence. Fixed by doing the conversion once, manually, in the right order.

4. **Nondeterministic image size**: `fig.savefig(..., bbox_inches="tight")` crops to content, so different polynomials could render to different pixel dimensions — a DataLoader batch mixing two sizes fails. Fixed by rendering into axes that fill the whole canvas (`fig.add_axes([0,0,1,1])`, no cropping) plus a defensive resize.

5. **Pure-Python double loop for field generation**: 600×600 grid points × looped Python floats made dataset generation the bottleneck — impractical at 60,000 images. Replaced with a vectorized `numpy` meshgrid evaluation.

6. **No real database**: metadata was a single JSON file written once at the end. `dataset_db.py` adds a real SQLite DB with `samples` and `eval_results` tables, so "which bifurcation types is the network bad at" is a live SQL query (see `BifurcationDB.error_by_type`), not something you have to recompute from scratch each time.

7. **`output_dim` hardcoded to 12**: had to be kept in sync by hand with `(N+1)*(M+1)`. Now derived automatically via `ModelConfig.for_polynomial(N, M)`.

### Design choice kept, not changed

The move from sparse root/stability dot-plots to a dense `P(x, mu)` field heatmap (your "richer input" idea) is kept — I switched the colormap from `viridis + colorbar` to a zero-centered diverging colormap (`coolwarm`, no colorbar) so the actual bifurcation locus (the zero-crossing) is what visually stands out, and dropped the colorbar because its tick-label text was baked into the training image as spurious signal.

## Files

- `polynomial_utils.py` — single source of truth for polynomial evaluation, coefficient sampling, classification heuristic.
- `dataset_db.py` — SQLite schema + helper class (`BifurcationDB`).
- `dataset_generator.py` — generates images, validates them, writes rows to the DB.
- `model.py` — `BifurcationCNN`, dataset loader, trainer.
- `train_pipeline.py` — CLI entry point tying it all together.

## Running it

Small smoke test:

```bash
python run_smoke_test.py
```

Full training run:

```bash
python train_pipeline.py --train-samples 60000 --val-samples 10000 --epochs 10 --run-name run1
```

Useful flags: `--N`, `--M`, `--coeff-bound`, `--image-size`, `--batch-size`. Everything lands in `dataset/` next to the script: images, `bifurcations.db`, `trained_model.pth`, `training_history.png`.

## Previewing predictions and images

A lightweight inspection script is available to render a sample bifurcation field and save the network's predicted coefficient vector for inspection:

```bash
python gui_app.py --model dataset/trained_model.pth --N 3 --M 2 --image-size 128
```

This writes a preview image and a text file with the prediction to `dataset/gui_preview/`.

## Verification status

The project now includes:
- a smoke-test entry point for quick end-to-end validation,
- a simple preview/inspection workflow for sample images and predictions,
- a SQLite-backed evaluation report for per-type error analysis.

The current training setup is suitable for small-scale verification and can be scaled up once the environment is ready for larger runs.

## Querying the DB later

```python
from dataset_db import BifurcationDB
db = BifurcationDB("dataset/bifurcations.db")
db.error_by_type("run1")          # mean MAE per bifurcation class
db.worst_samples("run1", limit=20)  # highest-error individual images to eyeball
```

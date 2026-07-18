# Bifurcation Network Project Guide

## 1. Project overview

This project trains a convolutional neural network (CNN) to predict the coefficients of a polynomial that defines a bifurcation diagram. Instead of feeding the network raw numbers directly, it is trained on visual representations of the polynomial field $P(x, \mu)$ as 2D heatmap images.

The overall workflow is:

1. Generate synthetic polynomial coefficient matrices.
2. Render them as bifurcation-field images.
3. Store samples in a SQLite database.
4. Train a CNN to regress the coefficient vector from the image.
5. Evaluate the model and inspect its predictions.

This approach is useful because the network learns patterns visually rather than from a handcrafted list of coefficients.

---

## 2. Main files and what they do

### [dataset_generator.py](dataset_generator.py)
This file is responsible for creating synthetic training data.

It does three important things:
- samples random coefficient matrices,
- evaluates the polynomial field over a grid of $x$ and $\mu$ values,
- renders the result as an image.

The main class is `BifurcationDatasetGenerator`.

Key methods:
- `render_field_image(...)`: creates one image from one coefficient matrix.
- `validate_image(...)`: rejects empty or nearly empty images.
- `generate_dataset(...)`: repeatedly creates images until enough valid ones are collected.

### [dataset_db.py](dataset_db.py)
This file stores metadata and evaluation history in SQLite.

It contains the `BifurcationDB` class, which manages tables such as:
- `samples`: one row per generated image, with path, coefficients, and label.
- `eval_results`: one row per validation prediction with its error.

This is useful because it lets you inspect which bifurcation types the model is performing poorly on.

### [polynomial_utils.py](polynomial_utils.py)
This is the mathematical core of the project.

It contains functions that:
- generate normalized coefficient matrices,
- evaluate the polynomial field over a grid,
- derive a 1D polynomial in $x$ at a fixed $\mu$,
- compute a derivative for local stability reasoning,
- assign a heuristic bifurcation label.

### [model.py](model.py)
This file defines the CNN and the training logic.

Key items:
- `ModelConfig`: architecture configuration.
- `BifurcationImageDataset`: dataset wrapper for image files.
- `BifurcationCNN`: the network used for regression.
- `BifurcationTrainer`: handles training and evaluation.

### [train_pipeline.py](train_pipeline.py)
This is the main training entry point.

It:
- creates the dataset directory,
- generates train/validation samples,
- loads them from the DB,
- trains the model,
- saves the model checkpoint,
- plots training history,
- records evaluation metrics to the DB.

### [gui_app.py](gui_app.py)
This script is a lightweight inspection tool.

It can render a sample field image and save a bundle of files showing:
- the input image,
- a bar plot of true vs predicted coefficients,
- a text report with the prediction error.

---

## 3. How the training pipeline works

The pipeline is intentionally modular.

### Step 1: Generate data
The generator creates random coefficient matrices and turns them into images.

These images are the network’s input.

### Step 2: Store metadata
Each generated sample is written to the SQLite database. The database keeps:
- where the image is stored,
- the coefficient matrix,
- the split (train/val),
- a heuristic bifurcation-type label.

### Step 3: Train the CNN
The network receives the image and learns to predict the coefficient vector.

The training target is the coefficient matrix flattened into a vector.

### Step 4: Evaluate and analyze
After training, the model is checked on validation samples. The results are saved into the database so you can later inspect which classes are harder.

---

## 4. How to run the project

### 4.1 Prerequisites
Make sure Python is installed and the project virtual environment exists.

The workspace is already configured to use:
- [bif new/.venv](../.venv)

### 4.2 Activate the environment
In PowerShell:

```powershell
& "C:\Users\rafaa\Downloads\bif new\.venv\Scripts\Activate.ps1"
```

If PowerShell blocks the script, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 4.3 Run the smoke test
This is the quickest way to confirm the whole pipeline works.

```powershell
cd "C:\Users\rafaa\Downloads\bif new\bifurcation graphs"
python run_smoke_test.py
```

### 4.4 Run the full training pipeline
```powershell
cd "C:\Users\rafaa\Downloads\bif new\bifurcation graphs"
python train_pipeline.py --train-samples 200 --val-samples 50 --epochs 3 --batch-size 8 --image-size 64 --N 3 --M 2 --coeff-bound 3 --run-name demo
```

### 4.5 Generate the GUI preview bundle
```powershell
cd "C:\Users\rafaa\Downloads\bif new\bifurcation graphs"
python gui_app.py --model dataset/trained_model.pth --N 3 --M 2 --image-size 128
```

---

## 5. Where to modify the project

### 5.1 Increase the number of training points
The easiest way to create more training samples is to change the arguments passed to the training pipeline.

In [train_pipeline.py](train_pipeline.py), the relevant arguments are:
- `--train-samples`
- `--val-samples`

For example:

```powershell
python train_pipeline.py --train-samples 6000 --val-samples 1000 --epochs 10 --run-name run2
```

You can also change the default values directly in the argument parser inside `main()` if you want a permanent change.

### 5.2 Change the network layout
The CNN architecture is defined in [model.py](model.py).

The most relevant settings are:
- `num_blocks`
- `base_channels`
- `hidden_dim`
- `dropout`
- `use_batch_norm`

For example, if you want a deeper or wider network, change:

```python
num_blocks = 3
base_channels = 32
hidden_dim = 256
```

to something like:

```python
num_blocks = 4
base_channels = 64
hidden_dim = 512
```

### 5.3 Change the polynomial size
The polynomial order is controlled by `N` and `M` in the training pipeline.

In [train_pipeline.py](train_pipeline.py), the CLI options are:
- `--N`
- `--M`

These affect the shape of the coefficient matrix and therefore the output dimension.

The output dimension is automatically derived from:

```python
(N + 1) * (M + 1)
```

### 5.4 Change image size and resolution
The image size is controlled by:
- `--image-size` in [train_pipeline.py](train_pipeline.py)
- `image_size` in [model.py](model.py)
- `image_size` in [dataset_generator.py](dataset_generator.py)

Larger images can capture more detail but also increase training cost.

### 5.5 Change the synthetic data difficulty
The synthetic data is controlled by:
- `coeff_bound` in [train_pipeline.py](train_pipeline.py)
- `coeff_bound` in [dataset_generator.py](dataset_generator.py)

A higher coefficient bound makes the samples more varied and often harder.

---

## 6. Important considerations for future use

### 6.1 Training cost grows quickly
Generating more samples and using larger images will increase training time substantially.

A good workflow is:
1. test with a small dataset,
2. confirm that the model learns,
3. scale up gradually.

### 6.2 The current model is a good baseline, not the final word
The current architecture is simple and works as a starting point. If performance is not good enough, the likely next improvements are:
- increase the number of samples,
- increase image resolution,
- enlarge the network,
- use more epochs,
- balance the dataset by bifurcation type.

### 6.3 The current labels are synthetic
The labels are generated by the project itself. That is useful for prototyping, but if you later want a more realistic benchmark, you should replace the synthetic data with real bifurcation examples or curated labels.

### 6.4 The database is useful for analysis
The database is not only for storage; it is also a debugging tool.

You can use it to answer questions like:
- which bifurcation types are hardest?
- which samples have the highest error?
- how does performance change across runs?

### 6.5 The GUI preview is mainly for inspection
The GUI preview is not a full interactive interface yet. It is mainly meant for quick visual inspection of the input field and the model’s prediction.

---

## 7. Expected outputs

After running the training pipeline, you should see:
- a trained model checkpoint at `dataset/trained_model.pth`,
- a SQLite database at `dataset/bifurcations.db`,
- a training plot at `dataset/training_history.png`.

After running the GUI preview script, you should see:
- a preview image,
- a comparison plot,
- a prediction report text file.

---

## 8. Recommended workflow for future development

1. Start with a small smoke test.
2. Confirm that the model trains and saves output.
3. Increase the dataset size gradually.
4. Increase image resolution only after convergence is stable.
5. Adjust the network depth/width if training becomes too weak.
6. Use the database to inspect the worst-performing samples.

---

## 9. Summary

This project is a compact pipeline for:
- generating synthetic bifurcation-field images,
- training a CNN to predict polynomial coefficients,
- storing results in a database,
- inspecting predictions visually.

If you want to generate more training points, increase the `--train-samples` argument. If you want to change the architecture, modify the CNN settings in [model.py](model.py). If you want to change the visual richness of the data, modify the rendering and image-size settings in [dataset_generator.py](dataset_generator.py).

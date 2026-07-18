# Bifurcation-to-Coefficients Project

This project generates synthetic bifurcation-field images, stores them in a SQLite database, trains a CNN to predict polynomial coefficients, and provides a lightweight inspection workflow for previewing predictions.

## What this project does

- Generates synthetic polynomial-field images from coefficient matrices.
- Saves samples and evaluation results to SQLite.
- Trains a PyTorch CNN to map input images to coefficient vectors.
- Evaluates the model and reports errors by bifurcation type.
- Provides a simple GUI-style preview script for inspecting predictions.
- Includes a Docker-based setup for sharing the project with others.

## Project layout

- bifurcation graphs/README.md — project overview and history
- bifurcation graphs/dataset_generator.py — image generation and validation
- bifurcation graphs/dataset_db.py — SQLite storage helpers
- bifurcation graphs/model.py — CNN architecture and training logic
- bifurcation graphs/polynomial_utils.py — shared polynomial math and bifurcation classification
- bifurcation graphs/train_pipeline.py — end-to-end training pipeline
- bifurcation graphs/gui_app.py — prediction preview / inspection workflow
- bifurcation graphs/run_smoke_test.py — quick smoke test
- Dockerfile — container build instructions
- docker-compose.yml — optional compose-based run flow
- requirements.txt — Python dependencies

## Requirements

You need:

- Python 3.10 or newer
- pip
- optional: Docker

## Option 1: Run locally on Windows PowerShell

### 1) Clone the repository

```powershell
git clone https://github.com/RafaelHermoza/Bifurcation-network.git
cd Bifurcation-network
```

### 2) Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process RemoteSigned
.\.venv\Scripts\Activate.ps1
```

### 3) Install dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### 4) Run the smoke test

```powershell
python "bifurcation graphs/run_smoke_test.py"
```

This creates a quick training run and verifies that the full pipeline works.

### 5) Run the full training pipeline

```powershell
python "bifurcation graphs/train_pipeline.py" --train-samples 6000 --val-samples 1200 --epochs 10 --run-name local_run
```

Useful arguments:

- --train-samples
- --val-samples
- --epochs
- --batch-size
- --image-size
- --N
- --M
- --coeff-bound
- --run-name

### 6) Preview predictions

```powershell
python "bifurcation graphs/gui_app.py" --model dataset/trained_model.pth --N 3 --M 2 --image-size 128
```

This writes preview outputs into the dataset/gui_preview folder.

## Option 2: Run with Docker

### 1) Build the image

```bash
docker build -t bifurcation-project .
```

### 2) Run the default smoke test

```bash
docker run --rm bifurcation-project
```

### 3) Run training inside the container

```bash
docker run --rm -it bifurcation-project python "bifurcation graphs/train_pipeline.py" --train-samples 200 --val-samples 50 --epochs 2 --run-name docker_run
```

### 4) Use Docker Compose

```bash
docker compose up --build
```

## Output files

After running the pipeline, you should see outputs under the dataset folder:

- trained_model.pth
- bifurcations.db
- training_history.png
- generated PNG images
- gui_preview/ preview files

## Troubleshooting

### Virtual environment activation fails

Run:

```powershell
Set-ExecutionPolicy -Scope Process RemoteSigned
```

### Module import errors

Make sure the environment is activated and dependencies are installed:

```powershell
pip install -r requirements.txt
```

### PyTorch install issues

If your machine has limited support for CUDA, the code will automatically fall back to CPU.

## Notes

The project is designed for experimentation. If you want better accuracy, the main levers are:

- more training samples,
- higher image resolution,
- more epochs,
- a larger model architecture.

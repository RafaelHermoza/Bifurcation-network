import os
import shutil
import subprocess
import sys

root = os.path.dirname(os.path.abspath(__file__))
os.chdir(root)

print('Running smoke test for dataset generation and model training...')
print('Using Python:', sys.executable)

cmd = [sys.executable, 'train_pipeline.py', '--train-samples', '20', '--val-samples', '10', '--epochs', '1', '--batch-size', '4', '--image-size', '64', '--N', '3', '--M', '2', '--coeff-bound', '3', '--run-name', 'smoke_test']
proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
print('returncode=', proc.returncode)
if proc.stdout:
    print(proc.stdout)
if proc.stderr:
    print(proc.stderr)

if os.path.exists(os.path.join(root, 'dataset', 'trained_model.pth')):
    print('trained_model.pth created')
if os.path.exists(os.path.join(root, 'dataset', 'bifurcations.db')):
    print('bifurcations.db created')

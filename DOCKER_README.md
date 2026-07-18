# Docker packaging for the bifurcation project

This folder now contains a Docker setup for sharing the project with another person.

## Files added
- Dockerfile: builds the Python environment and runs the project
- requirements.txt: Python dependencies
- docker-compose.yml: optional compose entry point
- .dockerignore: keeps the image small

## Build the image
From this folder:

```bash
docker build -t bifurcation-project .
```

## Run the default smoke test
```bash
docker run --rm bifurcation-project
```

## Run a training job inside the container
```bash
docker run --rm -it bifurcation-project python "bifurcation graphs/train_pipeline.py" --train-samples 200 --val-samples 50 --epochs 2 --run-name docker_run
```

## Notes
- The container uses the project code from the current folder.
- Output artifacts such as generated images and the SQLite database are written under the project’s dataset folder when mounted.

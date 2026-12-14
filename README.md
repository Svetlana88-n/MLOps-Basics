# MLOps Basics

An educational Python project for the MLOps Basics course.

Implements regression metrics for evaluating pressure forecasts (in hPa):

- **RMSE** — Root Mean Squared Error
- **MAE** — Mean Absolute Error

Both functions are type-annotated and validate input lengths.

## Getting Started

Install [uv](https://docs.astral.sh/uv/), then clone the repository and install the dependencies:

```
git clone https://github.com/Svetlana88-n/MLOps-Basics.git
cd MLOps-Basics
uv sync
```

Run the project:

```
uv run mlops-basics
```

```
Pressure RMSE: 0.5874 hPa
```
## Code Quality
The project uses Ruff for linting and formatting and ty for static type checking.

```
uv run ruff check .
uv run ruff format --check .
uv run ty check
```
## Project Structure

```text
.
├── src/
│   └── mlops_basics/
│       ├── __init__.py  
│       └── __main__.py  
├── pyproject.toml       
├── uv.lock
└── README.md
```
## HW3. DVC

Two-stage pipeline:

- `generate` — generates 1000 rows of synthetic pressure data into `data/raw.csv`
- `summarize` — computes summary statistics and writes `reports/summary.json`

Parameters live in `params.yaml`. Run the pipeline:

    uv run dvc repro
    uv run dvc dag
    uv run dvc status

Remote is a local folder `../mlops-store`:

    uv run dvc push
    uv run dvc pull

## HW4. Tests

Tests are in `tests/` with markers:

- `unit` — metrics and generator unit tests
- `property` — Hypothesis-based tests
- `smoke` — smoke checks
- `e2e` — end-to-end CLI test

Run all tests:

    uv run pytest -v

Run by marker:

    uv run pytest -m unit -v
    uv run pytest -m property -v
    uv run pytest -m smoke -v
    uv run pytest -m e2e -v

## HW5. MLflow

Experiment: `pressure-forecast`.

Start UI:

    uv run mlflow ui --port 5001

Train with tracking:

    uv run python scripts/train.py --epochs 40 --track --run-name baseline
    uv run python scripts/train.py --epochs 40 --track --run-name smaller-lr --lr 0.0005
    uv run python scripts/train.py --epochs 40 --track --run-name wider --hidden 64 32

Results:

| Run | lr | hidden | val_rmse | val_mae |
|---|---|---|---|---|
| baseline | 0.001 | 32/16 | 0.6629 | 0.5264 |
| smaller-lr | 0.0005 | 32/16 | 0.7681 | 0.6027 |
| wider | 0.001 | 64/32 | 0.5681 | 0.4506 |

Best: `wider`.
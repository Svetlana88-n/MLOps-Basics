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
## DVC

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

## Tests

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

## MLflow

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

## DVC experiments and profiling

DVC stage `train` added to `dvc.yaml`. Parameters in `params.yaml`:

    train:
      epochs: 40
      lr: 0.001
      batch_size: 64
      seed: 42

Run training via DVC:

    uv run dvc repro

DVC experiments with different epochs:

    uv run dvc exp run -n "epochs-20" -S "train.epochs=20"
    uv run dvc exp run -n "epochs-40" -S "train.epochs=40"
    uv run dvc exp run -n "epochs-60" -S "train.epochs=60"

Compare:

    uv run dvc exp show --no-pager

Results:

| Experiment | epochs | val_rmse | val_mae |
|---|---|---|---|
| epochs-20 | 20 | 0.7791 | 0.6094 |
| epochs-40 | 40 | 0.6629 | 0.5264 |
| epochs-60 | 60 | 0.6210 | 0.5024 |

Best: `epochs-60`. Apply it:

    uv run dvc exp apply epochs-60

## ONNX export and MLflow registry

Export model to ONNX and check parity (PyTorch vs ONNX Runtime):

    uv run python scripts/export.py

Output: `artifacts/model.onnx`, `reports/onnx_validation.json`.

Register model in MLflow Model Registry with alias `champion`:

    uv run python scripts/registry.py

Output: `reports/registry.json`.

DVC stage `export` added to `dvc.yaml`:

    uv run dvc repro

Parity results:

| batch | max_diff |
|---|---|
| 1 | 2.98e-08 |
| 4 | 1.19e-07 |
| 32 | 2.38e-07 |

Model name: `pressure-regressor`, alias: `champion`.

## Docker

Two images:

- `pressure-train:local` — training image (CPU PyTorch)
- `pressure-api:v1` — inference image (ONNX Runtime + FastAPI, no PyTorch)

Build training image:

    docker build -f Dockerfile.train -t pressure-train:local .

Run training in container (mount data):

    docker run --rm -v %cd%/data:/app/data pressure-train:local

Build inference image:

    docker build -f Dockerfile.serve -t pressure-api:v1 .

Run API container (mount model):

    docker run --rm -p 8000:8000 -e MODEL_PATH=/app/artifacts/model.onnx -v %cd%/artifacts:/app/artifacts pressure-api:v1

Check API:

    curl http://127.0.0.1:8000/health
    curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"features\":[[15.0,60.0,5.0,12.0]]}"

Example response: `{"predictions":[1001.23]}`.

Note: ONNX model includes denormalization (y_std * model(x) + y_mean), so predictions are in hPa.


##  Docker Compose

Two services: `mlflow` (port 5001) and `training` (depends on mlflow healthcheck).

Start MLflow:

    docker compose up -d mlflow

Check status:

    docker compose ps

Run training:

    docker compose run --rm training

MLflow UI: http://localhost:5001

Experiment: `pressure-forecast`, run: `compose-run`, final_val_rmse: 0.6629.

![MLflow UI](docs/mlflow.png)

Stop:

    docker compose down

##  Kubernetes

Manifests in `k8s/`: namespace, deployment (3 replicas), service (NodePort 30080).

Create kind cluster and load image:

    kind create cluster --name pressure-cluster
    kind load docker-image pressure-api:v1 --name pressure-cluster

Apply manifests:

    kubectl apply -f k8s/namespace.yaml
    kubectl apply -f k8s/deployment.yaml
    kubectl apply -f k8s/service.yaml

Check pods:

    kubectl -n pressure-stage get pods

Port-forward and check API:

    kubectl -n pressure-stage port-forward service/pressure-api 8080:80
    curl http://127.0.0.1:8080/health
    curl -X POST http://127.0.0.1:8080/predict -H "Content-Type: application/json" -d "{\"features\":[[15.0,60.0,5.0,12.0]]}"

Scaling:

    kubectl -n pressure-stage scale deployment/pressure-api --replicas=5
    kubectl -n pressure-stage scale deployment/pressure-api --replicas=3

Rollback:

    kubectl -n pressure-stage rollout history deployment/pressure-api
    kubectl -n pressure-stage rollout undo deployment/pressure-api


##ConfigMap, Secret, PVC, Quota

ConfigMap `pressure-api-config`: `MODEL_PATH`, `APP_VERSION`.

Secret `pressure-api-secret`: `API_KEY`. Created with:

    kubectl -n pressure-stage create secret generic pressure-api-secret --from-literal=API_KEY=my-secret-key-123 --dry-run=client -o yaml | kubectl apply -f -

PVC `pressure-models` (1Gi): init-container copies model files to the volume.

ResourceQuota `pressure-quota`: limits.cpu=2, limits.memory=2Gi, pods=10.

LimitRange `pressure-limits`: defaults requests 100m/128Mi, limits 500m/512Mi.

Apply:

    kubectl apply -f k8s/configmap.yaml
    kubectl apply -f k8s/pvc.yaml
    kubectl apply -f k8s/quota.yaml
    kubectl apply -f k8s/deployment.yaml

Checks:

- `/health` without key: `{"status":"ok","model_path":"/app/artifacts/model.onnx","version":"0.1.0"}`
- `/predict` without key: 401 `{"detail":"invalid or missing API key"}`
- `/predict` with `X-API-Key: my-secret-key-123`: 200 `{"predictions":[1001.23]}`
- Delete pods: Deployment recreates 3 pods, PVC stays `Bound`
- Scale to 5: only 4 pods created (quota limits.cpu=2)


## Kubernetes configuration check

Script `k8s/check.py` verifies ConfigMap, Secret, PVC, quota and API endpoints.

Run (requires kind cluster running and port-forward on 8080):

    kubectl -n pressure-stage port-forward service/pressure-api 8080:80
    uv run python k8s/check.py

Checks:

- pods: 3 pods in Running
- PVC: Bound
- quota: limits.cpu present
- `/health`: version=0.1.0 (from ConfigMap)
- `/predict` without key: 401
- `/predict` with `X-API-Key`: 200, prediction ~1001

All checks pass.

## CI/CD

GitHub Actions workflow in `.github/workflows/ci.yml`.

On push to `main`:

- `test` job: `uv sync --frozen`, `uv run pytest -v` (15 tests)
- `build` job: `docker build -f Dockerfile.serve -t pressure-api:ci .`

Both jobs pass.


## Helm

Helm chart in `helm/pressure-api/`: `Chart.yaml`, `values.yaml`, `templates/` (configmap, service, deployment).

Lint:

    helm lint helm/pressure-api

Install:

    helm install pressure-api helm/pressure-api --namespace pressure-stage

List:

    helm list -n pressure-stage

Upgrade (change appVersion):

    helm upgrade pressure-api helm/pressure-api --namespace pressure-stage --set config.appVersion=helm-v2

Rollback:

    helm rollback pressure-api 1 --namespace pressure-stage

History:

    helm history pressure-api --namespace pressure-stage

Verified: install (rev 1, version helm-v1), upgrade (rev 2, helm-v2), rollback (rev 3, helm-v1).


##  Apache Airflow

DAG `pressure_pipeline` in `airflow/dags/pressure_dag.py`:

- `wait_for_raw_csv` — FileSensor, waits for `/opt/airflow/project/data/raw.csv`
- `summarize` — BashOperator, runs `PYTHONPATH=src python -m mlops_basics.summarize`

Run Airflow:

    docker compose -f docker-compose.airflow.yaml up -d

Airflow UI: http://localhost:8080 (admin / admin)

Trigger DAG `pressure_pipeline` in UI. Both tasks succeed.

![Airflow DAG](docs/airflow_dag.png)

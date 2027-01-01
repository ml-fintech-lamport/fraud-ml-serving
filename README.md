
# Fraud ML Serving

Versioned machine learning inference service for the FinTech Fraud Detection MLOps Platform.

## 1. Overview

This repository implements the model-serving component of the FinTech platform using FastAPI, MLflow, Docker and Prometheus.

The service is responsible for:

- Loading a versioned MLflow model.
- Verifying model predictions against a reference fingerprint.
- Serving calibrated fraud probabilities.
- Providing prediction uncertainty.
- Exposing health and readiness endpoints.
- Publishing inference metrics.
- Handling temporary model-loading failures.

The service does not train models or make final banking decisions.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Runtime |
| FastAPI | REST inference API |
| Uvicorn | ASGI server |
| MLflow 3.18.0 | Model registry and loading |
| Scikit-learn | Calibrated model inference |
| XGBoost | Fraud classification |
| Skops | Model serialization |
| Prometheus | Monitoring metrics |
| Pytest | Automated testing |
| Docker | Containerization |
| Kubernetes | Target deployment environment |

## 3. Architecture

```mermaid
flowchart LR
    ML[ML Research] --> Registry[MLflow Model Registry]
    Registry --> Loader[Model Loader]
    Reference[Reference Transactions] --> Fingerprint
    Loader --> Fingerprint[Fingerprint Verification]
    Fingerprint --> Predictor[Predictor]
    Backend[Spring Boot Risk Management] --> API[FastAPI]
    API --> Predictor
    API --> Metrics[Prometheus Metrics]
    Metrics --> Grafana
```

The model is loaded once during application initialization.

The application remains alive during model loading but does not accept inference requests until initialization and fingerprint verification succeed.

## 4. Repository Structure

```text
fraud-ml-serving/
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── fingerprint.py
│   ├── main.py
│   ├── metrics.py
│   ├── middleware.py
│   ├── model_loader.py
│   ├── predictor.py
│   ├── schemas.py
│   └── startup.py
├── scripts/
│   └── verify_model.py
├── tests/
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

Model artifacts and credentials are excluded from version control.

## 5. Model Registry

Current integration candidate:

| Property | Value |
|---|---|
| Model | FinTech-Fraud-Xgboost-Candidate |
| Registry version | 1 |
| Model type | CalibratedClassifierCV |
| Input features | 29 |
| Calibrated members | 3 |
| Serialization | Skops |

Pinned model URI:

```text
models:/FinTech-Fraud-Xgboost-Candidate/1
```

Production and integration modes require an explicitly versioned MLflow URI.

Mutable model aliases are not accepted.

The current model is intended for integration and load testing. Independent final evaluation and business approval are required before real financial use.

The candidate is reported to have the model-version tag `approved_for_production=no`.
The service does not alter registry tags. `APP_ENV=production` reads the exact pinned
model version through MLflow and requires `approved_for_production=yes` before
loading its artifacts. Missing tags, `no`, other values, permission errors, and
metadata for a different model/version cannot authorize production startup.
Approval is checked at startup, not continuously; revocation of approval requires
stopping/redeploying the service. The registry approval check supplements, and does
not replace, independent model evaluation and deployment authorization.

Use `APP_ENV=integration` for the team's candidate integration/load tests. This
explicit mode permits the unapproved candidate but still requires a pinned registry
version, fingerprint verification, and all normal input/model validation. It must
not serve real financial decisions. Development with a registry URI also requires
fingerprint verification. Only local-file development may omit the reference file.

```powershell
$env:APP_ENV = "integration"
$env:MODEL_URI = "models:/FinTech-Fraud-Xgboost-Candidate/1"
$env:MODEL_VERSION = "1"
$env:FINGERPRINT_PAYLOAD_PATH = "/reference/transactions.jsonl"
# The deployment supplies connectivity; never put credentials in source control.
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## 6. Local Installation

Clone the repository and create a Python 3.12 virtual environment.

```powershell
git clone https://github.com/ml-fintech-lamport/fraud-ml-serving.git
cd fraud-ml-serving

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install --only-binary=:all: --require-hashes -r requirements-dev.lock
python -m pip check
```

## 7. Environment Variables

See `.env.example` for the configuration template.

| Variable | Default / Example |
|---|---|
| APP_ENV | development; integration for candidate tests; production requires approval |
| MODEL_URI | models:/FinTech-Fraud-Xgboost-Candidate/1 |
| MODEL_VERSION | 1 |
| MLFLOW_TRACKING_URI | Deployment-specific |
| MLFLOW_TRACKING_USERNAME | Deployment-specific |
| MLFLOW_TRACKING_PASSWORD | Injected secret |
| PREDICTION_THRESHOLD | 0.5 |
| INFERENCE_THREADS | 1 |
| MODEL_LOAD_RETRY_DELAY | 5 seconds |
| FINGERPRINT_PAYLOAD_PATH | Required reference JSONL path for registry models |
| FINGERPRINT_REFERENCE_ROOT | Approved absolute reference directory; Linux default /reference |

The verification CLI reads `FINGERPRINT_PAYLOAD_PATH` from the operator-controlled
environment and takes no path arguments. Older commands using `--payloads PATH`
must set `FINGERPRINT_PAYLOAD_PATH=PATH` in trusted deployment configuration and
run `python -m scripts.verify_model`. Wrappers must not populate either fingerprint
path variable from request or tenant input.

The `.env.example` file is a configuration template and is not automatically loaded by the application.

Credentials must be supplied through environment variables or deployment secrets.

The prediction threshold is provisional and must not be interpreted as an approved banking decision threshold.

## 8. Running Locally

For offline development, download the approved MLflow model artifacts into the local `models/` directory.

The reference transactions are provided by the ML Research repository.

```powershell
$env:APP_ENV = "development"
$env:MODEL_VERSION = "1"
$env:MODEL_URI = (Resolve-Path .\models).Path

$env:FINGERPRINT_PAYLOAD_PATH = (
    Resolve-Path ..\fraud-ml-research\examples\sample_transactions.jsonl
).Path
$env:FINGERPRINT_REFERENCE_ROOT = Split-Path $env:FINGERPRINT_PAYLOAD_PATH -Parent

python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Swagger documentation:

http://127.0.0.1:8000/docs

## 9. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Application liveness |
| GET | /ready | Model readiness and version |
| POST | /predict | Fraud prediction |
| GET | /metrics | Prometheus metrics |
| GET | /docs | Interactive API documentation |

### Prediction Request

The request contains:

- A transaction identifier.
- Exactly 29 numerical features: V1 through V28 and Amount.

The transaction identifier must contain no whitespace and must not exceed 100 characters.

Class labels and Time are not accepted as model inputs.

### Prediction Example

```powershell
$sample = Get-Content ..\fraud-ml-research\examples\sample_transactions.jsonl -TotalCount 1 | ConvertFrom-Json

$body = @{
    transaction_id = "test-001"
    features = $sample.features
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/predict `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

Example response observed during local Docker testing:

```json
{
  "transaction_id": "test-001",
  "prediction": 0,
  "probability": 0.0001977156152540727,
  "uncertainty": 0.00011284426961415608,
  "model_version": "1",
  "inference_ms": 37
}
```

Inference latency varies with hardware and workload.

### HTTP Status Codes

| Status | Meaning |
|---|---|
| 200 | Successful request |
| 422 | Invalid request or feature schema |
| 503 | Model unavailable or inference failure |

HTTP 422 responses use `{"detail": [{"loc": ["body", "features"],
"type": "value_error", "msg": "Invalid request value"}]}`. Each error contains
only `loc`, `type`, and the generic `msg`; submitted values, validator context,
and exception messages are excluded. Unknown submitted field names in `loc` are
redacted as `<field>` so that an unexpected key cannot echo a secret.

The service propagates valid X-Trace-Id headers and generates identifiers when necessary.

## 10. Uncertainty Quantification

The service preserves the uncertainty calculation provided by the ML Research team.

```text
uncertainty = clip(2 * std(member_probabilities), 0, 1)
```

The uncertainty score measures disagreement between the three calibrated model members.

It is not a direct probability that the prediction is incorrect.

Final APPROVE, BLOCK and REVIEW decisions belong to the risk-management service.

## 11. Model Fingerprint Verification

The model fingerprint is calculated using:

- 200 reference transactions.
- Calibrated fraud probabilities.
- Rounding to nine decimal places.
- SHA-256 hashing.

Expected fingerprint:

```text
193686abac12bcd915544cb8c538fbee8dbe08bf8ab036860768317a4e421e83
```

Manual verification:

```powershell
$reference = (Resolve-Path ..\fraud-ml-research\examples\sample_transactions.jsonl).Path
$env:FINGERPRINT_REFERENCE_ROOT = Split-Path $reference -Parent
$env:FINGERPRINT_PAYLOAD_PATH = $reference
python -m scripts.verify_model
```

Verification has succeeded in:

- Windows with Python 3.12.10.
- Linux Docker with Python 3.12.16.

Fingerprint verification is mandatory whenever a `models:/` registry URI is used,
including in development and integration. Local-file development can omit it;
when a reference path is supplied, verification is always enforced.

If verification fails, the service enters a latched fatal state: liveness,
readiness, and prediction endpoints return HTTP 503, and `ml_model_loaded` stays
zero. No partially verified predictor is published. The service does not retry
verification or restart itself. Correct the approved artifact/reference/configuration
and explicitly restart the process to recover; a health request cannot clear the latch.

The fingerprint validates reference prediction consistency, not overall model accuracy or production suitability.

## 12. Reliability and Fault Handling

The application implements:

- Asynchronous model initialization.
- Independent liveness and readiness endpoints.
- Retry on recognized temporary loading failures.
- Exponential retry delays.
- Fail-closed behavior when model verification fails.
- Sanitized error responses.
- Trace identifiers.
- Structured application logs.

Default retry policy:

| Attempt | Delay before next attempt |
|---|---|
| 1 | 5 seconds |
| 2 | 10 seconds |
| 3 | 20 seconds |
| 4 | 40 seconds |
| 5 and later | 60 seconds, repeated indefinitely |

Permanent configuration and fingerprint errors are not retried.

Temporary connectivity failures retry indefinitely, including temporary failures
reading production-approval metadata. HTTP 429/500/502/503/504 and recognized
MLflow temporary errors are retried; TLS, authentication/authorization, missing
model, invalid configuration, and verification failures are not. Shutdown cancels
the loading coroutine or its backoff sleep without publishing a predictor. A
blocking MLflow call already running in a worker thread cannot be forcibly stopped
by cancelling the coroutine; configure MLflow HTTP timeouts in the deployment to
bound shutdown time. `MODEL_LOAD_MAX_ATTEMPTS` is obsolete and ignored, including
in older deployment environments.

During temporary failures `/health` remains 200, `/ready` remains 503, and the
model-loaded gauge remains zero. Every terminal initialization failure, including
local-file loading and fingerprint failures, latches `/health` to 503. CI tests
temporary registry failure using an unreachable loopback URI and checks permanent
failure separately; a missing local model is not used as a temporary-failure proxy.

The fatal-error policy intentionally uses an unhealthy state with operator-controlled
recovery rather than a self-restart loop. Docker HEALTHCHECK marks the container
unhealthy; Docker does not automatically restart an unhealthy container. Alert on
this state and correct the cause before restarting. Any platform that restarts on
failed liveness probes must enforce backoff and a finite failure budget/circuit
breaker, then stop the rollout and require operator intervention. Do not use an
unbounded restart-on-health-failure policy for this deployment. These platform
controls must be supplied by the shared deployment repository; no deployment
manifests or external settings are changed here.

## 13. Monitoring

The service exposes the following Prometheus metrics:

| Metric | Type |
|---|---|
| ml_predictions_total | Counter |
| ml_inference_seconds | Histogram |
| ml_uncertainty | Histogram |
| ml_model_loaded | Gauge |

Prediction outcomes:

- success
- error
- unavailable
- invalid_features

The model-loaded gauge is set to 1 only after successful initialization.

These metrics are intended for integration with the shared Prometheus and Grafana platform.

## 14. Automated Tests

Run the test suite:

```powershell
Remove-Item Env:FINGERPRINT_PAYLOAD_PATH -ErrorAction SilentlyContinue

python -m pytest tests/ -q --cov --cov-report=term-missing --cov-report=xml
```

Coverage includes all Python modules in `app/` and `scripts/`, with relative
source paths. The generated `coverage.xml` is ignored by Git. SonarCloud also
analyzes the Dockerfile and GitHub Actions workflows.

GitHub Actions runs Python and Docker validation on pull requests to `main` and
pushes to `main` or `feature/ml-serving-setup`. SonarCloud scans pull requests
and pushes to `main` after the tests publish `coverage.xml`. The feature-branch
push run leaves analysis to its pull request run.

The scanner uses the existing `SONAR_TOKEN` secret and the
`SONAR_ORGANIZATION` and `SONAR_PROJECT_KEY` repository variables. If any of
these inputs is unavailable, the configuration job warns and the scan is skipped.
This also applies to fork pull requests without secrets. The scan job waits for
the SonarCloud Quality Gate and fails if the gate fails.

Latest recorded result:

```text
189 passed, 1 warning
```

Coverage areas:

- Environment configuration.
- Model loading.
- Prediction logic.
- Request validation.
- API endpoints.
- Trace identifiers.
- Prometheus metrics.
- Asynchronous initialization.
- Retry behavior.
- Fingerprint calculation and verification.
- Mandatory registry verification in development and integration.
- Production approval, terminal liveness failure, and cancellation safety.

The remaining warning originates from an OpenTelemetry dependency deprecation.

## 15. Docker

Build the image:

```powershell
docker build -t fraud-ml-serving:0.2.0 .
```

Prepare local artifact paths:

```powershell
$modelPath = (Resolve-Path .\models).Path

$payloadPath = (
    Resolve-Path ..\fraud-ml-research\examples\sample_transactions.jsonl
).Path
```

Run a secure local development container:

```powershell
docker run -d `
  --name fraud-ml-serving-test `
  --read-only `
  --tmpfs /tmp:rw,nosuid,nodev,mode=1777 `
  --cap-drop=ALL `
  --security-opt=no-new-privileges `
  -p 127.0.0.1:8000:8000 `
  --mount "type=bind,source=$modelPath,target=/models,readonly" `
  --mount "type=bind,source=$payloadPath,target=/reference.jsonl,readonly" `
  -e APP_ENV=development `
  -e MODEL_URI=/models `
  -e MODEL_VERSION=1 `
  -e FINGERPRINT_PAYLOAD_PATH=/reference.jsonl `
  fraud-ml-serving:0.2.0
```

Check the service:

```powershell
docker logs fraud-ml-serving-test

Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/ready

docker exec fraud-ml-serving-test id
```

Stop and remove the container:

```powershell
docker stop fraud-ml-serving-test
docker rm fraud-ml-serving-test
```

## 16. Container Security

The Docker image implements:

- Non-root execution with UID and GID 10001.
- Python 3.12 slim base image.
- No embedded MLflow credentials.
- No embedded model artifacts.
- No embedded reference transactions.
- HTTP liveness health check.
- Compatibility with a read-only root filesystem.

Deployment should additionally enforce:

- Read-only root filesystem.
- Writable temporary storage at /tmp.
- Dropped Linux capabilities.
- No privilege escalation.
- Read-only reference file mount.
- Kubernetes-managed secrets.

A container vulnerability scan remains pending.

## 17. Kubernetes Integration

Target service configuration:

| Property | Value |
|---|---|
| Service name | ml-service |
| Container port | 8000 |
| Liveness probe | /health |
| Readiness probe | /ready |
| Metrics endpoint | /metrics |
| Runtime UID | 10001 |

The deployment environment must provide:

- MLflow connectivity.
- Read-only MLflow credentials.
- Pinned model URI.
- Model version.
- Approved reference transactions.
- Writable temporary storage.

Kubernetes manifests, resource limits, autoscaling and CI/CD integration are coordinated with the shared DevOps platform.

## 18. Current Validation Status

| Component | Status |
|---|---|
| Local model loading | Validated |
| Windows fingerprint | Validated |
| Linux Docker fingerprint | Validated |
| FastAPI inference | Validated |
| Automated tests | 189 passed |
| Prometheus metrics endpoint | Validated locally |
| Non-root container | Validated |
| Read-only container execution | Validated locally |
| Remote MLflow startup in Docker | Pending |
| Spring Boot integration | Pending |
| Kubernetes deployment | Pending |
| CI/CD integration | Pending |
| Container security scan | Pending |
| Load and high-availability testing | Pending |
| Independent final model evaluation | Pending |

## 19. Known Limitations

- The model is an integration candidate, not an approved production fraud model.
- The fingerprint covers a fixed reference dataset.
- Model updates require a corresponding approved fingerprint.
- Remote MLflow availability is required for production-mode initialization.
- The production reference-file delivery mechanism must be agreed with the deployment team.
- Runtime and development lockfiles include transitive versions and hashes; OS packages and the base-image tag are not fully locked.
- Local inference measurements do not constitute a load benchmark.

## 20. Related Repositories

- fraud-ml-research: Model training and statistical validation.
- fraud-backend: Spring Boot microservices.
- fraud-mlops-platform: Shared deployment and observability platform.
- fraud-frontend: React application.

## 21. Project Context

Security controls, lock regeneration, and remaining advisory/deployment risks are
documented in [Security hardening](docs/security-hardening.md).

Academic FinTech MLOps engineering project focused on reproducibility, model serving, reliability, observability and high availability.

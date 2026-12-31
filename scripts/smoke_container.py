"""Offline Docker checks for temporary and terminal initialization failures."""

import argparse
import json
from pathlib import Path
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def probe(scenario: str) -> None:
    trace = f"ci-smoke-{scenario}"

    def request(path, payload=None):
        req = Request(
            f"http://127.0.0.1:8000{path}",
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={"X-Trace-Id": trace, "Content-Type": "application/json"},
        )
        try:
            response = urlopen(req, timeout=2)
        except HTTPError as error:
            response = error
        with response:
            assert response.headers.get("X-Trace-Id") == trace
            return response.code, json.load(response)

    expected_health = 503 if scenario == "fatal" else 200
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            status, body = request("/health")
            if status == expected_health:
                assert body == (
                    {"status": "UP"} if scenario != "fatal" else
                    {"detail": "Model initialization failed; operator intervention required"}
                )
                break
        except (URLError, TimeoutError):
            pass
        time.sleep(1)
    else:
        raise AssertionError(f"Health did not reach expected {expected_health} for {scenario}")

    readiness = request("/ready")
    prediction = request("/predict", {
        "transaction_id": "ci-smoke",
        "features": {**{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": 0.0},
    })
    if scenario == "verified":
        assert readiness == (200, {"status": "UP", "model_version": "1"})
        status, body = prediction
        assert status == 200
        assert body["transaction_id"] == "ci-smoke"
        assert body["model_version"] == "1"
        assert body["prediction"] in (0, 1)
        assert 0 <= body["probability"] <= 1
        assert 0 <= body["uncertainty"] <= 1
        assert body["inference_ms"] >= 0
    else:
        unavailable = (503, {"detail": "Model is not loaded"})
        assert readiness == unavailable
        assert prediction == unavailable
    print(f"PASS {scenario}: health={expected_health}, ready={readiness[0]}, predict={prediction[0]}; trace preserved")


def smoke(image: str) -> None:
    for scenario in ("temporary", "fatal"):
        name = f"fraud-ml-serving-ci-{scenario}"
        options = [
            "--env", "APP_ENV=integration" if scenario == "temporary" else "APP_ENV=production",
            "--env", "MLFLOW_TRACKING_URI=http://127.0.0.1:1",
            "--env", "MLFLOW_REGISTRY_URI=http://127.0.0.1:1",
            "--env", "MLFLOW_HTTP_REQUEST_TIMEOUT=1",
            "--env", "MLFLOW_HTTP_REQUEST_MAX_RETRIES=0",
            "--env", "MODEL_LOAD_RETRY_DELAY=1",
            "--env", "MLFLOW_DISABLE_TELEMETRY=true",
        ]
        if scenario == "temporary":
            # The URI is unreachable; the reference is never read or downloaded.
            options += ["--env", "FINGERPRINT_PAYLOAD_PATH=/reference/reference.jsonl"]
        started = False
        try:
            subprocess.run([
                "docker", "run", "--detach", "--name", name,
                "--network", "none", "--read-only",
                "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                *options, image,
            ], check=True, timeout=30)
            started = True
            identity = subprocess.check_output(["docker", "exec", name, "id", "-u"], text=True, timeout=10)
            assert identity.strip() == "10001"
            group = subprocess.check_output(["docker", "exec", name, "id", "-g"], text=True, timeout=10)
            assert group.strip() == "10001"
            subprocess.run(
                ["docker", "exec", "--interactive", name, "python", "-", "--probe", scenario],
                input=Path(__file__).read_text(encoding="utf-8"), text=True,
                check=True, timeout=90,
            )
        except Exception:
            if started:
                subprocess.run(["docker", "logs", name], timeout=10, check=False)
            raise
        finally:
            if started:
                subprocess.run(["docker", "rm", "--force", name], check=True, timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="fraud-ml-serving:ci")
    parser.add_argument("--probe", choices=("temporary", "fatal", "verified"))
    args = parser.parse_args()
    if args.probe:
        probe(args.probe)
    else:
        smoke(args.image)

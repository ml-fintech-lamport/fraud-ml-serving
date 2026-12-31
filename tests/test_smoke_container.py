from io import BytesIO
import json

import pytest

from scripts.smoke_container import probe


@pytest.mark.parametrize("scenario", ["temporary", "fatal", "verified"])
def test_smoke_asserts_each_startup_state(monkeypatch, scenario):
    def urlopen(request, timeout):
        route = request.full_url.rsplit("/", 1)[-1]
        code = 503
        body = {"detail": "Model is not loaded"}
        if route == "health":
            code = 503 if scenario == "fatal" else 200
            body = {"detail": "Model initialization failed; operator intervention required"} if scenario == "fatal" else {"status": "UP"}
        elif scenario == "verified":
            code = 200
            body = {"status": "UP", "model_version": "1"} if route == "ready" else {
                "transaction_id": "ci-smoke", "model_version": "1", "prediction": 0,
                "probability": 0.2, "uncertainty": 0.1, "inference_ms": 1,
            }
        response = BytesIO(json.dumps(body).encode())
        response.code = code
        response.headers = {"X-Trace-Id": f"ci-smoke-{scenario}"}
        return response

    monkeypatch.setattr("scripts.smoke_container.urlopen", urlopen)
    probe(scenario)


def test_temporary_smoke_rejects_unexpected_readiness(monkeypatch):
    def urlopen(request, timeout):
        response = BytesIO(b'{"status":"UP"}')
        response.code = 200
        response.headers = {"X-Trace-Id": "ci-smoke-temporary"}
        return response

    monkeypatch.setattr("scripts.smoke_container.urlopen", urlopen)
    with pytest.raises(AssertionError):
        probe("temporary")

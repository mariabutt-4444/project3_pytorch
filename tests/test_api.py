"""API validation, body size/header handling, and endpoint tests."""

import io
import json

from api.health import get_health
from api.metrics import get_metrics
from api.options import get_options
from api.predict import MAX_BODY_BYTES, predict_from_body, read_request_body

VALID_PAYLOAD = {
    "price": 9.99,
    "achievements": 20,
    "required_age": 0,
    "release_year": 2019,
    "release_month": 6,
    "genres": ["Indie", "Action"],
    "windows": True,
    "mac": False,
    "linux": False,
    "single_player": True,
    "multi_player": False,
}


def _post(payload):
    return predict_from_body(json.dumps(payload).encode("utf-8"))


def test_health_endpoint():
    code, data = get_health()
    assert code == 200
    assert data["status"] == "ok"
    assert data["features"] == 22
    assert data["classes"] == 3


def test_options_and_metrics_endpoints():
    code_opt, opts = get_options()
    assert code_opt == 200
    assert "Other" in opts["genres"]
    assert opts["year_min"] <= opts["year_max"]

    code_met, met = get_metrics()
    assert code_met == 200
    assert "pytorch_mlp" in met["models"]


def test_predict_valid_and_other_genre():
    code, data = _post(VALID_PAYLOAD)
    assert code == 200
    assert data["tier"] in ("Low", "Medium", "High")
    assert abs(sum(data["probabilities"].values()) - 1.0) < 1e-5

    code_other, data_other = _post({**VALID_PAYLOAD, "genres": ["Other"]})
    assert code_other == 200
    assert abs(sum(data_other["probabilities"].values()) - 1.0) < 1e-5


def test_predict_rejects_invalid_types_and_fields():
    # Float achievements must be rejected
    code, resp = _post({**VALID_PAYLOAD, "achievements": 12.5})
    assert code == 400
    assert "integer" in resp["error"].lower()

    # Boolean disguised as number must be rejected
    code, _ = _post({**VALID_PAYLOAD, "price": True})
    assert code == 400

    # Duplicate genres must be rejected
    code, resp = _post({**VALID_PAYLOAD, "genres": ["Indie", "Indie"]})
    assert code == 400
    assert "duplicate" in resp["error"].lower()

    # Unknown keys must be rejected
    code, resp = _post({**VALID_PAYLOAD, "extra_field": 123})
    assert code == 400
    assert "unknown" in resp["error"].lower()

    # Empty genres must be rejected
    code, _ = _post({**VALID_PAYLOAD, "genres": []})
    assert code == 400

    # No platform selected must be rejected
    code, _ = _post({**VALID_PAYLOAD, "windows": False})
    assert code == 400


def test_read_request_body_limits_and_headers():
    body, err = read_request_body({"Content-Length": "abc"}, io.BytesIO(b""))
    assert body is None and err[0] == 400

    body, err = read_request_body({"Content-Length": "-5"}, io.BytesIO(b""))
    assert body is None and err[0] == 400

    body, err = read_request_body({"Content-Length": str(MAX_BODY_BYTES + 1)}, io.BytesIO(b""))
    assert body is None and err[0] == 413

    payload = b'{"ok":true}'
    body, err = read_request_body({"Content-Length": str(len(payload))}, io.BytesIO(payload))
    assert err is None and body == payload

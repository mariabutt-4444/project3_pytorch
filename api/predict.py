"""Vercel serverless endpoint and plain logic for POST /api/predict (NumPy only)."""

import json
import math
import os
from http.server import BaseHTTPRequestHandler

import numpy as np

# Load preprocessing config and exported MLP weights once at module level.
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")

with open(os.path.join(ARTIFACTS_DIR, "preprocess.json"), "r", encoding="utf-8") as _f:
    PREPROCESS = json.load(_f)

_WEIGHTS_NPZ = np.load(os.path.join(ARTIFACTS_DIR, "model_weights.npz"))
WEIGHTS = {key: _WEIGHTS_NPZ[key] for key in _WEIGHTS_NPZ.files}

MAX_BODY_BYTES = 16 * 1024  # 16 KB cap to prevent oversized payloads

REQUIRED_FIELDS = [
    "price",
    "achievements",
    "required_age",
    "release_year",
    "release_month",
    "genres",
    "windows",
    "mac",
    "linux",
    "single_player",
    "multi_player",
]
ALLOWED_FIELDS = set(REQUIRED_FIELDS)


# Check whether a value is a real int/float (explicitly rejecting booleans and NaN/Inf).
def is_real_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


# Check whether a value is a real integer (explicitly rejecting booleans and floats).
def is_real_int(value):
    return not isinstance(value, bool) and isinstance(value, int)


# Validate the incoming JSON payload and return (cleaned_data, error_message).
def validate_payload(payload):
    if not isinstance(payload, dict):
        return None, "Request body must be a JSON object."

    unknown_fields = sorted(set(payload.keys()) - ALLOWED_FIELDS)
    if unknown_fields:
        return None, f"Unknown field(s): {', '.join(unknown_fields)}."

    for field in REQUIRED_FIELDS:
        if field not in payload:
            return None, f"Missing required field: '{field}'."

    price = payload["price"]
    if not is_real_number(price) or float(price) < 0 or float(price) > 500:
        return None, "'price' must be a number between 0 and 500."

    achievements = payload["achievements"]
    if not is_real_int(achievements) or achievements < 0 or achievements > 10000:
        return None, "'achievements' must be an integer between 0 and 10000."

    required_age = payload["required_age"]
    if not is_real_int(required_age) or required_age not in PREPROCESS["valid_ages"]:
        return None, f"'required_age' must be one of {PREPROCESS['valid_ages']}."

    year_min = PREPROCESS["year_min"]
    year_max = PREPROCESS["year_max"]
    release_year = payload["release_year"]
    if not is_real_int(release_year) or release_year < year_min or release_year > year_max:
        return None, f"'release_year' must be an integer between {year_min} and {year_max}."

    release_month = payload["release_month"]
    if not is_real_int(release_month) or release_month < 1 or release_month > 12:
        return None, "'release_month' must be an integer between 1 and 12."

    for flag_name in ["windows", "mac", "linux", "single_player", "multi_player"]:
        if not isinstance(payload[flag_name], bool):
            return None, f"'{flag_name}' must be a boolean (true or false)."

    if not (payload["windows"] or payload["mac"] or payload["linux"]):
        return None, "At least one platform (windows, mac, or linux) must be selected."

    genres = payload["genres"]
    if not isinstance(genres, list) or len(genres) == 0:
        return None, "'genres' must be a non-empty list of strings."

    known_genres = set(PREPROCESS["genres"]) | {"Other"}
    seen_genres = set()
    for g in genres:
        if not isinstance(g, str) or g not in known_genres:
            return None, f"Unknown genre: '{g}'."
        if g in seen_genres:
            return None, f"Duplicate genre: '{g}'."
        seen_genres.add(g)

    return payload, None


# Build the exact 22-element float32 feature vector matching PREPROCESS['feature_order'].
def build_features(data):
    mean = np.array(PREPROCESS["mean"], dtype=np.float64)
    std = np.array(PREPROCESS["std"], dtype=np.float64)

    numeric = np.array(
        [
            math.log1p(float(data["price"])),
            math.log1p(float(data["achievements"])),
            float(data["required_age"]),
            float(data["release_year"]),
            float(data["release_month"]),
        ],
        dtype=np.float64,
    )
    numeric = (numeric - mean) / std

    selected_genres = set(data["genres"])
    flags = [
        1.0 if data["windows"] else 0.0,
        1.0 if data["mac"] else 0.0,
        1.0 if data["linux"] else 0.0,
        1.0 if data["single_player"] else 0.0,
        1.0 if data["multi_player"] else 0.0,
    ]
    genre_flags = [1.0 if g in selected_genres else 0.0 for g in PREPROCESS["genres"]]

    features = np.array(list(numeric) + flags + genre_flags, dtype=np.float32)
    return features.reshape(1, -1)


# Run the NumPy MLP forward pass (Linear -> ReLU on hidden layers, then softmax).
def forward_pass(x):
    n_layers = int(WEIGHTS["n_layers"])
    out = x
    for idx in range(n_layers):
        out = out @ WEIGHTS[f"W{idx}"] + WEIGHTS[f"b{idx}"]
        if idx < n_layers - 1:
            out = np.maximum(0.0, out)

    # Subtract row maximum before exp to keep softmax numerically stable.
    logits = out[0]
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


# Parse raw request body bytes, validate, predict, and return (status_code, response_dict).
def predict_from_body(raw_body):
    if not raw_body or not raw_body.strip():
        return 400, {"error": "Request body is empty."}

    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return 400, {"error": "Malformed JSON in request body."}

    data, error_msg = validate_payload(payload)
    if error_msg is not None:
        return 400, {"error": error_msg}

    features = build_features(data)
    probs = forward_pass(features)

    classes = PREPROCESS["classes"]
    tier_index = int(np.argmax(probs))
    tier_name = classes[tier_index]
    confidence = float(probs[tier_index])

    probabilities = {name: float(probs[i]) for i, name in enumerate(classes)}
    return 200, {
        "tier": tier_name,
        "tier_index": tier_index,
        "confidence": confidence,
        "probabilities": probabilities,
    }


# Safely parse Content-Length and enforce MAX_BODY_BYTES before reading from the socket.
def read_request_body(headers, rfile, max_bytes=MAX_BODY_BYTES):
    raw_len = headers.get("Content-Length")
    if raw_len is None or str(raw_len).strip() == "":
        return b"", None
    try:
        content_length = int(str(raw_len).strip())
    except ValueError:
        return None, (400, {"error": "Invalid Content-Length header."})
    if content_length < 0:
        return None, (400, {"error": "Invalid Content-Length header."})
    if content_length > max_bytes:
        return None, (413, {"error": f"Request body too large (max {max_bytes} bytes)."})
    if content_length == 0:
        return b"", None
    return rfile.read(content_length), None


# Vercel HTTP handler class for /api/predict.
class handler(BaseHTTPRequestHandler):
    # Send a JSON HTTP response with the given status code.
    def _send_json(self, status_code, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # Reject GET requests with 405 Method Not Allowed.
    def do_GET(self):
        self._send_json(405, {"error": "Method not allowed. Use POST."})

    # Read JSON body and return prediction or validation error.
    def do_POST(self):
        raw_body, err_resp = read_request_body(self.headers, self.rfile)
        if err_resp is not None:
            status_code, response = err_resp
            self._send_json(status_code, response)
            return
        status_code, response = predict_from_body(raw_body)
        self._send_json(status_code, response)

"""Vercel serverless endpoint and plain logic for GET /api/health."""

import json
import os
from http.server import BaseHTTPRequestHandler

from api.predict import PREPROCESS, WEIGHTS


# Verify loaded artifacts and weight dimensions, returning (status_code, health_dict).
def get_health():
    try:
        n_layers = int(WEIGHTS["n_layers"])
        expected_in = len(PREPROCESS["feature_order"])
        expected_out = len(PREPROCESS["classes"])
        actual_in = int(WEIGHTS["W0"].shape[0])
        actual_out = int(WEIGHTS[f"W{n_layers - 1}"].shape[1])
        if n_layers < 1 or actual_in != expected_in or actual_out != expected_out:
            return 503, {"status": "error", "detail": "Model artifact shape mismatch."}
        return 200, {
            "status": "ok",
            "model": "steam-popularity-mlp",
            "features": expected_in,
            "classes": expected_out,
            "n_layers": n_layers,
        }
    except Exception as exc:
        return 503, {"status": "error", "detail": str(exc)}


# Vercel HTTP handler class for /api/health.
class handler(BaseHTTPRequestHandler):
    # Send a JSON HTTP response with the given status code.
    def _send_json(self, status_code, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # Return service health and artifact readiness.
    def do_GET(self):
        status_code, response = get_health()
        self._send_json(status_code, response)

    # Reject POST requests with 405 Method Not Allowed.
    def do_POST(self):
        self._send_json(405, {"error": "Method not allowed. Use GET."})

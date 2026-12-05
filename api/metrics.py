"""Vercel serverless endpoint and plain logic for GET /api/metrics."""

import json
import os
from http.server import BaseHTTPRequestHandler

# Load saved evaluation metrics once at module level.
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")

with open(os.path.join(ARTIFACTS_DIR, "metrics.json"), "r", encoding="utf-8") as _f:
    METRICS = json.load(_f)


# Return (status_code, metrics_dict) for GET /api/metrics.
def get_metrics():
    return 200, METRICS


# Vercel HTTP handler class for /api/metrics.
class handler(BaseHTTPRequestHandler):
    # Send a JSON HTTP response with the given status code.
    def _send_json(self, status_code, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # Return stored evaluation metrics JSON.
    def do_GET(self):
        status_code, response = get_metrics()
        self._send_json(status_code, response)

    # Reject POST requests with 405 Method Not Allowed.
    def do_POST(self):
        self._send_json(405, {"error": "Method not allowed. Use GET."})

"""Vercel serverless endpoint and plain logic for GET /api/options."""

import json
import os
from http.server import BaseHTTPRequestHandler

# Load preprocessing metadata once at module level.
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")

with open(os.path.join(ARTIFACTS_DIR, "preprocess.json"), "r", encoding="utf-8") as _f:
    _PREPROCESS = json.load(_f)

OPTIONS = {
    "genres": list(_PREPROCESS["genres"]) + ["Other"],
    "year_min": _PREPROCESS["year_min"],
    "year_max": _PREPROCESS["year_max"],
    "valid_ages": _PREPROCESS["valid_ages"],
}


# Return (status_code, options_dict) for GET /api/options.
def get_options():
    return 200, OPTIONS


# Vercel HTTP handler class for /api/options.
class handler(BaseHTTPRequestHandler):
    # Send a JSON HTTP response with the given status code.
    def _send_json(self, status_code, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # Return allowed genres, release year bounds, and valid age ratings.
    def do_GET(self):
        status_code, response = get_options()
        self._send_json(status_code, response)

    # Reject POST requests with 405 Method Not Allowed.
    def do_POST(self):
        self._send_json(405, {"error": "Method not allowed. Use GET."})

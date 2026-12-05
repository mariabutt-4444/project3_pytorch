"""Local development server using Python's standard library http.server."""

import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from api.metrics import get_metrics
from api.options import get_options
from api.predict import predict_from_body

HOST = "127.0.0.1"
PORT = 8000
PUBLIC_DIR = Path("public")


# Serve static files from public/ and dispatch /api/* routes to api/ functions.
class LocalAppHandler(SimpleHTTPRequestHandler):
    # Serve static files relative to the public/ folder.
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(PUBLIC_DIR), **kwargs)

    # Send a JSON response with status code and UTF-8 body.
    def _send_json(self, status_code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # Handle GET requests for /api/metrics, /api/options, or static assets.
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/metrics":
            status_code, data = get_metrics()
            self._send_json(status_code, data)
            return
        if path == "/api/options":
            status_code, data = get_options()
            self._send_json(status_code, data)
            return
        if path == "/api/predict":
            self._send_json(405, {"error": "Method not allowed. Use POST."})
            return
        super().do_GET()

    # Handle POST requests for /api/predict.
    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/predict":
            content_length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(content_length) if content_length > 0 else b""
            status_code, data = predict_from_body(raw_body)
            self._send_json(status_code, data)
            return
        self._send_json(404, {"error": "Not found."})


# Start the local HTTP server on http://localhost:8000.
def main():
    server = ThreadingHTTPServer((HOST, PORT), LocalAppHandler)
    print(f"Serving Steam Game Popularity Predictor at http://localhost:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        server.server_close()


if __name__ == "__main__":
    main()

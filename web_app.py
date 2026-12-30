"""Serve a local browser UI for the job-hunting agent."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import requests
from openai import OpenAIError

from agent import run_agent

HOST = "127.0.0.1"
PORT = 8765
MAX_REQUEST_BYTES = 8_192
INDEX = Path(__file__).with_name("index.html")
RUN_LOCK = Lock()


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, str]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, "application/json; charset=utf-8", body)

    def do_GET(self) -> None:
        if self.path != "/":
            self.send_error(404)
            return
        self._send(200, "text/html; charset=utf-8", INDEX.read_bytes())

    def do_POST(self) -> None:
        if self.path != "/api/run":
            self.send_error(404)
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header."})
            return

        if content_length <= 0 or content_length > MAX_REQUEST_BYTES:
            self._send_json(400, {"error": "Request body is missing or too large."})
            return

        try:
            payload = json.loads(self.rfile.read(content_length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(400, {"error": "Request body must be valid JSON."})
            return

        question = payload.get("question") if isinstance(payload, dict) else None
        if not isinstance(question, str) or not question.strip() or len(question) > 1_000:
            self._send_json(400, {"error": "Enter a question of 1,000 characters or fewer."})
            return

        if not RUN_LOCK.acquire(blocking=False):
            self._send_json(409, {"error": "The agent is already running. Please wait for it to finish."})
            return

        try:
            response = run_agent(question.strip())
        except (OpenAIError, requests.RequestException, OSError, KeyError) as error:
            self._send_json(502, {"error": str(error)})
            return
        finally:
            RUN_LOCK.release()

        self._send_json(200, {"response": response or "The agent returned an empty response."})

    def log_message(self, format: str, *args: object) -> None:
        print("%s - %s" % (self.address_string(), format % args))


if __name__ == "__main__":
    print("Job agent page: http://127.0.0.1:8765")
    print("Listening on this computer only. Press Ctrl+C to stop.")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()

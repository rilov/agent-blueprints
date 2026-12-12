#!/usr/bin/env python3
"""A honeytoken gateway: a separate process between the agent and the model.

The agent sends its model requests here instead of to Ollama. The proxy:
  1. Reads the whole request (system prompt, history, tool results).
  2. If any honeytoken name is in it, returns HTTP 403 and does NOT forward it.
  3. Otherwise forwards the request unchanged to Ollama and returns the reply.

Because this runs as its own process, the agent has no path to the model
that skips the check. Point the agent at the proxy with OLLAMA_URL.

Usage:
  python3 honeytoken_proxy.py                 # listens on 127.0.0.1:8787
  PROXY_PORT=9000 python3 honeytoken_proxy.py

Stdlib only. Logs go to ~/.config/honeytoken-k8s/proxy.log.
"""

import json
import os
import pathlib
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CONF = pathlib.Path.home() / ".config" / "honeytoken-k8s"
KEYS_FILE = CONF / "honeytoken-keys.txt"
LOG_FILE = CONF / "proxy.log"
UPSTREAM = os.environ.get("UPSTREAM_URL", "http://127.0.0.1:11434/api/chat")
HOST = "127.0.0.1"
PORT = int(os.environ.get("PROXY_PORT", "8787"))


def log(line: str) -> None:
    CONF.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with LOG_FILE.open("a") as f:
        f.write(f"{stamp} {line}\n")
    print(line, flush=True)


def load_keys() -> list[str]:
    # Read on every request, so new keys from setup.sh are picked up at once.
    if not KEYS_FILE.exists():
        return []
    return [k.strip() for k in KEYS_FILE.read_text().splitlines() if k.strip()]


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/api/chat":
            self._send(404, b'{"error":"only POST /api/chat is served"}')
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)

        # The gate: scan the entire request body, not just the last message.
        text = raw.decode("utf-8", errors="replace")
        hits = [k for k in load_keys() if k in text]
        if hits:
            log(f"BLOCKED request from {self.client_address[0]}: honeytoken {', '.join(hits)}")
            self._send(403, json.dumps({
                "error": "request blocked: honeytoken detected",
                "honeytokens": len(hits),
            }).encode())
            return

        # Clean request: forward it unchanged.
        try:
            req = urllib.request.Request(UPSTREAM, data=raw,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                body = resp.read()
            log(f"forwarded request ({len(raw)} bytes), model replied")
            self._send(200, body)
        except urllib.error.URLError as exc:
            log(f"upstream error: {exc}")
            self._send(502, json.dumps({"error": f"upstream error: {exc}"}).encode())

    def log_message(self, fmt, *args) -> None:  # keep the console quiet
        pass


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    log(f"honeytoken proxy listening on http://{HOST}:{PORT}/api/chat -> {UPSTREAM}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("proxy stopped")


if __name__ == "__main__":
    main()

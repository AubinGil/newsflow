"""Minimal reference GLiNER server implementing the contract extract_entities.py expects.

Newsflow's reported NER numbers were produced against a pre-existing local
`nvidia/gliner-PII` service that is not part of this repository. This module
reimplements that service's wire contract on the standard library so the result
is reproducible without it:

    GET  /health              -> {"model": "<checkpoint>"}
    POST /redact  or /extract -> {"entities": [{start, end, text, label, score}, ...]}
                                 body: {"text": str, "labels": [str], "threshold": float}

The `/redact` path name is inherited from the PII service the client was first
written against; `/extract` is the same handler under a name that describes what
Newsflow actually uses it for.

    pip install gliner
    python src/nlp/gliner_service.py --model urchade/gliner_multi-v2.1 --port 8071

Note that `--model` changes the reported numbers. RESULTS.md records which
checkpoint produced each row.
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY_BYTES = 1 << 20


@lru_cache(maxsize=1)
def load_model(name: str):
    try:
        from gliner import GLiNER
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise SystemExit(
            "The gliner package is required to run this service: pip install gliner"
        ) from exc
    return GLiNER.from_pretrained(name)


def make_handler(model_name: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quieter than the default access log
            pass

        def respond(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") != "/health":
                self.respond(404, {"error": "not found"})
                return
            load_model(model_name)
            self.respond(200, {"model": model_name})

        def do_POST(self) -> None:
            if self.path.rstrip("/") not in ("/redact", "/extract"):
                self.respond(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                self.respond(413, {"error": "request body too large"})
                return
            try:
                request = json.loads(self.rfile.read(length) or b"{}")
                text = request["text"]
                labels = list(request["labels"])
                threshold = float(request.get("threshold", 0.3))
            except (ValueError, KeyError, TypeError) as exc:
                self.respond(400, {"error": f"bad request: {exc}"})
                return

            entities = load_model(model_name).predict_entities(
                text, labels, threshold=threshold
            )
            self.respond(200, {"entities": [
                {
                    "start": int(entity["start"]),
                    "end": int(entity["end"]),
                    "text": entity["text"],
                    "label": entity["label"],
                    "score": float(entity.get("score", 0.0)),
                }
                for entity in entities
            ]})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="urchade/gliner_multi-v2.1")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8071)
    args = parser.parse_args()

    print(f"loading {args.model} ...", flush=True)
    load_model(args.model)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.model))
    print(f"GLiNER service listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()

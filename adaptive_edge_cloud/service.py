"""HTTP inference service. Bind to loopback for the local experiment."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from inference import predict, train

CENTERS = train()


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1000000:
                raise ValueError("invalid body size")
            body = json.loads(self.rfile.read(size))
            if self.path == "/probe":
                result = {"bytes": size}
            elif self.path == "/infer":
                result = {"prediction": predict(body["features"], CENTERS)}
            else:
                self.send_error(404)
                return
            data = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (ValueError, KeyError, TypeError):
            self.send_error(400)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()

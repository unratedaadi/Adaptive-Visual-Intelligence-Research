"""Measure HTTP routing through a controlled network proxy."""
import json
import os
import random
import resource
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from scheduler import Scheduler
from inference import sample

PHASES = [("fast", 0.001, 20_000_000), ("slow", 0.04, 50_000),
          ("offline", 0, 0), ("recovered", 0.001, 20_000_000)]
STATE = [PHASES[0]]


class Proxy(BaseHTTPRequestHandler):
    def do_POST(self):
        _, delay, bandwidth = STATE[0]
        if not bandwidth:
            self.send_error(503)
            return
        body = self.rfile.read(int(self.headers["Content-Length"]))
        time.sleep(delay + len(body) / bandwidth)
        request = urllib.request.Request("http://127.0.0.1:18765" + self.path,
                                         data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=2) as response:
                result = response.read()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(result)
        except OSError:
            self.send_error(502)

    def log_message(self, *args):
        pass


def main():
    service = subprocess.Popen([sys.executable, str(Path(__file__).with_name("service.py")),
                                "--port", "18765"])
    proxy = ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    thread.start()
    results = []
    try:
        for _ in range(100):
            try:
                import socket
                with socket.create_connection(("127.0.0.1", 18765), timeout=0.1):
                    break
            except OSError:
                if service.poll() is not None:
                    raise RuntimeError("cloud service failed to start")
                time.sleep(0.05)
        rng = random.Random(42)
        rows = [sample(rng) for _ in range(20)]
        for policy in ("edge", "cloud", "static", "adaptive"):
            scheduler = Scheduler(f"http://127.0.0.1:{proxy.server_port}", deadline_ms=50)
            for phase in PHASES:
                STATE[0] = phase
                before_sent, before_recv = scheduler.sent_bytes, scheduler.received_bytes
                start_cpu = time.process_time()
                start = time.perf_counter()
                scheduler.probe()
                latencies, routes, correct = [], [], 0
                for index, (features, label) in enumerate(rows):
                    preference = index % 2 == 0 if policy == "static" else True
                    prediction, route, latency = scheduler.infer(features, policy, prefer_cloud=preference)
                    latencies.append(latency)
                    routes.append(route)
                    correct += prediction == label
                elapsed = time.perf_counter() - start
                ordered = sorted(latencies)
                results.append(dict(policy=policy, phase=phase[0], samples=len(rows),
                    median_ms=statistics.median(latencies), p95_ms=ordered[int(0.95 * (len(rows)-1))],
                    throughput_per_second=len(rows)/elapsed, accuracy=correct/len(rows),
                    routes={r: routes.count(r) for r in set(routes)},
                    probe_rtt_ms=scheduler.rtt_ms if scheduler.online else None,
                    probe_bytes_per_second=scheduler.bytes_per_second,
                    client_cpu_seconds=time.process_time()-start_cpu,
                    client_peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    sent_payload_bytes=scheduler.sent_bytes-before_sent,
                    received_payload_bytes=scheduler.received_bytes-before_recv))
    finally:
        proxy.shutdown()
        proxy.server_close()
        service.terminate()
        service.wait(timeout=5)
    print(json.dumps({"seed": 42, "platform": sys.platform, "results": results}, indent=2))


if __name__ == "__main__":
    main()

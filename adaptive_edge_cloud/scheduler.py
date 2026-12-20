"""Deadline-aware routing with measured HTTP probes and local fallback."""
import json
import time
import urllib.request
from inference import predict, train


class Scheduler:
    def __init__(self, url, deadline_ms=50):
        self.url = url.rstrip("/")
        self.deadline_ms = deadline_ms
        self.centers = train()
        self.rtt_ms = float("inf")
        self.bytes_per_second = 0.0
        self.online = False
        self.sent_bytes = 0
        self.received_bytes = 0

    def request(self, path, payload):
        data = json.dumps(payload).encode()
        self.sent_bytes += len(data)
        req = urllib.request.Request(self.url + path, data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.deadline_ms / 1000) as response:
            body = response.read()
            self.received_bytes += len(body)
            return json.loads(body)

    def probe(self):
        start = time.perf_counter()
        try:
            self.request("/probe", {"padding": "x" * 16384})
            elapsed = max(time.perf_counter() - start, 1e-9)
            self.rtt_ms = elapsed * 1000
            self.bytes_per_second = 16384 / elapsed
            self.online = True
        except (OSError, ValueError):
            self.online = False
            self.rtt_ms = float("inf")
            self.bytes_per_second = 0.0

    def infer(self, features, policy="adaptive", prefer_cloud=False):
        start = time.perf_counter()
        use_cloud = policy == "cloud" or (policy == "static" and prefer_cloud)
        if policy == "adaptive":
            use_cloud = (prefer_cloud and self.online and
                         self.rtt_ms + 128 / self.bytes_per_second * 1000 < self.deadline_ms * 0.7)
        route = "edge"
        if use_cloud:
            try:
                prediction = self.request("/infer", {"features": features})["prediction"]
                route = "cloud"
            except (OSError, ValueError, KeyError):
                self.online = False
                prediction = predict(features, self.centers)
                route = "edge-fallback"
        else:
            prediction = predict(features, self.centers)
        return prediction, route, (time.perf_counter() - start) * 1000

# Adaptive Edge-Cloud AI Inference

This research prototype routes a trained nearest-centroid classifier between a local process and an HTTP inference service. The classifier uses synthetic two-feature inspection samples. Both routes use identical trained centers.

Run with Python 3.9 or later on macOS or Linux.

    python3 service.py --port 8765

For the controlled experiment, stop the standalone service and run

    python3 benchmark.py

The benchmark starts a loopback cloud service and a proxy with fast, slow, disconnected and recovered phases. It compares always-edge, always-cloud with fallback, static alternating placement and adaptive placement.

The scheduler probes HTTP with a 16 KiB payload, measures elapsed time and effective transfer rate, then estimates whether a small cloud request fits the deadline. Cloud errors fall back to local prediction. A new probe at each phase permits recovery.

This is a soft-deadline simulation. The proxy runs on the same host and does not establish physical edge or cloud performance. The classifier is a lightweight demonstration and has no measured automotive accuracy. Production control decisions must remain local and cloud independent. Network counters measure JSON payloads and exclude protocol headers. CPU and peak RSS cover the benchmark client and in-process proxy, not the service. Peak RSS units follow the host operating system.

The design was informed by MeritData Tech, “Hard Real-Time Edge AI for Automotive Inspection” (Part 5), https://www.meritdata-tech.com/resources-post/part-5-hard-real-time-edge-ai-for-automotive-inspection-designing-the-inference .

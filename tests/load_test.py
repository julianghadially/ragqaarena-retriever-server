"""Load test for the dense retriever server.

Fires tech-domain queries across 16 threads (matching the eval thread count) for a
fixed duration, printing live stats and a final summary. Validates that the local
server comfortably handles concurrent retrieval.

Usage:
    python tests/load_test.py                       # default: http://localhost:8894
    python tests/load_test.py http://localhost:8894 # custom URL
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Barrier, Lock
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

QUERIES = [
    "how do I install docker on ubuntu",
    "fix git merge conflict in a rebase",
    "what does a 502 bad gateway error mean",
    "increase the heap size for a java application",
    "difference between tcp and udp",
    "configure nginx as a reverse proxy",
    "python virtualenv vs conda environment",
    "kubernetes pod stuck in pending state",
    "ssh permission denied publickey",
    "how to undo the last git commit",
    "postgres connection pool exhausted",
    "set an environment variable in bash permanently",
    "what is a memory leak in c++",
    "resize an ext4 filesystem without losing data",
    "curl ignore ssl certificate verification",
    "regex to match an email address",
]

K = 5
THREADS = 16
DURATION_SECONDS = 60


def send_query(base_url: str, query: str) -> tuple[int, float]:
    params = urlencode({"query": query, "k": K})
    url = f"{base_url}/api/search?{params}"
    start = time.perf_counter()
    try:
        with urlopen(Request(url), timeout=120) as resp:
            resp.read()
            return resp.status, time.perf_counter() - start
    except HTTPError as e:
        return e.code, time.perf_counter() - start
    except (URLError, TimeoutError):
        return 0, time.perf_counter() - start


def worker(base_url, stats, lock, barrier, deadline):
    barrier.wait()
    while time.monotonic() < deadline:
        status, latency = send_query(base_url, random.choice(QUERIES))
        with lock:
            stats["total"] += 1
            stats["latencies"].append(latency)
            if 200 <= status < 300:
                stats["success"] += 1
            elif status == 0:
                stats["timeouts"] += 1
            else:
                stats["errors"] += 1


def print_stats(stats, lock, elapsed):
    with lock:
        total, success, errors, timeouts = (
            stats["total"], stats["success"], stats["errors"], stats["timeouts"],
        )
        latencies = list(stats["latencies"])
    if not latencies:
        print(f"  {elapsed:6.0f}s | no requests completed yet")
        return
    p50 = statistics.median(latencies)
    p95 = sorted(latencies)[int(len(latencies) * 0.95)] if len(latencies) >= 2 else p50
    rps = total / elapsed if elapsed > 0 else 0
    print(
        f"  {elapsed:6.0f}s | reqs: {total:>6}  ok: {success:>6}  err: {errors:>3}  "
        f"timeout: {timeouts:>3} | rps: {rps:6.1f} | p50: {p50:.3f}s  p95: {p95:.3f}s"
    )


def main():
    parser = argparse.ArgumentParser(description="Dense retriever server load test")
    parser.add_argument("url", nargs="?", default="http://localhost:8894")
    args = parser.parse_args()
    base_url = args.url.rstrip("/")

    print(f"Load test: {len(QUERIES)} queries, {THREADS} threads, {DURATION_SECONDS}s, k={K}")
    print(f"Target: {base_url}")
    print("-" * 90)

    stats = {"total": 0, "success": 0, "errors": 0, "timeouts": 0, "latencies": []}
    lock = Lock()
    barrier = Barrier(THREADS)
    deadline = time.monotonic() + DURATION_SECONDS
    start = time.monotonic()

    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        futures = [pool.submit(worker, base_url, stats, lock, barrier, deadline) for _ in range(THREADS)]
        while time.monotonic() < deadline:
            time.sleep(10)
            print_stats(stats, lock, time.monotonic() - start)
        for f in as_completed(futures):
            f.result()

    print("-" * 90)
    print("FINAL RESULTS")
    print_stats(stats, lock, time.monotonic() - start)
    error_rate = (stats["errors"] + stats["timeouts"]) / max(stats["total"], 1) * 100
    print(f"  error rate: {error_rate:.1f}%")
    sys.exit(0 if error_rate < 5 else 1)


if __name__ == "__main__":
    main()

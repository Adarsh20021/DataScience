"""
Part B – Section 2 (8 Marks)
GIL, Concurrency & Parallelism in Python
─────────────────────────────────────────
Demonstrates:
  - Conceptual analysis: GIL, threading vs multiprocessing
  - Threading code  (I/O-bound: simulated HTTP scraping)
  - Multiprocessing (CPU-bound: chunk aggregation of IPL data)
  - Benchmarking results with speedup calculation
"""

import time
import random
import threading
import multiprocessing
import urllib.request
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import pandas as pd
import numpy as np


# ─────────────────────────────────────────────────────────────
# SECTION 2A — GIL THEORY (printed summary)
# ─────────────────────────────────────────────────────────────

def print_gil_analysis():
    """
    Prints a conceptual comparison table: threading vs multiprocessing.
    In Python, the GIL (Global Interpreter Lock) allows only one thread
    to execute Python bytecode at a time, limiting CPU parallelism via threads.
    """
    print("=" * 70)
    print("  GIL, Threading vs Multiprocessing — Conceptual Analysis")
    print("=" * 70)
    table = [
        ("Feature",             "threading",                    "multiprocessing"),
        ("GIL impact",          "Bound by GIL (1 core used)",   "Bypasses GIL (N cores)"),
        ("Best for",            "I/O-bound tasks",              "CPU-bound tasks"),
        ("Memory model",        "Shared memory",                "Separate memory spaces"),
        ("Startup overhead",    "Low",                          "High (process fork/spawn)"),
        ("Communication",       "Shared objects / locks",       "Queues / Pipes / Manager"),
        ("Crash isolation",     "Thread crash → whole process", "Process crash isolated"),
        ("Typical speedup",     "~1x for CPU tasks",            "~Nx for N cores"),
    ]
    col_w = [28, 30, 30]
    separator = "+" + "+".join("-" * (w + 2) for w in col_w) + "+"
    print(separator)
    for i, row in enumerate(table):
        line = "|" + "|".join(f" {str(v):<{col_w[j]}} " for j, v in enumerate(row)) + "|"
        print(line)
        if i == 0:
            print(separator)
    print(separator)
    print()


# ─────────────────────────────────────────────────────────────
# SECTION 2B — THREADING (I/O-BOUND: HTTP Scraping Simulation)
# ─────────────────────────────────────────────────────────────

SCRAPE_URLS = [
    "https://httpbin.org/delay/1",
    "https://httpbin.org/delay/1",
    "https://httpbin.org/delay/1",
    "https://httpbin.org/delay/1",
    "https://httpbin.org/delay/1",
    "https://httpbin.org/delay/1",
]

results_lock = threading.Lock()
scraped_results = []


def simulate_http_request(url: str, idx: int) -> dict:
    """
    Simulates an I/O-bound HTTP GET request with a random sleep
    (used when network is unavailable).
    """
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "IPL-Scraper/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            status = resp.status
    except Exception:
        # Fallback: simulate latency without network
        latency = random.uniform(0.5, 1.5)
        time.sleep(latency)
        status = 200  # simulated

    result = {"url": url, "idx": idx, "status": status, "thread": threading.current_thread().name}
    with results_lock:
        scraped_results.append(result)
    return result


def threading_scraper_sequential(urls: list[str]) -> float:
    """Sequential baseline: fetch all URLs one by one."""
    start = time.perf_counter()
    for i, url in enumerate(urls):
        simulate_http_request(url, i)
    return time.perf_counter() - start


def threading_scraper_concurrent(urls: list[str], max_workers: int = 6) -> float:
    """
    Threaded scraper using ThreadPoolExecutor.
    I/O-bound tasks: threads release the GIL during blocking calls,
    so real concurrency is achieved.
    """
    global scraped_results
    scraped_results = []
    start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(simulate_http_request, url, i): url
                   for i, url in enumerate(urls)}
        for future in futures:
            future.result()  # collect / re-raise exceptions

    return time.perf_counter() - start


def benchmark_threading():
    print("─" * 60)
    print("  THREADING BENCHMARK (I/O-bound scraping simulation)")
    print("─" * 60)

    t_seq = threading_scraper_sequential(SCRAPE_URLS)
    print(f"  Sequential ({len(SCRAPE_URLS)} URLs) : {t_seq:.3f}s")

    t_thr = threading_scraper_concurrent(SCRAPE_URLS, max_workers=6)
    print(f"  Threaded   (6 workers)    : {t_thr:.3f}s")
    print(f"  Speedup                   : {t_seq / t_thr:.2f}x")
    print()
    return t_seq, t_thr


# ─────────────────────────────────────────────────────────────
# SECTION 2C — MULTIPROCESSING (CPU-BOUND: Chunk Aggregation)
# ─────────────────────────────────────────────────────────────

def generate_large_delivery_array(n: int = 500_000) -> np.ndarray:
    """Generate a synthetic delivery array: columns = [match_id, inning, batsman_runs, total_runs]."""
    np.random.seed(42)
    return np.column_stack([
        np.random.randint(1, 817, n),           # match_id
        np.random.randint(1, 3, n),             # inning
        np.random.choice([0, 1, 2, 4, 6], n),  # batsman_runs
        np.random.choice([0, 1, 2, 4, 6], n),  # total_runs
    ])


def cpu_chunk_aggregation(chunk: np.ndarray) -> dict:
    """
    CPU-bound task: compute aggregate stats on a numpy chunk.
    Runs inside a separate process — bypasses the GIL.
    """
    return {
        "total_runs": int(chunk[:, 3].sum()),
        "sixes":      int((chunk[:, 2] == 6).sum()),
        "fours":      int((chunk[:, 2] == 4).sum()),
        "dot_balls":  int((chunk[:, 2] == 0).sum()),
    }


def sequential_aggregation(data: np.ndarray, n_chunks: int = 4) -> tuple[dict, float]:
    """Sequential baseline: process chunks one by one."""
    chunks = np.array_split(data, n_chunks)
    start  = time.perf_counter()
    results = [cpu_chunk_aggregation(c) for c in chunks]
    elapsed = time.perf_counter() - start

    merged = {k: sum(r[k] for r in results) for k in results[0]}
    return merged, elapsed


def parallel_aggregation(data: np.ndarray, n_processes: int = 4) -> tuple[dict, float]:
    """
    Multiprocessing: split data into chunks, process in parallel processes.
    CPU-bound → real speedup because each process has its own Python interpreter.
    """
    chunks = np.array_split(data, n_processes)
    start  = time.perf_counter()

    with ProcessPoolExecutor(max_workers=n_processes) as executor:
        results = list(executor.map(cpu_chunk_aggregation, chunks))

    elapsed = time.perf_counter() - start
    merged  = {k: sum(r[k] for r in results) for k in results[0]}
    return merged, elapsed


def benchmark_multiprocessing(n_processes: int = 4):
    print("─" * 60)
    print("  MULTIPROCESSING BENCHMARK (CPU-bound chunk aggregation)")
    print("─" * 60)

    data = generate_large_delivery_array(500_000)
    print(f"  Dataset size: {data.shape[0]:,} rows × {data.shape[1]} cols")

    # Sequential
    seq_result, t_seq = sequential_aggregation(data, n_chunks=n_processes)
    print(f"  Sequential time : {t_seq:.4f}s")
    print(f"  Results (seq)   : {seq_result}")

    # Parallel
    par_result, t_par = parallel_aggregation(data, n_processes=n_processes)
    print(f"  Parallel time   : {t_par:.4f}s  ({n_processes} processes)")
    print(f"  Results (par)   : {par_result}")

    speedup = t_seq / t_par if t_par > 0 else float("inf")
    print(f"  Speedup         : {speedup:.2f}x")
    print()

    return {
        "sequential_sec": round(t_seq, 4),
        "parallel_sec":   round(t_par, 4),
        "n_processes":    n_processes,
        "speedup":        round(speedup, 2),
    }


# ─────────────────────────────────────────────────────────────
# SECTION 2D — COMBINED BENCHMARK TABLE
# ─────────────────────────────────────────────────────────────

def print_benchmark_table(threading_times: tuple, mp_stats: dict):
    t_seq_thr, t_thr = threading_times
    print("=" * 70)
    print("  BENCHMARKING RESULTS SUMMARY")
    print("=" * 70)
    rows = [
        ("Approach",              "Task Type",   "Sequential (s)", "Optimised (s)", "Speedup"),
        ("threading (6 workers)", "I/O-bound",
         f"{t_seq_thr:.3f}", f"{t_thr:.3f}",
         f"{t_seq_thr / t_thr:.2f}x"),
        (f"multiprocessing ({mp_stats['n_processes']} procs)", "CPU-bound",
         f"{mp_stats['sequential_sec']}", f"{mp_stats['parallel_sec']}",
         f"{mp_stats['speedup']}x"),
    ]
    col_w = [30, 12, 16, 14, 10]
    sep = "+" + "+".join("-" * (w + 2) for w in col_w) + "+"
    print(sep)
    for i, row in enumerate(rows):
        line = "|" + "|".join(f" {str(v):<{col_w[j]}} " for j, v in enumerate(row)) + "|"
        print(line)
        if i == 0:
            print(sep)
    print(sep)
    print()
    print("  Key Insight:")
    print("  • threading achieves concurrency for I/O-bound work because threads")
    print("    release the GIL during blocking system calls (network, disk).")
    print("  • multiprocessing achieves true parallelism for CPU-bound work by")
    print("    running separate Python interpreters — each with its own GIL.")
    print()


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print_gil_analysis()

    # Threading benchmark (I/O simulation)
    threading_times = benchmark_threading()

    # Multiprocessing benchmark (CPU-bound)
    n_proc = min(4, multiprocessing.cpu_count())
    mp_stats = benchmark_multiprocessing(n_processes=n_proc)

    # Summary table
    print_benchmark_table(threading_times, mp_stats)
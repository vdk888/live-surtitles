"""
Parakeet inference benchmark.
Run under both x86 and ARM64 Python installs to compare per-chunk latency.

Usage:
    python benchmark_inference.py            # default: 10 runs, 5s synthetic clip
    python benchmark_inference.py --runs 20

Output: prints arch, OS, ORT version, providers, then min/median/mean ms.
"""
import argparse
import os
import platform
import statistics
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10, help="Number of inference iterations")
    ap.add_argument("--seconds", type=float, default=5.0, help="Length of synthetic audio")
    ap.add_argument("--sr", type=int, default=16000, help="Sample rate")
    args = ap.parse_args()

    print("=" * 60)
    print("PARAKEET INFERENCE BENCHMARK")
    print("=" * 60)
    print(f"Host       : {platform.node()}")
    print(f"OS         : {platform.system()} {platform.release()}")
    print(f"Arch       : {platform.machine()}  (Python: {platform.architecture()[0]})")
    print(f"Python     : {platform.python_version()} @ {sys.executable}")
    print(f"Cores      : {os.cpu_count()}")

    try:
        import onnxruntime as ort
        print(f"ORT        : {ort.__version__}")
        print(f"Providers  : {ort.get_available_providers()}")
    except Exception as e:
        print(f"onnxruntime not importable: {e}")
        sys.exit(1)

    try:
        import onnx_asr
    except Exception as e:
        print(f"onnx_asr not importable: {e}")
        sys.exit(1)

    print()
    print(f"Loading Parakeet TDT 0.6b v3 (int8)...")
    t0 = time.perf_counter()
    model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", quantization="int8")
    load_s = time.perf_counter() - t0
    print(f"Loaded in {load_s:.1f}s")

    # Synthetic audio: noise + a sine "speech-ish" pattern. Real perf depends
    # only on model + ORT path, not transcription quality. We just need
    # representative compute.
    n = int(args.seconds * args.sr)
    rng = np.random.default_rng(42)
    audio = (
        0.01 * rng.standard_normal(n).astype(np.float32)
        + 0.05 * np.sin(2 * np.pi * 220 * np.arange(n) / args.sr).astype(np.float32)
    )

    # Warm up (first call is always slow — JIT, allocator, etc.)
    print("Warming up (1 untimed run)...")
    _ = model.recognize(audio, sample_rate=args.sr)

    print(f"Running {args.runs} timed iterations on {args.seconds:.1f}s clips...")
    times_ms = []
    for i in range(args.runs):
        t = time.perf_counter()
        _ = model.recognize(audio, sample_rate=args.sr)
        dt_ms = (time.perf_counter() - t) * 1000
        times_ms.append(dt_ms)
        print(f"  run {i+1:2d}: {dt_ms:7.1f} ms")

    times_ms.sort()
    print()
    print("-" * 60)
    print("RESULTS")
    print("-" * 60)
    print(f"Min        : {min(times_ms):7.1f} ms")
    print(f"Median     : {statistics.median(times_ms):7.1f} ms")
    print(f"Mean       : {statistics.mean(times_ms):7.1f} ms")
    print(f"Max        : {max(times_ms):7.1f} ms")
    print(f"P90        : {times_ms[int(0.9 * len(times_ms))]:7.1f} ms")
    print()
    rtf = statistics.median(times_ms) / 1000.0 / args.seconds
    print(f"Real-time factor (median): {rtf:.3f}")
    print(f"  (RTF < 1.0 = faster than real-time. Lower is better.)")
    print()


if __name__ == "__main__":
    main()

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch


PROJECT_DIR = Path(__file__).resolve().parents[1]
PACKAGE_PARENT = PROJECT_DIR.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from nsanqs.nqs_model import DenseAttention, NSparseAttention


def parse_int_list(text):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def make_module(kind, d_model, n_head, window, compress, select, num_selected):
    if kind == "dense":
        return DenseAttention(d_model, n_head)
    if kind == "nsa":
        return NSparseAttention(
            d_model,
            n_head,
            window_size=window,
            compress_block=compress,
            select_block=select,
            num_selected=num_selected,
        )
    raise ValueError(f"unknown attention kind: {kind}")


def bench_one(module, shape, device, dtype, warmup, iters, backward):
    module.to(device=device, dtype=dtype)
    module.train(backward)
    times = []

    for _ in range(warmup):
        x = torch.randn(shape, device=device, dtype=dtype, requires_grad=backward)
        y = module(x)
        if backward:
            loss = y.square().mean()
            loss.backward()
            module.zero_grad(set_to_none=True)
        synchronize(device)

    for _ in range(iters):
        x = torch.randn(shape, device=device, dtype=dtype, requires_grad=backward)
        synchronize(device)
        t0 = time.perf_counter()
        y = module(x)
        if backward:
            loss = y.square().mean()
            loss.backward()
            module.zero_grad(set_to_none=True)
        synchronize(device)
        times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "iters": iters,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark DenseAttention vs NSparseAttention scaling."
    )
    parser.add_argument("--lengths", default="32,64,128,256,512",
                        help="Comma-separated sequence lengths.")
    parser.add_argument("--batch", type=int, default=8,
                        help="Batch size for synthetic attention inputs.")
    parser.add_argument("--d-model", type=int, default=128,
                        help="Hidden size.")
    parser.add_argument("--n-head", type=int, default=4,
                        help="Number of attention heads.")
    parser.add_argument("--window", type=int, default=4,
                        help="NSA sliding window size.")
    parser.add_argument("--compress", type=int, default=8,
                        help="NSA compressed block size.")
    parser.add_argument("--select", type=int, default=8,
                        help="NSA selected block size.")
    parser.add_argument("--num-selected", type=int, default=2,
                        help="NSA number of selected blocks.")
    parser.add_argument("--warmup", type=int, default=5,
                        help="Warmup iterations per length.")
    parser.add_argument("--iters", type=int, default=20,
                        help="Measured iterations per length.")
    parser.add_argument("--forward-only", action="store_true",
                        help="Measure forward pass only instead of forward+backward.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="Device to benchmark.")
    parser.add_argument("--threads", type=int, default=0,
                        help="Set torch CPU threads when >0.")
    parser.add_argument("--output", default=None,
                        help="Output JSON path. Defaults to results_benchmarks/attention_scaling.json.")
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    dtype = torch.float32
    lengths = parse_int_list(args.lengths)
    backward = not args.forward_only

    out_path = (
        Path(args.output)
        if args.output is not None
        else PROJECT_DIR / "results_benchmarks" / "attention_scaling.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dense = make_module("dense", args.d_model, args.n_head, args.window,
                        args.compress, args.select, args.num_selected)
    nsa = make_module("nsa", args.d_model, args.n_head, args.window,
                      args.compress, args.select, args.num_selected)

    results = {
        "device": str(device),
        "dtype": str(dtype),
        "batch": args.batch,
        "d_model": args.d_model,
        "n_head": args.n_head,
        "mode": "forward" if args.forward_only else "forward_backward",
        "dense_params": count_params(dense),
        "nsa_params": count_params(nsa),
        "lengths": [],
    }

    print("=" * 78)
    print("DenseAttention vs NSparseAttention Scaling Benchmark")
    print(f"device={device} | mode={results['mode']} | batch={args.batch} | d_model={args.d_model}")
    print(f"dense_params={results['dense_params']:,} | nsa_params={results['nsa_params']:,}")
    print("=" * 78)
    print(f"{'N':>6s} | {'Dense ms':>10s} | {'NSA ms':>10s} | {'Dense/NSA':>9s} | {'Winner':>8s}")
    print("-" * 78)

    for n in lengths:
        shape = (args.batch, n, args.d_model)
        dense_stats = bench_one(
            dense, shape, device, dtype, args.warmup, args.iters, backward
        )
        nsa_stats = bench_one(
            nsa, shape, device, dtype, args.warmup, args.iters, backward
        )
        speedup = dense_stats["mean_ms"] / nsa_stats["mean_ms"]
        winner = "NSA" if speedup > 1.0 else "Dense"
        row = {
            "length": n,
            "dense": dense_stats,
            "nsa": nsa_stats,
            "dense_over_nsa": speedup,
            "winner": winner,
        }
        results["lengths"].append(row)
        print(
            f"{n:6d} | {dense_stats['mean_ms']:10.3f} | "
            f"{nsa_stats['mean_ms']:10.3f} | {speedup:9.3f} | {winner:>8s}"
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("-" * 78)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()


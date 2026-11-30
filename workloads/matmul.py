"""Workload: FP32 matrix multiply (GEMM), the core operation of AI workloads.

Multiplies two N x N matrices over and over for a fixed time and reports speed
in GFLOPS (billions of floating-point operations per second).

    python matmul.py --backend torch --n 4096 --seconds 30    # on the GPU (cuBLAS underneath)
    python matmul.py --backend numpy --n 1024 --seconds 5     # on the CPU, for trying it without a GPU

One N x N multiply costs 2 x N^3 operations (N^3 multiplies and N^3 adds).
"""

import argparse
import sys
import time


def run_numpy(n: int, seconds: float) -> tuple[int, float, float]:
    import numpy as np

    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, n), dtype=np.float32)
    b = rng.standard_normal((n, n), dtype=np.float32)
    c = np.empty_like(a)
    np.matmul(a, b, out=c)  # untimed first call

    print("WATTLAB_BEGIN", flush=True)
    start = time.perf_counter()
    iterations = 0
    while time.perf_counter() - start < seconds:
        np.matmul(a, b, out=c)
        iterations += 1
    elapsed = time.perf_counter() - start
    print("WATTLAB_END", flush=True)
    return iterations, elapsed, float(c[0, 0])


def run_torch(n: int, seconds: float, device: str) -> tuple[int, float, float]:
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        print("error: PyTorch cannot see a CUDA GPU. Install the CUDA build of PyTorch, or use --device cpu.")
        sys.exit(2)

    def wait_for_gpu() -> None:
        # GPU calls return before the work is done. Waiting here makes the
        # timer measure the real work, not just the time to queue it.
        if device == "cuda":
            torch.cuda.synchronize()

    generator = torch.Generator(device=device).manual_seed(0)
    a = torch.randn(n, n, device=device, dtype=torch.float32, generator=generator)
    b = torch.randn(n, n, device=device, dtype=torch.float32, generator=generator)
    c = torch.empty_like(a)
    for _ in range(3):  # untimed: lets the library initialise and the clocks ramp up
        torch.matmul(a, b, out=c)
    wait_for_gpu()
    if device == "cuda":
        print(f"device: {torch.cuda.get_device_name(0)}", flush=True)

    print("WATTLAB_BEGIN", flush=True)
    start = time.perf_counter()
    iterations = 0
    while time.perf_counter() - start < seconds:
        torch.matmul(a, b, out=c)
        wait_for_gpu()
        iterations += 1
    elapsed = time.perf_counter() - start
    print("WATTLAB_END", flush=True)
    return iterations, elapsed, float(c[0, 0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["torch", "numpy"], default="torch")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="torch backend only")
    parser.add_argument("--n", type=int, default=4096, help="matrix size (default 4096)")
    parser.add_argument("--seconds", type=float, default=30.0, help="how long to keep multiplying")
    args = parser.parse_args()

    if args.backend == "numpy":
        iterations, elapsed, sample = run_numpy(args.n, args.seconds)
    else:
        iterations, elapsed, sample = run_torch(args.n, args.seconds, args.device)

    operations = 2.0 * args.n**3 * iterations
    print(f"n={args.n} iterations={iterations} elapsed={elapsed:.3f}s check={sample:.4f}")
    print(f"GFLOPS: {operations / elapsed / 1e9:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

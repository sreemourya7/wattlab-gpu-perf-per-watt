"""A stand-in workload for trying the runner without a GPU.

It behaves like a real benchmark:
    1. "loads" for a moment (like loading a model),
    2. prints WATTLAB_BEGIN, does its timed work, prints WATTLAB_END,
    3. prints its score.

    python examples/fake_workload.py --load-seconds 1 --work-seconds 3
"""

import argparse
import sys
import time


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-seconds", type=float, default=1.0)
    parser.add_argument("--work-seconds", type=float, default=3.0)
    parser.add_argument("--no-markers", action="store_true")
    parser.add_argument("--fail", action="store_true", help="exit with an error, to test failure handling")
    parser.add_argument("--no-score", action="store_true", help="skip printing the score")
    args = parser.parse_args()

    print("loading ...", flush=True)
    time.sleep(args.load_seconds)
    if args.fail:
        print("something went wrong", flush=True)
        return 3

    if not args.no_markers:
        print("WATTLAB_BEGIN", flush=True)
    start = time.perf_counter()
    operations = 0
    x = 0.0
    while time.perf_counter() - start < args.work_seconds:
        for i in range(2000):
            x += i * 0.5
        operations += 2000
    elapsed = time.perf_counter() - start
    if not args.no_markers:
        print("WATTLAB_END", flush=True)

    if not args.no_score:
        print(f"score: {operations / elapsed / 1e6:.3f}")  # million operations per second
    return 0


if __name__ == "__main__":
    sys.exit(main())

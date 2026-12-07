"""Train every experiment with every seed, several runs at a time."""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from rocket_landing import config
from rocket_landing.training import run_name, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    jobs = [(exp, seed) for exp in config.EXPERIMENTS for seed in config.TRAIN_SEEDS]
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(train, exp, seed): run_name(exp, seed) for exp, seed in jobs}
        for done, future in enumerate(as_completed(futures), start=1):
            future.result()  # re-raise any error from the worker
            minutes = (time.time() - start) / 60
            print(f"[{done}/{len(jobs)}] {futures[future]} done at {minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()

"""Monte Carlo benchmark of the search strategies (and of estimator ablations).

Every strategy flies the same scenarios (same leak, weather, launch point and plume
realisation), so differences are paired. Results are appended to a CSV as missions finish,
and missions already in the file are skipped, so an interrupted run can be resumed.

    python experiments/benchmark.py --platform multirotor --seeds 1000:1050
    python experiments/benchmark.py --platform multirotor --strategies infotaxis \
        --tag gaussian_likelihood --set likelihood=gaussian --out results/ablations.csv

The algorithm parameters were tuned on seeds 1-16; the reported benchmark uses seeds from
1000 upwards, which were not looked at during development.
"""

from __future__ import annotations

import argparse
import ast
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plumenav import STRATEGIES, MissionConfig, run_mission, sample_scenario  # noqa: E402


def _parse_seeds(text: str) -> list[int]:
    if ":" in text:
        a, b = text.split(":")
        return list(range(int(a), int(b)))
    return [int(s) for s in text.split(",")]


def _parse_overrides(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, value = item.split("=", 1)
        try:
            out[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[key] = value
    return out


def _job(platform: str, seed: int, strategy: str, overrides: dict, tag: str) -> dict:
    result = run_mission(sample_scenario(platform, seed), strategy, MissionConfig(**overrides))
    row = result.row()
    row["tag"] = tag
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--platform", choices=("multirotor", "fixedwing"), required=True)
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=STRATEGIES)
    ap.add_argument("--seeds", default="1000:1050")
    ap.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE", help="MissionConfig overrides")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    out = Path(args.out or f"results/benchmark_{args.platform}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    overrides = _parse_overrides(args.set)
    done = set()
    if out.exists():
        with out.open(newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["platform"], int(r["seed"]), r["strategy"], r["tag"]))
    jobs = [
        (args.platform, seed, strategy, overrides, args.tag)
        for seed in _parse_seeds(args.seeds)
        for strategy in args.strategies
        if (args.platform, seed, strategy, args.tag) not in done
    ]
    print(f"{len(jobs)} missions to run ({len(done)} already in {out})", flush=True)
    t0 = time.time()
    writer = None
    with out.open("a", newline="") as f, ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_job, *j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if f.tell() == 0:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(f"[{i}/{len(jobs)} {time.time() - t0:6.0f}s] seed={row['seed']} {row['strategy']:<12} "
                  f"conv={row['converged']!s:<5} err={row['pos_error_m']:7.1f} m  t={row['t_end']:6.0f} s",
                  flush=True)


if __name__ == "__main__":
    main()

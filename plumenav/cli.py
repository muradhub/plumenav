"""Command-line interface: ``plumenav run`` simulates one mission and reports the estimate."""

from __future__ import annotations

import argparse
import json
import sys

from .mission import MissionConfig, run_mission
from .scenarios import PROFILES, STRATEGIES, sample_scenario


def _run(args: argparse.Namespace) -> int:
    record = bool(args.png or args.gif)
    cfg = MissionConfig(record=record, snapshot_every=args.snapshot_every, n_particles=args.particles,
                        likelihood=args.likelihood, temper=args.temper, max_time=args.max_time)
    scenario = sample_scenario(args.platform, args.seed)
    result = run_mission(scenario, args.strategy, cfg)
    row = result.row()
    src = scenario.source
    row["true_x"], row["true_y"] = round(src.x, 2), round(src.y, 2)
    row["est_x"], row["est_y"] = round(result.est_x, 2), round(result.est_y, 2)
    print(json.dumps(row, indent=2))
    if record:
        import matplotlib

        matplotlib.use("Agg")
        from .viz import animate_mission, plot_mission

        if args.png:
            plot_mission(result, args.png)
            print(f"wrote {args.png}", file=sys.stderr)
        if args.gif:
            animate_mission(result, args.gif)
            print(f"wrote {args.gif}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="plumenav", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="simulate one mission")
    run.add_argument("--platform", choices=sorted(PROFILES), default="multirotor")
    run.add_argument("--strategy", choices=STRATEGIES, default="infotaxis")
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--particles", type=int, default=4000)
    run.add_argument("--likelihood", choices=("robust", "asinh", "gaussian"), default="robust")
    run.add_argument("--temper", type=float, default=0.5)
    run.add_argument("--max-time", type=float, default=None, help="override the platform's flight budget (s)")
    run.add_argument("--png", help="save a figure of the mission")
    run.add_argument("--gif", help="save an animation of the mission")
    run.add_argument("--snapshot-every", type=float, default=5.0, help="seconds between recorded frames")
    run.set_defaults(func=_run)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

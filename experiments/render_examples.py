"""Example missions for the README.

The example scenario is not hand-picked: it is the benchmark mission whose infotaxis search
time is closest to the median of the successful ones, i.e. a typical run.

    python experiments/render_examples.py [multirotor] [fixedwing]
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plumenav import MissionConfig, run_mission, sample_scenario  # noqa: E402
from plumenav.viz import (  # noqa: E402
    STRATEGY_LABELS,
    SURFACE,
    TEXT_2,
    _vmax,
    animate_mission,
    draw_snapshot,
    plot_mission,
)

FIG = ROOT / "docs" / "figures"


def typical_seed(platform: str) -> int:
    with (ROOT / "results" / f"benchmark_{platform}.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["strategy"] == "infotaxis" and r["converged"] == "True"
                and r["success"] == "True"]
    times = np.array([float(r["t_converged"]) for r in rows])
    i = int(np.argmin(np.abs(times - np.median(times))))
    return int(rows[i]["seed"])


def compare_strategies(platform: str, seed: int, path: Path) -> None:
    strategies = ("lawnmower", "cast_surge", "entrotaxis", "infotaxis")
    sc = sample_scenario(platform, seed)
    results = [run_mission(sc, s, MissionConfig(record=True, snapshot_every=10.0)) for s in strategies]
    vmax = _vmax(results[-1], [results[-1].trace["snapshots"][-1]])
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.7), constrained_layout=True)
    for k, (ax, res) in enumerate(zip(axes, results, strict=True)):
        snap = res.trace["snapshots"][-1]
        draw_snapshot(ax, res, snap, vmax, legend=(k == 0), title=False)
        status = "stopped, confident" if res.converged else "budget used up"
        ax.set_title(f"{STRATEGY_LABELS[res.strategy]}: {res.t_end / 60:.1f} min, {status}\n"
                     f"error {res.pos_error:.1f} m, Q {res.est_q_kgph:.1f} kg/h (true {sc.source.q_kgph:.1f})",
                     loc="left", fontsize=9)
        if k:
            ax.set_ylabel("")
    fig.text(0.005, 0.005, f"Same scenario and plume realisation for every strategy ({platform}, seed {seed}). "
             "Background: the instantaneous plume when each mission ended.", fontsize=7, color=TEXT_2)
    fig.savefig(path, dpi=140, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    platforms = sys.argv[1:] or ["multirotor", "fixedwing"]
    FIG.mkdir(parents=True, exist_ok=True)
    if "multirotor" in platforms:
        seed = typical_seed("multirotor")
        print("multirotor example seed:", seed)
        cfg = MissionConfig(record=True, snapshot_every=3.0)
        res = run_mission(sample_scenario("multirotor", seed), "infotaxis", cfg)
        animate_mission(res, FIG / "mission_multirotor.gif", fps=8, max_frames=80)
        plot_mission(res, FIG / "mission_multirotor.png")
        compare_strategies("multirotor", seed, FIG / "strategies_multirotor.png")
    if "fixedwing" in platforms:
        seed = typical_seed("fixedwing")
        print("fixed-wing example seed:", seed)
        cfg = MissionConfig(record=True, snapshot_every=6.0)
        res = run_mission(sample_scenario("fixedwing", seed), "infotaxis", cfg)
        plot_mission(res, FIG / "mission_fixedwing.png")


if __name__ == "__main__":
    main()

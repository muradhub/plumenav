"""Mission figures and animations (matplotlib).

Colours follow one fixed scheme everywhere: strategies keep their categorical colour in
every figure, the methane field is a single-hue sequential ramp, and the particle cloud
and the estimate share the first categorical colour.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .estimation import IX, IY
from .mission import MissionResult
from .units import kgm3_to_ppm

TEXT = "#191919"
TEXT_2 = "#666666"
HAIRLINE = "#d9d9d9"
SURFACE = "#ffffff"
PARTICLES = "#257de0"

#: fixed categorical order, one colour per strategy in every figure
STRATEGY_COLORS = {
    "infotaxis": "#257de0",
    "entrotaxis": "#f47230",
    "cast_surge": "#00b894",
    "lawnmower": "#f2a600",
    "mass_balance": "#ee7fac",
}
STRATEGY_LABELS = {
    "infotaxis": "Infotaxis",
    "entrotaxis": "Entrotaxis",
    "cast_surge": "Cast & surge",
    "lawnmower": "Lawnmower",
    "mass_balance": "Mass balance",
}
_CH4_RAMP = ["#fff1e8", "#fcd2b8", "#f8a878", "#f47230", "#c9561c", "#8f3a10"]


def ch4_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("ch4", _CH4_RAMP)
    cmap.set_under((1.0, 1.0, 1.0, 0.0))
    cmap.set_bad((1.0, 1.0, 1.0, 0.0))
    return cmap


def style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(HAIRLINE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=TEXT_2, labelsize=8, width=0.6, length=3)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)
    ax.title.set_color(TEXT)


def concentration_field(result: MissionResult, snap: dict, n: int = 200) -> tuple[np.ndarray, tuple]:
    """Instantaneous enhancement (ppm) at the survey altitude on an ``n x n`` grid over the fence."""
    sc = result.scenario
    box = sc.fence
    xs = np.linspace(box.xmin, box.xmax, n)
    ys = np.linspace(box.ymin, box.ymax, n)
    gx, gy = np.meshgrid(xs, ys)
    plume = result.trace["plume"]
    c = plume.concentration(gx.ravel(), gy.ravel(), sc.profile.altitude, state=snap["puffs"])
    return kgm3_to_ppm(c).reshape(n, n), (box.xmin, box.xmax, box.ymin, box.ymax)


def _ellipse(mean: np.ndarray, cov: np.ndarray, nsig: float = 2.0, n: int = 64) -> np.ndarray:
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-9)
    t = np.linspace(0, 2 * np.pi, n)
    circle = np.stack([np.cos(t), np.sin(t)])
    return (vecs @ (nsig * np.sqrt(vals)[:, None] * circle)).T + mean


def draw_snapshot(ax, result: MissionResult, snap: dict, vmax: float, field: np.ndarray | None = None,
                  extent: tuple | None = None, legend: bool = True, title: bool = True) -> None:
    from matplotlib.colors import LogNorm

    sc = result.scenario
    traj = result.trace["traj"]
    if field is None:
        field, extent = concentration_field(result, snap)
    vmin = max(vmax * 1e-3, 0.02)
    ax.imshow(np.where(field > vmin, field, np.nan), origin="lower", extent=extent, cmap=ch4_cmap(),
              norm=LogNorm(vmin=vmin, vmax=vmax), interpolation="bilinear", zorder=0)
    for box, lw in ((sc.site, 0.8), (sc.fence, 0.8)):
        c = box.corners()
        c = np.vstack([c, c[:1]])
        ax.plot(c[:, 0], c[:, 1], color=HAIRLINE, lw=lw, zorder=1)
    p = snap["particles"]
    ax.scatter(p[:, IX], p[:, IY], s=2.5, color=PARTICLES, alpha=0.35, lw=0, zorder=2, label="posterior samples")
    done = traj[traj[:, 0] <= snap["t"]]
    if len(done):
        ax.plot(done[:, 1], done[:, 2], color=TEXT, lw=1.0, zorder=3, label="flight path")
    px, py, _ = snap["pos"]
    ax.plot(px, py, marker="o", ms=6, color=TEXT, mec=SURFACE, mew=1.5, zorder=5)
    ell = _ellipse(snap["mean"][:2], snap["cov"][:2, :2])
    ax.plot(ell[:, 0], ell[:, 1], color=PARTICLES, lw=1.6, zorder=4, label="estimate (2σ)")
    src = sc.source
    ax.plot(src.x, src.y, marker="*", ms=13, color=TEXT, mec=SURFACE, mew=1.2, ls="none", zorder=6,
            label="true leak")
    _wind_arrow(ax, result)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xlabel("east (m)")
    ax.set_ylabel("north (m)")
    style_axes(ax)
    if title:
        lo, hi = snap["q_ci90"]
        ax.set_title(
            f"t = {snap['t']:.0f} s    Q = {snap['q_median']:.1f} kg/h [{lo:.1f}, {hi:.1f}]    true {src.q_kgph:.1f}",
            fontsize=9, loc="left", color=TEXT,
        )
    if legend:
        leg = ax.legend(loc="lower left", fontsize=7, frameon=True, framealpha=0.9, edgecolor=HAIRLINE,
                        markerscale=1.0)
        for h in leg.legend_handles:
            if hasattr(h, "set_alpha"):
                h.set_alpha(1.0)


def _wind_arrow(ax, result: MissionResult) -> None:
    sc = result.scenario
    a = math.radians(90.0 - (sc.wind_from_deg + 180.0))
    box = sc.fence
    size = 0.08 * box.width
    cx, cy = box.xmax - 1.3 * size, box.ymax - 1.3 * size
    ax.annotate("", xy=(cx + size * math.cos(a) / 2, cy + size * math.sin(a) / 2),
                xytext=(cx - size * math.cos(a) / 2, cy - size * math.sin(a) / 2),
                arrowprops={"arrowstyle": "-|>", "color": TEXT_2, "lw": 1.4}, zorder=7)
    ax.text(box.xmax - 0.03 * box.width, cy - 0.8 * size, f"wind {sc.wind_speed:.1f} m/s", ha="right", va="top",
            fontsize=7, color=TEXT_2, zorder=7)


def _vmax(result: MissionResult, snaps: list[dict]) -> float:
    """Colour-scale top: a high percentile of the cells that actually contain plume."""
    peaks = []
    for s in snaps:
        f = concentration_field(result, s, n=90)[0]
        inside = f[f > 0.05]
        if inside.size:
            peaks.append(np.percentile(inside, 97))
    return float(max(peaks, default=1.0))


def plot_mission(result: MissionResult, path: str | Path, n_panels: int = 3, dpi: int = 160) -> None:
    """Static figure: ``n_panels`` snapshots from launch to the end of the mission."""
    import matplotlib.pyplot as plt

    snaps = result.trace["snapshots"]
    idx = np.unique(np.linspace(0, len(snaps) - 1, n_panels + 1).round().astype(int)[1:])
    chosen = [snaps[i] for i in idx]
    vmax = _vmax(result, chosen)
    fig, axes = plt.subplots(1, len(chosen), figsize=(4.4 * len(chosen), 4.6), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for k, (ax, snap) in enumerate(zip(axes, chosen, strict=True)):
        draw_snapshot(ax, result, snap, vmax, legend=(k == 0))
        if k:
            ax.set_ylabel("")
    fig.savefig(path, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)


def animate_mission(result: MissionResult, path: str | Path, fps: int = 8, max_frames: int = 90,
                    size: float = 5.0, dpi: int = 90) -> None:
    """Animated GIF of the mission (instantaneous plume, flight path, particle cloud)."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    snaps = result.trace["snapshots"]
    if len(snaps) > max_frames:
        snaps = [snaps[i] for i in np.linspace(0, len(snaps) - 1, max_frames).round().astype(int)]
    vmax = _vmax(result, snaps[:: max(1, len(snaps) // 6)])
    fig, ax = plt.subplots(figsize=(size, size + 0.25), constrained_layout=True)

    def frame(i: int):
        ax.clear()
        draw_snapshot(ax, result, snaps[i], vmax, legend=True)
        return []

    frames = list(range(len(snaps))) + [len(snaps) - 1] * 2 * fps  # hold the last frame
    anim = FuncAnimation(fig, frame, frames=frames, blit=False, init_func=lambda: [])
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi, savefig_kwargs={"facecolor": SURFACE})
    plt.close(fig)

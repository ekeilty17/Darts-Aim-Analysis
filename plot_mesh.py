"""
Draw the aim-point mesh used by `ExpectedScoreCalculator`, at several
resolutions, and save one PNG per resolution to `mesh_plots/`.

    python plot_mesh.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import Dartboard

OUT = Path(__file__).parent / "mesh_plots"
RESOLUTIONS = [20, 10, 5, 2, 1, 0.5]
SAVE_DPI = 600

def main():

    OUT.mkdir(exist_ok=True)

    board = Dartboard()
    lim = board.outer_radius
    t = np.linspace(0, 2 * np.pi, 361)

    for res in RESOLUTIONS:

        # The same grid ExpectedScoreCalculator uses
        coords, _ = board.score_map(res)
        X, Y = np.meshgrid(coords, coords)
        on = board.contains(X, Y)

        fig, ax = plt.subplots(figsize=(8, 8), dpi=200)

        # Dot diameter in points: ~1.48 pt per mm at this figure size, so this
        # keeps neighboring dots apart; floored so fine meshes stay visible.
        d = max(0.35 * res * 1.48, 0.45)
        ax.scatter(X[~on], Y[~on], s=d ** 2, c="#c4c7cc", linewidths=0, zorder=3)
        ax.scatter(X[on], Y[on], s=d ** 2, c="#1f2328", linewidths=0, zorder=3)

        # Board outline and wires, for reference
        for r in board.ring_radii:
            ax.plot(
                r * np.cos(t), r * np.sin(t),
                c="#e5484d", lw=0.5, alpha=0.8, zorder=1,
            )
        for a in board.boundary_angles:
            ax.plot(
                [board.outer_bull_radius * np.cos(a), lim * np.cos(a)],
                [board.outer_bull_radius * np.sin(a), lim * np.sin(a)],
                c="#e5484d", lw=0.4, alpha=0.8, zorder=1,
            )

        ax.set_aspect("equal")
        pad = lim + 10
        ax.set_xlim(-pad, pad)
        ax.set_ylim(-pad, pad)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title(
            f"Aim-point mesh, {res:g} mm resolution\n"
            f"{len(coords)} x {len(coords)} = {X.size:,} points "
            f"({int(on.sum()):,} on the board)"
        )

        path = OUT / f"mesh_{res:g}mm.png"
        fig.savefig(path, bbox_inches="tight", dpi=SAVE_DPI)
        plt.close(fig)
        print(path.name, len(coords), X.size, int(on.sum()))

if __name__ == "__main__":
    main()
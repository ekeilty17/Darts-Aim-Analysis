"""Plotly figures. Depends on the core library, never the other way round."""

import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

HEATMAP_OPACITY = 0.6

# Board line/label colors by theme (key is `dark`). "Muted" is used where
# the board should recede behind the overlaid distribution.
BOARD_COLOR = {False: "black", True: "white"}
MUTED_BOARD_COLOR = {False: "#c4c7cc", True: "#4a4f57"}


def board_figure(board, line_color="black", label_color="black",
                 underlay=()):
    """
    Dartboard rings, segment boundaries and numbers.

    Everything is drawn as traces (not layout shapes, which Plotly always
    paints above traces) so that anything added afterwards, such as the
    distribution contours, is drawn on top. Traces in `underlay` are
    drawn first, beneath the board lines.
    """

    fig = go.Figure()

    for trace in underlay:
        fig.add_trace(trace)

    # Rings: one trace, circles separated by None
    t = np.linspace(0, 2 * np.pi, 361)
    ring_x, ring_y = [], []
    for r in board.ring_radii:
        ring_x += list(r * np.cos(t)) + [None]
        ring_y += list(r * np.sin(t)) + [None]

    fig.add_trace(go.Scatter(
        x=ring_x, y=ring_y, mode="lines",
        line=dict(color=line_color, width=1.2),
        hoverinfo="skip", showlegend=False,
    ))

    # Segment wires run from the outer bull to the outer edge
    wire_x, wire_y = [], []
    for a in board.boundary_angles:
        for r in (board.outer_bull_radius, board.outer_radius):
            wire_x.append(r * np.cos(a))
            wire_y.append(r * np.sin(a))
        wire_x.append(None)
        wire_y.append(None)

    fig.add_trace(go.Scatter(
        x=wire_x, y=wire_y, mode="lines",
        line=dict(color=line_color, width=0.8),
        hoverinfo="skip", showlegend=False,
    ))

    ts = board.label_angles

    fig.add_trace(go.Scatter(
        x=board.label_radius * np.cos(ts),
        y=board.label_radius * np.sin(ts),
        mode="text", text=[str(n) for n in board.segments],
        textfont=dict(color=label_color, size=13),
        hoverinfo="skip", showlegend=False,
    ))

    lim = board.outer_radius + 10
    fig.update_xaxes(range=[-lim, lim], visible=False, constrain="domain")
    fig.update_yaxes(
        range=[-lim, lim], visible=False,
        scaleanchor="x", scaleratio=1,
    )
    fig.update_layout(
        height=680, margin=dict(l=10, r=10, t=60, b=10),
        legend=dict(x=1.0, y=1.0, xanchor="right", yanchor="top"),
    )

    return fig


def add_contours(fig, distribution, center, color="red"):
    """1, 2 and 3 sigma contours of `distribution` about `center`."""

    for k, dash in ((1, "solid"), (2, "dash"), (3, "dot")):
        ex, ey = distribution.contour(center, k)
        fig.add_trace(go.Scatter(
            x=ex, y=ey, mode="lines",
            line=dict(color=color, width=2.5, dash=dash),
            name=f"{k}σ", hoverinfo="skip",
        ))


def distribution_figure(board, distribution, dark=False):
    """
    The throw distribution on its own, drawn about the board center.
    Independent of any expected-score computation.
    """

    # Board is muted so the red contours stand out
    color = MUTED_BOARD_COLOR[dark]
    fig = board_figure(board, line_color=color, label_color=color)

    add_contours(fig, distribution, (0, 0))

    fig.update_layout(title="Throw distribution")

    return fig


def optimal_aim_figure(board, distribution, score_map, dark=False):
    """
    Expected-score heatmap with the throw distribution centered on the
    optimal aim point.
    """

    opt_x, opt_y, opt_score = score_map.optimal_aim

    heatmap = go.Heatmap(
        x=score_map.coords, y=score_map.coords,
        z=score_map.on_board_values,
        colorscale="Viridis", opacity=HEATMAP_OPACITY,
        colorbar=dict(title="Expected score"),
        hovertemplate=(
            "aim (%{x:.1f}, %{y:.1f}) mm"
            "<br>expected %{z:.2f}<extra></extra>"
        ),
    )

    color = BOARD_COLOR[dark]
    fig = board_figure(
        board, line_color=color, label_color=color, underlay=[heatmap]
    )

    add_contours(fig, distribution, (opt_x, opt_y))

    fig.add_trace(go.Scatter(
        x=[opt_x], y=[opt_y],
        mode="markers", name="Optimal aim",
        marker=dict(
            symbol="x", color="red", size=9,
            line=dict(width=2, color="red"),
        ),
        hovertemplate=(
            "optimal aim (%{x:.1f}, %{y:.1f}) mm<extra></extra>"
        ),
    ))

    fig.update_layout(title=(
        f"Expected dart score"
    ))

    return fig


def fit_figure(board, points, mean, distribution, dark=False):
    """
    Recorded throws with the Gaussian fitted to them: its 1, 2 and 3 sigma
    contours are drawn about the group center `mean`.
    """

    points = np.asarray(points, dtype=float)

    color = MUTED_BOARD_COLOR[dark]
    fig = board_figure(board, line_color=color, label_color=color)

    fig.add_trace(go.Scatter(
        x=points[:, 0], y=points[:, 1], mode="markers", name="Throws",
        marker=dict(color="#3b82d4", size=9, line=dict(width=1, color="white")),
        hovertemplate="throw (%{x:.1f}, %{y:.1f}) mm<extra></extra>",
    ))

    add_contours(fig, distribution, mean)

    fig.add_trace(go.Scatter(
        x=[mean[0]], y=[mean[1]], mode="markers", name="Group center",
        marker=dict(
            symbol="x", color="red", size=14, line=dict(width=3, color="red"),
        ),
        hovertemplate="group center (%{x:.1f}, %{y:.1f}) mm<extra></extra>",
    ))

    fig.update_layout(title="Fitted throw distribution")

    return fig


def trimmed_colorscale(name, lo=0.1, hi=0.9, steps=64):
    """
    A colorscale made from the `lo`..`hi` part of a named one, stretched
    back to 0..1. Drops the extremes that are hard to see on the board.
    """

    fractions = np.linspace(0, 1, steps)
    colors = sample_colorscale(name, list(lo + (hi - lo) * fractions))

    return [[float(f), c] for f, c in zip(fractions, colors)]


def sweep_figure(board, sigmas, aims, max_gap=60.0, colorscale="Plasma_r", dark=False):
    """
    Optimal aim (x, y, score) for each sigma, drawn on the board as a
    curve whose color follows sigma. The default colorscale is reversed
    so that large sigmas are dark and small sigmas are bright, and the
    outermost 10% at each end is trimmed so both ends stay visible.

    The optimal aim sometimes jumps (e.g. from triple 20 to triple 19). If
    consecutive points are more than `max_gap` mm apart, they are not
    connected.
    """

    colorscale = trimmed_colorscale(colorscale)

    color = BOARD_COLOR[dark]
    fig = board_figure(board, line_color=color, label_color=color)

    sigmas = np.asarray(sigmas, dtype=float)
    xs = np.array([a[0] for a in aims], dtype=float)
    ys = np.array([a[1] for a in aims], dtype=float)

    s_min, s_max = sigmas.min(), sigmas.max()
    span = (s_max - s_min) or 1.0

    # Plotly can't vary a line's color along one trace, so draw one short
    # segment per consecutive pair, colored by the mean sigma of the pair.
    for i in range(len(sigmas) - 1):

        if np.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) > max_gap:
            continue

        mid = (sigmas[i] + sigmas[i + 1]) / 2

        fig.add_trace(go.Scatter(
            x=xs[i:i + 2], y=ys[i:i + 2], mode="lines",
            line=dict(
                width=5,
                color=sample_colorscale(
                    colorscale, [(mid - s_min) / span]
                )[0],
            ),
            hoverinfo="skip", showlegend=False,
        ))

    # Small markers carry the colorbar and the hover text
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers", showlegend=False,
        marker=dict(
            size=5, color=sigmas, colorscale=colorscale,
            cmin=s_min, cmax=s_max,
            colorbar=dict(title="σ_rms (mm)"),
        ),
        customdata=[[s, a[2]] for s, a in zip(sigmas, aims)],
        hovertemplate=(
            "σ = %{customdata[0]:.1f} mm"
            "<br>aim (%{x:.1f}, %{y:.1f}) mm"
            "<br>expected %{customdata[1]:.2f}<extra></extra>"
        ),
    ))

    fig.update_layout(title="Optimal aim vs throwing accuracy")

    return fig

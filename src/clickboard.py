"""
A dartboard drawn as SVG, for the click-to-record-throws component in
app.py. Plotly can't record arbitrary clicks, so this board is a custom
Streamlit component; this module only builds its markup.
"""

import numpy as np

from .plotting import BOARD_COLOR, MUTED_BOARD_COLOR

THROW_COLOR = "#ff4b4b"

# Streamlit v2 component code. It draws the SVG passed in `data.svg` and
# reports each click as a trigger value in board millimeters (y up).
#
# This function runs again, with the same `parentElement`, every time
# `data` changes, and the previous run's cleanup only fires on unmount. So
# it must be idempotent: reuse one host element and replace its contents,
# rather than appending a new board each time.
CLICKBOARD_JS = """
export default function (component) {
    const { data, setTriggerValue, parentElement } = component;

    let host = parentElement.querySelector('.board-host');
    if (!host) {
        host = document.createElement('div');
        host.className = 'board-host';
        parentElement.appendChild(host);
    }

    host.innerHTML = data.svg;

    // Assigned (not added) so a rerun replaces the previous handler
    host.onclick = (e) => {
        const svg = host.querySelector('svg');
        // Screen -> viewBox coordinates, which are millimeters with y down
        const p = new DOMPoint(e.clientX, e.clientY)
            .matrixTransform(svg.getScreenCTM().inverse());
        setTriggerValue('click', { x: p.x, y: -p.y });
    };

    return () => host.remove();
}
"""

CLICKBOARD_CSS = """
svg {
    display: block;
    width: 100%;
    max-width: 680px;
    margin: 0 auto;
    cursor: crosshair;
}
"""


def board_limit(board):
    """Half-width of the drawn area (mm); clicks beyond it are ignored."""
    return board.outer_radius + 10


def board_svg(board, throws=(), dark=False):
    """
    SVG of the board with a marker at each throw (x, y in mm).

    The viewBox is in mm with y pointing down, so the page script flips y
    on the way in and the JS flips it back on the way out.
    """

    lim = board_limit(board)
    line = BOARD_COLOR[dark]
    label = MUTED_BOARD_COLOR[dark]

    parts = [
        f'<svg viewBox="{-lim} {-lim} {2 * lim} {2 * lim}" '
        'xmlns="http://www.w3.org/2000/svg">',
        # Transparent (not "none") so empty board area still takes clicks
        f'<rect x="{-lim}" y="{-lim}" width="{2 * lim}" height="{2 * lim}" '
        'fill="transparent"/>',
    ]

    for r in board.ring_radii:
        parts.append(
            f'<circle cx="0" cy="0" r="{r}" fill="none" '
            f'stroke="{line}" stroke-width="0.8"/>'
        )

    for a in board.boundary_angles:
        x1, y1 = board.outer_bull_radius * np.cos(a), board.outer_bull_radius * np.sin(a)
        x2, y2 = board.outer_radius * np.cos(a), board.outer_radius * np.sin(a)
        parts.append(
            f'<line x1="{x1:.2f}" y1="{-y1:.2f}" x2="{x2:.2f}" y2="{-y2:.2f}" '
            f'stroke="{line}" stroke-width="0.5"/>'
        )

    for n, a in zip(board.segments, board.label_angles):
        parts.append(
            f'<text x="{board.label_radius * np.cos(a):.2f}" '
            f'y="{-board.label_radius * np.sin(a):.2f}" '
            'text-anchor="middle" dominant-baseline="central" '
            f'font-size="10" fill="{label}" pointer-events="none">{n}</text>'
        )

    for x, y in throws:
        parts.append(
            f'<circle cx="{x:.1f}" cy="{-y:.1f}" r="2.5" fill="{THROW_COLOR}" '
            f'stroke="{line}" stroke-width="0.5" pointer-events="none"/>'
        )

    parts.append("</svg>")

    return "".join(parts)

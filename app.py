"""Interactive dart aiming optimizer. Run with:  streamlit run app.py"""

from pathlib import Path

import numpy as np
import streamlit as st

from src import Dartboard, ExpectedScoreCalculator, Gaussian2D
from src.clickboard import (
    CLICKBOARD_CSS, CLICKBOARD_JS, board_limit, board_svg,
)
from src.plotting import (
    distribution_figure, fit_figure, optimal_aim_figure, sweep_figure,
)

TITLE = "Darts Aim Analysis"
VIEWS = ("Fit from throws", "Optimal aim", "Accuracy sweep")
FIT_VIEW = VIEWS[0]

# Plotly's download-as-PNG button saves at screen resolution by default,
# which looks soft; scale=4 renders it at 4x.
PLOT_CONFIG = {
    "toImageButtonOptions": {"format": "png", "scale": 4},
}

st.set_page_config(page_title=TITLE, page_icon="🎯", layout="wide")

BOARD = Dartboard()


# --------------------------------------------------------------------------
# Computation (cached)
# --------------------------------------------------------------------------

@st.cache_resource
def get_calculator(resolution):
    return ExpectedScoreCalculator(BOARD, resolution=resolution)


@st.cache_data(show_spinner=False)
def compute_single(resolution, sigma_x, sigma_y, rho):
    distribution = Gaussian2D.from_sigmas(sigma_x, sigma_y, rho)
    return get_calculator(resolution).compute(distribution)


@st.cache_data(show_spinner=False)
def compute_sweep(resolution, sigma_x, sigma_y, rho, sigmas):
    """Optimal aim as the distribution shape is scaled to each rms sigma."""
    base = Gaussian2D.from_sigmas(sigma_x, sigma_y, rho)
    distributions = [base.scaled(s / base.rms_sigma) for s in sigmas]
    return get_calculator(resolution).optimal_aims(distributions)


def shape_key(sigma_x, sigma_y, rho):
    """What a sweep depends on: the shape, not the overall size."""
    return (round(sigma_x / sigma_y, 6), rho)


# --------------------------------------------------------------------------
# Header: title and view toggle, pinned in Streamlit's top bar (see style.css)
# --------------------------------------------------------------------------

st.html(f"<style>{(Path(__file__).parent / 'style.css').read_text()}</style>")

with st.container(key="appheader", horizontal=True, vertical_alignment="center"):
    st.markdown(
        f'<span class="app-title">{TITLE}</span>', unsafe_allow_html=True
    )
    view = st.segmented_control(
        "View", VIEWS, default=VIEWS[0], required=True,
        key="view", label_visibility="collapsed",
    )


# --------------------------------------------------------------------------
# Sidebar controls: shared ones first, then the ones for the active view
# --------------------------------------------------------------------------

# Recorded throws (x, y in mm), shared by the click board and the sidebar
st.session_state.setdefault("throws", [])


def undo_throw():
    st.session_state.throws = st.session_state.throws[:-1]


def clear_throws():
    st.session_state.throws = []


def apply_fit():
    """Set the other tabs' distribution sliders to the fitted values."""

    cov = st.session_state.fit["distribution"].cov
    sx, sy = np.sqrt(np.diag(cov))

    # Sliders only accept values within their range, on their step
    st.session_state.sigma_x = float(np.clip(round(sx), 1, 100))
    st.session_state.sigma_y = float(np.clip(round(sy), 1, 100))
    st.session_state.rho = float(np.clip(
        round(cov[0, 1] / (sx * sy) / 0.05) * 0.05, -0.95, 0.95
    ).round(2))

    clipped = max(sx, sy) > 100
    st.toast(
        "Distribution sliders updated from the fit"
        + (r" ($\sigma$ capped at 100 mm)." if clipped else "."),
    )


# The "Fit from throws" sidebar is built in its main panel below, after the
# board has handled a click, so that its throw count is never a click behind.
if view != FIT_VIEW:

    st.sidebar.header("Throw distribution")

    # Kept across view switches even though they're only drawn on these views
    sigma_x = st.sidebar.slider(
        r"$\sigma_x$ (mm)", 1.0, 100.0, 40.0, 1.0,
        key="sigma_x", persist_state="session",
    )
    sigma_y = st.sidebar.slider(
        r"$\sigma_y$ (mm)", 1.0, 100.0, 40.0, 1.0,
        key="sigma_y", persist_state="session",
    )
    rho = st.sidebar.slider(
        r"Correlation $\rho$", -0.95, 0.95, 0.0, 0.05,
        key="rho", persist_state="session",
    )

    distribution = Gaussian2D.from_sigmas(sigma_x, sigma_y, rho)
    cov = distribution.cov

    st.sidebar.caption(
        rf"$\Sigma = \begin{{bmatrix}} {cov[0, 0]:.0f} & {cov[0, 1]:.0f} \\ "
        rf"{cov[1, 0]:.0f} & {cov[1, 1]:.0f} \end{{bmatrix}}$"
    )

    st.sidebar.header("Compute")

    resolution = st.sidebar.select_slider(
        "Grid resolution (mm)",
        options=[0.5, 1.0, 2.0], value=1.0,
        key="resolution", persist_state="session",
    )

    if view == "Optimal aim":

        if st.sidebar.button("Compute optimal aim", type="primary",
                             width="stretch"):
            with st.spinner("Computing..."):
                st.session_state.single = dict(
                    params=(resolution, sigma_x, sigma_y, rho),
                    distribution=distribution,
                    score_map=compute_single(
                        resolution, sigma_x, sigma_y, rho
                    ),
                )

    else:

        st.sidebar.subheader("Accuracy sweep")
        st.sidebar.caption(
            "Scales the distribution, keeping its shape. Sizes are "
            r"$\sigma_{rms} = \sqrt{\mathrm{tr}(\Sigma) / 2}$, "
            "the overall spread in mm."
        )

        sweep_min = st.sidebar.number_input(
            r"Min $\sigma_{rms}$ (mm)", 1.0, 200.0, 1.0, 1.0,
            key="sweep_min", persist_state="session",
        )
        sweep_max = st.sidebar.number_input(
            r"Max $\sigma_{rms}$ (mm)", 1.0, 200.0, 100.0, 1.0,
            key="sweep_max", persist_state="session",
        )
        sweep_step = st.sidebar.number_input(
            "Step (mm)", 0.5, 100.0, 1.0, 0.5,
            key="sweep_step", persist_state="session",
        )

        if st.sidebar.button("Compute accuracy sweep", type="primary",
                             width="stretch"):
            sigmas = tuple(float(s) for s in np.arange(
                sweep_min, sweep_max + sweep_step / 2, sweep_step
            ))
            with st.spinner(f"Computing {len(sigmas)} distributions..."):
                st.session_state.sweep = dict(
                    params=(resolution, shape_key(sigma_x, sigma_y, rho)),
                    sigmas=sigmas,
                    aims=compute_sweep(
                        resolution, sigma_x, sigma_y, rho, sigmas
                    ),
                )


# Streamlit only reports its theme (st.context.theme) when the script
# reruns, and switching themes doesn't trigger a rerun. This component
# watches the page background in the browser and reports a change, which
# reruns the script so the board colors follow the theme.
THEME_WATCHER_JS = """
export default function (component) {
    const { data, setStateValue } = component;
    const app = document.querySelector('[data-testid="stApp"]') || document.body;

    // Dark if the app background is darker than mid-gray
    const isDark = () => {
        const m = getComputedStyle(app).backgroundColor.match(/[\\d.]+/g);
        if (!m) return null;
        const [r, g, b] = m.map(Number);
        return (0.299 * r + 0.587 * g + 0.114 * b) < 128;
    };

    let reported = data.dark;           // what Python last used

    const check = () => {
        const dark = isDark();
        if (dark !== null && dark !== reported) {
            reported = dark;
            setStateValue('dark', dark);
        }
    };

    // Theme changes swap the app's style classes; poll as a backstop
    const observer = new MutationObserver(check);
    observer.observe(document.documentElement, {
        attributes: true, subtree: true, attributeFilter: ['class', 'style'],
    });
    const timer = setInterval(check, 500);
    check();

    return () => { observer.disconnect(); clearInterval(timer); };
}
"""

theme_watcher = st.components.v2.component(
    "theme_watcher", js=THEME_WATCHER_JS
)

theme_state = theme_watcher(
    data={"dark": st.context.theme.type == "dark"},
    default={"dark": None},
    on_dark_change=lambda: None,
    key="theme_watcher",
)

clickboard = st.components.v2.component(
    "clickboard", js=CLICKBOARD_JS, css=CLICKBOARD_CSS
)

DARK = (
    theme_state.dark
    if theme_state.dark is not None
    else st.context.theme.type == "dark"
)


# --------------------------------------------------------------------------
# Main panel
# --------------------------------------------------------------------------

def show_distribution():
    st.subheader("Throw distribution")
    st.plotly_chart(
        distribution_figure(BOARD, distribution, dark=DARK),
        width="stretch", config=PLOT_CONFIG,
    )


if view == "Optimal aim":

    single = st.session_state.get("single")

    if single and single["params"] != (resolution, sigma_x, sigma_y, rho):
        st.info(
            "The distribution has changed since the last computation. "
            "The optimal-aim result below is stale; press "
            "Compute optimal aim to update it."
        )

    show_distribution()

    st.subheader("Optimal aim")

    if single is None:
        st.info("Press 'Compute optimal aim' in the sidebar.")
    else:
        score_map = single["score_map"]
        opt_x, opt_y, opt_score = score_map.optimal_aim

        m1, m2 = st.columns(2)
        m1.metric("Max expected score", f"{opt_score:.3f}")
        m2.metric("Optimal aim (mm)", f"({opt_x:.1f}, {opt_y:.1f})")

        st.plotly_chart(
            optimal_aim_figure(
                BOARD, single["distribution"], score_map, dark=DARK
            ),
            width="stretch", config=PLOT_CONFIG,
        )

elif view == FIT_VIEW:

    st.subheader("Record throws")
    st.caption(
        "Click the board where each dart landed. Click as many times as "
        "you like, then press Compute Gaussian fit in the sidebar. For a "
        "reliable fit, record 30 to 50 throws from the same aim point; "
        "fewer than about 20 gives a rough estimate."
    )

    clicked = clickboard(
        data={"svg": board_svg(BOARD, st.session_state.throws, dark=DARK)},
        on_click_change=lambda: None,
        key="clickboard",
    ).click

    # Trigger values are only present for the run right after the click
    if clicked and np.hypot(clicked["x"], clicked["y"]) <= board_limit(BOARD):
        st.session_state.throws = st.session_state.throws + [
            (round(clicked["x"], 1), round(clicked["y"], 1))
        ]
        st.rerun()

    throws = st.session_state.throws

    st.sidebar.header("Throws")
    st.sidebar.caption(f"{len(throws)} recorded. At least 3 are needed.")

    c1, c2 = st.sidebar.columns(2)
    c1.button("Undo last", on_click=undo_throw, disabled=not throws,
              width="stretch")
    c2.button("Clear all", on_click=clear_throws, disabled=not throws,
              width="stretch")

    if st.sidebar.button("Compute Gaussian fit", type="primary",
                         width="stretch", disabled=len(throws) < 3):
        try:
            mean, fitted = Gaussian2D.fit(throws)
            st.session_state.fit = dict(
                throws=tuple(throws), mean=mean, distribution=fitted,
            )
        except np.linalg.LinAlgError:
            st.session_state.pop("fit", None)
            st.sidebar.error(
                "The throws are in a straight line, so they don't define a "
                "2D distribution. Record some that are spread out."
            )

    fit = st.session_state.get("fit")

    st.sidebar.button(
        "Use fit as distribution", on_click=apply_fit, disabled=fit is None,
        width="stretch",
        help=(
            r"Set $\sigma_x$, $\sigma_y$ and $\rho$ on the other tabs to "
            "the fitted values."
        ),
    )

    st.subheader("Fitted distribution")

    if fit is None:
        st.info("Record at least 3 throws and press 'Compute Gaussian fit'.")
    else:
        if fit["throws"] != tuple(throws):
            st.info(
                "The throws have changed since the last fit. The result "
                "below is stale; press Compute Gaussian fit to update it."
            )

        fitted = fit["distribution"]
        mean = fit["mean"]
        sx, sy = np.sqrt(np.diag(fitted.cov))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Group center (mm)", f"({mean[0]:.1f}, {mean[1]:.1f})")
        m2.metric(r"$\sigma_x$ (mm)", f"{sx:.1f}")
        m3.metric(r"$\sigma_y$ (mm)", f"{sy:.1f}")
        m4.metric(
            r"Correlation $\rho$", f"{fitted.cov[0, 1] / (sx * sy):.2f}"
        )

        st.plotly_chart(
            fit_figure(
                BOARD, fit["throws"], mean, fitted, dark=DARK
            ),
            width="stretch", config=PLOT_CONFIG,
        )

else:

    sweep = st.session_state.get("sweep")

    if sweep and sweep["params"] != (
        resolution, shape_key(sigma_x, sigma_y, rho)
    ):
        st.info(
            "The distribution shape has changed since the last sweep. "
            "The result below is stale; press Compute accuracy sweep to "
            "update it."
        )

    show_distribution()

    st.subheader("Accuracy sweep")

    if sweep is None:
        st.info("Press 'Compute accuracy sweep' in the sidebar.")
    else:
        st.plotly_chart(
            sweep_figure(
                BOARD, sweep["sigmas"], sweep["aims"], dark=DARK
            ),
            width="stretch", config=PLOT_CONFIG,
        )

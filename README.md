# Darts Aim Analysis

An interactive dashboard for finding the aim point that maximizes your expected dart score, given how your throws are distributed. This repository was created as part of a blog post: [Where to Aim in Darts](https://erickeilty.com/blog/where-to-aim-in-darts/).

Your throws are modeled as a 2D Gaussian centered on the aim point. The app convolves that distribution with the dartboard's score map (via FFT), then reports the aim point with the highest expected score.

## AI Disclosure

AI was used in the writing of the code in this codebase. However, this was **not** one-shotted. Each component was designed by myself and the mathematical modeling is my own. AI was used as an implementation accelerator.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

This opens the dashboard in your browser. Streamlit runs a small local server behind the command, so there is nothing else to set up.

All distances are in millimeters.

## Plot Meshes

The script `plot_mesh.py` visualizes the meshes which are used to compute the expected score and optimal aim-points. Run it via

```bash
python plot_mesh.py
```

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard (controls only) |
| `style.css` | Styling for the top bar and the sliding tab highlight |
| `src/board.py` | `Dartboard`: geometry and the score at every point |
| `src/distribution.py` | `Gaussian2D`: throw-error model (covariance, kernel, contours, fit from points) |
| `src/clickboard.py` | SVG dartboard and the JavaScript for the click-to-record component |
| `src/expected_score.py` | `ExpectedScoreCalculator` and `ExpectedScoreMap`: convolution, optimal aim, interpolation |
| `src/plotting.py` | Plotly figures |
| `plot_mesh.py` | Visualize the aim-point mesh used by `ExpectedScoreCalculator` |
| `requirements.txt` | Python dependencies |

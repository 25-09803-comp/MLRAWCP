# The Linear Algebra Behind AI — Building Heating-Load Regression

Predict the heating load (kWh/m²) of a residential building from 8 design parameters using OLS on standardized features and on a PCA-reduced eigenbasis.

**▶ [Open the app and the full report](https://25-09803-comp.github.io/MLRAWCP/)**: try the model on any building,
then read every step (Parts A–H) as code, output and charts.

## Data
- UCI Machine Learning Repository, "Energy Efficiency" (Tsanas & Xifara, 2012). DOI: 10.24432/C51307. License: CC BY 4.0.
- `energy_efficiency.csv` = the 768 × 10 original sheet (X1–X8, Y1, Y2). Part A downloads it from UCI if the file is missing.
- Target: Y1 heating load. Y2 cooling load is excluded because it is a second simulation output.

## Run order
Run the notebooks in this order, in the same folder (variables are passed with `%store`):
A → B → C → D → E → F → G → H. Figures are saved to `figures/`.

## Other files
- `index.html` — the project web page (the link above), split into five tabs: Overview & Fit (draw-a-line fit, R², results),
  Interactive Lab (the predictor), PCA & Variance, When It Breaks (noise, outliers, extrapolation, non-linearity,
  collinearity, refitted in the browser) and Notebook & Math (Parts A–H). Each view has its own link (`#tab-lab`, `#tab-stress/nonlin`, …).
  Rebuild it with `python build_site.py` after re-running the notebooks or the script.
  The page has a light and a dark mode (it follows the visitor's system setting; the button in the menu bar
  switches). Dark mode uses dark copies of the charts in `figures/dark/`: re-draw them with
  `python build_site.py --dark-charts` (takes a minute or two) when the charts change.
- `Linear Regression Model.py` — the whole project (Parts A–I) as one script, with extra checks
  (ridge, bootstrap intervals, p ≫ n demo, leakage audit). It uses the same data file and split as the
  notebooks, so it reports the same numbers. Writes tables to `outputs/` and figures (`fig_*.png`) to `figures/`,
  then shows all its charts together in one window (set `SHOW_FIGURES = False` in the script to skip it).
- `figure_viewer.py` — that one-window chart viewer. Run it on its own (`python figure_viewer.py`) to browse
  every chart in `figures/`, notebooks and script together: pick a chart on the left or use the arrow keys;
  double-click a chart to open the full-size PNG.
- `use_model.py` — type in a new building's features and get both models' predictions, with every
  matrix step printed. Run the script above first; it saves `outputs/trained_model.json`.
- `chart_style.py` — the shared chart style (colours, fonts, bar and dot styling) used by the notebooks
  and the script. Keep it in this folder.

## Settings
- Split: 80/20, `numpy.random.default_rng(42)`, fixed in Part B before any fitting
  (first 614 shuffled rows = training, last 154 = test).
- μ, σ, covariance, eigenvectors and β are all learned on training rows only.
- Eigenvector signs are fixed (largest entry positive) so loadings and plots are the same on every computer.
- PCA k = smallest k with ≥ 95 % cumulative training variance.

## Requirements
See `requirements.txt` (Python ≥ 3.9).

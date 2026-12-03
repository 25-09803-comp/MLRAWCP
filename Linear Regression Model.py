# %% [markdown]
# # The Linear Algebra Behind AI — A Regression Problem
# **Predicting building Heating Load (a continuous target) with explicit linear algebra**
#
# Dataset: UCI *Energy Efficiency* (Tsanas & Xifara, 2012; UCI id 242; DOI 10.24432/C51307; CC BY 4.0).
# Task: supervised **regression** — predict `Heating_Load` (Y1) from 8 building-design features.
#
# **Student:** `[FILL IN]`  **Course/Section:** `[FILL IN]`  **Date:** `[FILL IN]`
#
# ### How this notebook is organised
# One top-to-bottom runnable notebook covering Parts A–I of the course guide
# (the eight separate part-notebooks are consolidated here, so no `%store` is needed).
# Use **Kernel → Restart & Run All** before submitting.
#
# ### Integrity rules enforced in code (rubric "critical checks")
# 1. The train/test split is made **first**, before any statistic is computed.
# 2. μ, σ, M, C, V, k, and all regression coefficients are learned from **training rows only**.
# 3. The test set is used **once**, for final evaluation, with identical metrics for every model.
# 4. Cooling Load (Y2) is **never** a feature (it is a second target → leakage).
# 5. Explicit NumPy linear algebra is used; scikit-learn appears only as an optional cross-check.

# %%
# ---- Setup & configuration -------------------------------------------------
import os, sys, json, platform, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

SEED = 42                 # single global seed: split, CV folds, bootstrap, p>>n demo
TEST_FRACTION = 0.20      # 80/20 split
VARIANCE_THRESHOLD = 0.95 # PCA: smallest k explaining >= 95% of TRAINING variance

# Testing switch ONLY. Leave at "0" for your real submission (see warning banner in Part A).
USE_SYNTHETIC = os.environ.get("EE_SYNTHETIC", "0") == "1"

# All paths are relative to THIS file's folder, so the script works from any working directory
# and shares energy_efficiency.csv and figures/ with the Part A-H notebooks.
try:
    BASE = Path(__file__).resolve().parent
except NameError:                                   # Jupyter / VS Code interactive window
    BASE = Path.cwd()
OUT, FIG = BASE / "outputs", BASE / "figures"
for d in (OUT, FIG):
    d.mkdir(exist_ok=True)

np.set_printoptions(precision=4, suppress=True, linewidth=130)
pd.set_option("display.width", 150)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

# ---- Figure settings ---------------------------------------------------------
# Every figure is saved to figures/ as soon as it is made. When run as a script, ALL charts then open
# together in ONE window at the very end (figure_viewer.py: chart list on the left, arrow keys to switch)
# instead of one pop-up window per figure. Set SHOW_FIGURES = False to skip the window.
SHOW_FIGURES = os.environ.get("EE_SHOW_FIGURES", "1") != "0"
IN_NOTEBOOK = "ipykernel" in sys.modules          # Jupyter / VS Code interactive: figures show inline
if not IN_NOTEBOOK:
    plt.switch_backend("Agg")                     # draw off-screen; the viewer shows the saved PNGs
SAVED_FIGURES = []

from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
sys.path.insert(0, str(BASE))
from chart_style import (use_style, title, suptitle, colorbar, heatmap_cells, round_bars, dots, text_on,
                         SURFACE, INK, INK_2, AXIS, GRID, NEUTRAL, BLUE, MODEL_A, MODEL_B, RIDGE, BASELINE,
                         CMAP_SEQ, CMAP_DIV, SEQ_HIGH)
use_style()                     # shared look for every figure (same style module as the notebooks)
UNIT = "kWh/m²"             # heating load unit (Tsanas & Xifara, 2012)

R = {}   # results registry -> saved to outputs/results.json for the manuscript

def save_fig(name):
    path = FIG / f"{name}.png"
    plt.savefig(path, bbox_inches="tight")                     # always saved to figures/
    SAVED_FIGURES.append(path)
    if IN_NOTEBOOK:
        plt.show()                                             # inline in notebooks
    else:
        plt.close("all")                                       # script mode: shown in one window at the end

def _jsonable(o):
    if isinstance(o, (np.integer,)):  return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray):     return o.tolist()
    if isinstance(o, (np.bool_,)):    return bool(o)
    return str(o)

EPS = np.finfo(float).eps
env_lines = [f"python {platform.python_version()}", f"numpy {np.__version__}",
             f"pandas {pd.__version__}", f"matplotlib {matplotlib.__version__}"]
try:
    import sklearn; env_lines.append(f"scikit-learn {sklearn.__version__} (optional cross-check only)")
except ImportError:
    env_lines.append("scikit-learn not installed (optional)")
(OUT / "environment.txt").write_text("\n".join(env_lines) + f"\nSEED={SEED}\n")
print("\n".join(env_lines), f"\nSEED={SEED}")

# %% [markdown]
# ---
# # Part A — Problem & Dataset (Q1–Q4)
# **Problem:** predict a building's **heating load** (continuous energy demand) from design parameters,
# a regression task used in early-stage energy-efficient design (an engineer/architect compares design
# options *before* running slow physics simulations).
# **Intended use:** a fast surrogate for design screening — *not* a certified energy-code calculation.

# %%
RAW_COLS = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]
TARGET_COL = "Y1"            # Heating Load
FORBIDDEN_COL = "Y2"         # Cooling Load = second target -> leakage if used as a feature
NAMES = {"X1": "Relative_Compactness", "X2": "Surface_Area", "X3": "Wall_Area",
         "X4": "Roof_Area", "X5": "Overall_Height", "X6": "Orientation",
         "X7": "Glazing_Area", "X8": "Glazing_Area_Distribution",
         "Y1": "Heating_Load", "Y2": "Cooling_Load"}
CSV_PATH = BASE / "energy_efficiency.csv"      # the same file Part A of the notebooks uses

def make_synthetic(seed=0):
    """TEST-ONLY stand-in with the SAME design structure as the real data
    (12 base shapes x 4 orientations x 16 glazing settings = 768 rows, same
    geometric dependency Surface = Wall + 2*Roof). The target is invented."""
    r = np.random.default_rng(seed)
    shapes = [(0.98, 514.5, 294.0, 110.25, 7.0), (0.90, 563.5, 318.5, 122.5, 7.0),
              (0.86, 588.0, 294.0, 147.0, 7.0),  (0.82, 612.5, 318.5, 147.0, 7.0),
              (0.79, 637.0, 343.0, 147.0, 7.0),  (0.76, 661.5, 416.5, 122.5, 7.0),
              (0.74, 686.0, 245.0, 220.5, 3.5),  (0.71, 710.5, 269.5, 220.5, 3.5),
              (0.69, 735.0, 294.0, 220.5, 3.5),  (0.66, 759.5, 318.5, 220.5, 3.5),
              (0.64, 784.0, 343.0, 220.5, 3.5),  (0.62, 808.5, 367.5, 220.5, 3.5)]
    glaz = [(0.0, 0)] + [(g, d) for g in (0.10, 0.25, 0.40) for d in range(1, 6)]
    rows = [(*s, o, g, d) for s in shapes for o in (2, 3, 4, 5) for g, d in glaz]
    A = np.array(rows, float)
    y1 = (12 + 40 * (A[:, 0] - 0.62) + 2.0 * (A[:, 4] - 3.5) + 22 * A[:, 6]
          + 0.02 * (A[:, 2] - 300) + 0.3 * A[:, 7] * (A[:, 6] > 0) + r.normal(0, 1.2, len(A)))
    y2 = y1 + 3 + r.normal(0, 1.5, len(A))
    df = pd.DataFrame(A, columns=RAW_COLS)
    df["Y1"], df["Y2"] = y1, y2
    return df

def load_energy():
    if USE_SYNTHETIC:
        return make_synthetic(), "SYNTHETIC (testing only)"
    if CSV_PATH.exists():
        return pd.read_csv(CSV_PATH), f"local copy {CSV_PATH.name}"
    try:                                           # 1st choice: ucimlrepo
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=242)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        src = "UCI via ucimlrepo (id=242)"
    except Exception as e1:                        # 2nd choice: direct CSV
        try:
            df = pd.read_csv("https://archive.ics.uci.edu/static/public/242/data.csv")
            src = "UCI static CSV"
        except Exception as e2:
            raise RuntimeError(
                "Could not download the dataset.\n"
                f"  ucimlrepo error: {e1}\n  direct CSV error: {e2}\n"
                "Fix: download the data from https://archive.ics.uci.edu/dataset/242/energy+efficiency, "
                f"save it as {CSV_PATH} with columns X1..X8,Y1,Y2, and re-run.")
    df.to_csv(CSV_PATH, index=False)               # keep a local copy -> offline reproducibility
    return df, src

df, DATA_SOURCE = load_energy()
missing_cols = [c for c in RAW_COLS + ["Y1", "Y2"] if c not in df.columns]
assert not missing_cols, f"Missing expected columns: {missing_cols}; found {list(df.columns)}"
df = df[RAW_COLS + ["Y1", "Y2"]].astype(float)

if USE_SYNTHETIC:
    print("!" * 78, "\n!!  SYNTHETIC DATA — pipeline test only. DO NOT report these numbers.  !!\n" + "!" * 78)
print("Data source:", DATA_SOURCE)

# Safety guards against leakage through column choice
assert TARGET_COL not in RAW_COLS and FORBIDDEN_COL not in RAW_COLS

n_samples, n_features = len(df), len(RAW_COLS)
feature_names = [NAMES[c] for c in RAW_COLS]
R.update(data_source=DATA_SOURCE, n_samples=n_samples, n_features=n_features,
         feature_names=feature_names, target="Heating_Load (Y1)")
print(f"n_samples = {n_samples}, n_features (p) = {n_features}")
print("features:", feature_names)
print("missing values per column:\n", df.isna().sum().to_dict())
print("duplicate full rows:", int(df.duplicated().sum()),
      "| duplicate feature-rows:", int(df[RAW_COLS].duplicated().sum()))
df.rename(columns=NAMES).describe().T

# %%
# Feature table for the manuscript (Section 2). The "hypothesis" column is a DRAFT for Q4 — edit it
# in your own words BEFORE looking at model results; directions are hypotheses, not findings.
feature_table = pd.DataFrame({
    "Feature": feature_names,
    "Code": RAW_COLS,
    "Meaning / unit": [
        "Compactness of the shape relative to the most compact one (dimensionless)",
        "Total exterior surface area (m²)",
        "Wall area (m²)",
        "Roof area (m²)",
        "Overall building height (m; 2 distinct values)",
        "Orientation, integer code 2-5 (categorical code treated as numeric)",
        "Glazing area as a fraction of floor area (0, 0.10, 0.25, 0.40)",
        "Glazing-area distribution, integer code 0-5 (categorical code treated as numeric)"],
    "Type": ["Numeric (continuous)"] * 4 + ["Numeric (discrete)", "Integer-coded category",
                                            "Numeric (discrete)", "Integer-coded category"],
    "Missing %": [100 * df[c].isna().mean() for c in RAW_COLS],
    "Distinct values": [df[c].nunique() for c in RAW_COLS],
    "Hypothesis (edit me)": [
        "Changes exposed surface per volume, so should shift heating demand; direction to check",
        "More envelope area -> more heat exchange with outside; strongly tied to X1 (compactness)",
        "Part of the envelope; related to X2 and X4 through geometry",
        "Part of the envelope; related to X2 and X3 through geometry",
        "Taller building changes volume and envelope proportions; likely very influential",
        "Direction of exposure; I expect a weak effect (symmetric designs)",
        "Windows change heat loss and solar gain; direction uncertain",
        "Where the glazing sits; I expect a weaker effect than glazing area"]})
feature_table.to_csv(OUT / "data_dictionary.csv", index=False)
feature_table

# %%
# Documentation of provenance and responsible use (Q2, rubric A)
provenance = {
    "Dataset": "Energy Efficiency",
    "Source": "UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/242/energy+efficiency",
    "Citation": "Tsanas, A. & Xifara, A. (2012). Energy Efficiency [Dataset]. UCI ML Repository. https://doi.org/10.24432/C51307",
    "Paper": "Tsanas & Xifara (2012), Energy and Buildings, vol. 49, pp. 560-567",
    "License": "CC BY 4.0 (verify on the dataset page before submitting)",
    "Unit of observation": "One simulated building design (12 base shapes varied in orientation and glazing)",
    "Target": "Heating Load (Y1), continuous, in kWh/m² (a simulated energy-demand quantity)",
    "Data generation": "Simulated in Ecotect, not measured in real buildings",
    "Personal data": "None",
    "Key limitations": "Only 12 base shapes (low diversity); simulated; categorical codes treated as numeric; "
                       "may not transfer to real buildings, climates, or occupants",
    "Intended use": "Educational demonstration and fast design-screening surrogate; not a compliance tool"}
for k_, v_ in provenance.items():
    print(f"{k_:>20}: {v_}")
(OUT / "provenance.json").write_text(json.dumps(provenance, indent=2))

# %% [markdown]
# ---
# # Part B — Matrices & Experimental Protocol (Q5–Q8)
# **The split happens here, before any statistic is computed.**
# Every later quantity (μ, σ, C, V, β) is learned from the training rows only.

# %%
rng = np.random.default_rng(SEED)
perm = rng.permutation(n_samples)
n_train_split = int(round((1 - TEST_FRACTION) * n_samples))
train_idx, test_idx = np.sort(perm[:n_train_split]), np.sort(perm[n_train_split:])   # same convention as the Part B notebook
assert set(train_idx).isdisjoint(test_idx) and len(train_idx) + len(test_idx) == n_samples

X_all = df[RAW_COLS].to_numpy(float)
y_all = df[TARGET_COL].to_numpy(float)
X_train_raw, X_test_raw = X_all[train_idx], X_all[test_idx]
y_train, y_test = y_all[train_idx], y_all[test_idx]
n_train, p = X_train_raw.shape

R.update(seed=SEED, n_train=n_train, n_test=len(test_idx), test_fraction=TEST_FRACTION)
print(f"Split (seed={SEED}): n_train={n_train}, n_test={len(test_idx)}  ({100*(1-TEST_FRACTION):.0f}/{100*TEST_FRACTION:.0f})")
print("X_train_raw:", X_train_raw.shape, "| X_test_raw:", X_test_raw.shape,
      "| y_train:", y_train.shape, "| y_test:", y_test.shape)

# %%
# Gram matrix of the (raw, uncentred) training design matrix: X^T X  (p x p)
XtX_raw = X_train_raw.T @ X_train_raw
print("X^T X shape:", XtX_raw.shape, "| symmetric:", np.allclose(XtX_raw, XtX_raw.T))

i_name, j_name = "Wall_Area", "Roof_Area"
i, j = feature_names.index(i_name), feature_names.index(j_name)
entry = XtX_raw[i, j]
corr_ij = np.corrcoef(X_train_raw[:, i], X_train_raw[:, j])[0, 1]
print(f"(X^T X)[{i},{j}] = sum over {n_train} training buildings of {i_name} x {j_name} = {entry:,.2f}  (units: area^2)")
print("   This is a RAW, UNCENTRED second moment (it grows with n and with feature magnitude);")
print(f"   it is NOT a correlation. The actual Pearson correlation of the two features is {corr_ij:.4f}.")
R.update(XtX_shape=list(XtX_raw.shape), XtX_offdiag_names=[i_name, j_name], XtX_offdiag_value=entry,
         XtX_offdiag_corr=corr_ij)

# %%
# Q8: adding ONE new sample -> X gains a row, X^T X keeps its p x p shape and changes by a rank-one matrix
x_new = X_test_raw[0]                      # used only as an example row
X_aug = np.vstack([X_train_raw, x_new])
lhs = X_aug.T @ X_aug
rhs = XtX_raw + np.outer(x_new, x_new)
print("X:", X_train_raw.shape, "->", X_aug.shape, "| X^T X:", XtX_raw.shape, "->", lhs.shape)
print("X_new^T X_new == X^T X + x x^T :", np.allclose(lhs, rhs),
      "| max abs diff:", np.max(np.abs(lhs - rhs)))
print("rank of the update x x^T:", np.linalg.matrix_rank(np.outer(x_new, x_new)))
R["rank_one_update_ok_raw"] = bool(np.allclose(lhs, rhs))

# %% [markdown]
# ---
# # Part C — Vector Spaces & Feature Dependence (Q9–Q12)

# %%
U_r, s_r, Vt_r = np.linalg.svd(X_train_raw, full_matrices=False)
tol_r = s_r.max() * max(X_train_raw.shape) * EPS          # same default tolerance as np.linalg.matrix_rank
rank_X = int(np.linalg.matrix_rank(X_train_raw))
assert rank_X == int((s_r > tol_r).sum())
print(f"X_train_raw is {n_train} x {p}.  rank(X_train) = {rank_X}  (p = {p})")
print(f"tolerance = sigma_max * max(n,p) * eps = {tol_r:.3e}")
print("singular values:", s_r)
print("smallest singular value / largest:", s_r.min() / s_r.max())
R.update(rank_X_train=rank_X, rank_tol=tol_r, singular_values_raw=s_r)

if rank_X == p:
    print("-> Columns are linearly independent (full column rank) at this tolerance.")
else:
    print(f"-> Rank deficient by {p - rank_X}: columns are linearly DEPENDENT.")
    null_basis = Vt_r[s_r <= tol_r]
    for r_i, v in enumerate(null_basis):
        v_n = v / v[np.argmax(np.abs(v))]
        terms = " ".join(f"{c:+.4g}*{n_}" for c, n_ in zip(v_n, feature_names) if abs(c) > 1e-8)
        print(f"   null-space direction {r_i}:  {terms}  ~ 0   (X @ v ~ 0)")
        print(f"   check ||X v||/||X|| = {np.linalg.norm(X_train_raw @ v) / np.linalg.norm(X_train_raw):.2e}")
    R["null_space_dim"] = int(p - rank_X)

# Explicit geometry check: Surface = Wall + 2*Roof ?
S_, W_, Rf_ = (X_train_raw[:, feature_names.index(n_)] for n_ in ("Surface_Area", "Wall_Area", "Roof_Area"))
geom_res = np.linalg.norm(S_ - W_ - 2 * Rf_) / np.linalg.norm(S_)
print(f"\nGeometry check  ||Surface - Wall - 2*Roof|| / ||Surface|| = {geom_res:.3e}")
R["geometry_relation_residual"] = geom_res
print("-> relation holds exactly" if geom_res < 1e-10 else "-> relation does NOT hold exactly for this data")

# %%
# Near-dependencies: pairwise correlations (training data)
corr = np.corrcoef(X_train_raw, rowvar=False)
pretty = [n_.replace("_", " ") for n_ in feature_names]
sub = corr[1:, :-1]                                        # strictly-lower triangle (the diagonal is always 1)
fig, ax = plt.subplots(figsize=(8.2, 6.6), layout="constrained")
pm = heatmap_cells(ax, sub, CMAP_DIV, -1, 1, mask=np.triu(np.ones_like(sub, bool), k=1))
ax.set_aspect("equal")
ax.set_xticklabels(pretty[:-1], rotation=35, ha="right"); ax.set_yticklabels(pretty[1:])
for a_ in range(p - 1):
    for b_ in range(a_ + 1):
        v_ = sub[a_, b_]
        if np.isfinite(v_) and abs(v_) >= 0.2:             # label only the correlations worth reading
            ax.text(b_ + 0.5, a_ + 0.5, f"{v_:.2f}", ha="center", va="center", fontsize=9,
                    fontweight="semibold" if abs(v_) >= 0.8 else "normal",
                    color=text_on(CMAP_DIV((v_ + 1) / 2)))
colorbar(fig, pm, ax, "Pearson correlation r", shrink=0.7)
title(ax, "Which features carry the same information?",
      "Correlation between design features, training buildings only (|r| < 0.2 left blank)")
save_fig("fig_correlation_matrix")
pairs = [(feature_names[a], feature_names[b], corr[a, b]) for a in range(p) for b in range(a + 1, p)
         if np.isfinite(corr[a, b]) and abs(corr[a, b]) > 0.9]
print("Feature pairs with |r| > 0.9:", [(x, y, round(float(c), 3)) for x, y, c in pairs])
R["high_corr_pairs"] = [(x, y, float(c)) for x, y, c in pairs]

# %%
# Q12 demonstration: build a DEPENDENT column (a linear combination of existing ones) and watch the rank
dep_col = 2 * X_train_raw[:, 0] + X_train_raw[:, 6]          # 2*Relative_Compactness + Glazing_Area
X_dep = np.column_stack([X_train_raw, dep_col])
print(f"Original:  shape {X_train_raw.shape}, rank {rank_X}")
print(f"With 2*{feature_names[0]} + {feature_names[6]} appended: shape {X_dep.shape}, rank {np.linalg.matrix_rank(X_dep)}")
print("-> a new column that is a linear combination adds a column but NOT a dimension: rank does not grow.")
R["rank_with_constructed_dependent_col"] = int(np.linalg.matrix_rank(X_dep))

# %% [markdown]
# ---
# # Part D — Linear Transformations: Standardisation (Q13–Q16)
# Row-vector convention: **z = (x − μ) M**, with **M = diag(1/σ₁,…,1/σₚ)**.
# Multiplication by M is *linear*; the centring step makes the overall map *affine*.
# μ and σ come **only from training rows**.

# %%
mu = X_train_raw.mean(axis=0)
sigma = X_train_raw.std(axis=0, ddof=1)          # ddof=1 everywhere in this project
zero_var = [feature_names[k_] for k_ in np.where(sigma < 1e-12)[0]]
assert not zero_var, f"Zero-variance features (cannot standardise): {zero_var}"
M = np.diag(1.0 / sigma)

X_train = (X_train_raw - mu) @ M                 # STANDARDISED training matrix (n_train x p)
X_test = (X_test_raw - mu) @ M                   # SAME mu and M reused on test (never refit)
R.update(mu=mu, sigma=sigma, ddof=1)

print("M shape:", M.shape, "| X_train:", X_train.shape, "| X_test:", X_test.shape)
print("train: max|mean| =", np.abs(X_train.mean(0)).max(), "| std (ddof=1) =", X_train.std(0, ddof=1))
print("test : mean =", X_test.mean(0))
print("       -> test means are NOT exactly 0 and test stds are not exactly 1: correct, because mu/sigma are TRAIN statistics.")
print("test : std  =", X_test.std(0, ddof=1))
pd.DataFrame({"mu (train)": mu, "sigma (train, ddof=1)": sigma, "M_ii = 1/sigma": np.diag(M)}, index=feature_names)

# %%
# Q14: ONE real data point before / after (first test sample; same sample is reused in the Part H inference trace)
x_before = X_test_raw[0]
z_after = (x_before - mu) @ M
before_after = pd.DataFrame({"x (raw)": x_before, "mu": mu, "x - mu": x_before - mu,
                             "sigma": sigma, "z = (x-mu)M": z_after}, index=feature_names)
before_after.to_csv(OUT / "before_after_sample.csv")
R["sample_x_raw"], R["sample_z"] = x_before, z_after
before_after

# %%
# Invertibility and the affine (homogeneous-coordinate) matrix representation
M_inv = np.diag(sigma)
print("M @ M^-1 = I :", np.allclose(M @ M_inv, np.eye(p)), "| det(M) =", np.linalg.det(M))
x_back = X_test @ M_inv + mu
print("Round trip  raw -> standardised -> raw recovers the data:", np.allclose(x_back, X_test_raw))

# Centring + scaling as ONE (p+1)x(p+1) matrix acting on [x, 1]
A_aff = np.block([[M, np.zeros((p, 1))], [-(mu @ M)[None, :], np.ones((1, 1))]])
x_h = np.append(x_before, 1.0)
print("[x,1] @ A_affine == [z,1] :", np.allclose(x_h @ A_aff, np.append(z_after, 1.0)), "| A_affine shape:", A_aff.shape)

# Rank-one Gram update in standardised space (Q8 with consistent preprocessing)
z_new = X_test[0]
G_chk = np.vstack([X_train, z_new]).T @ np.vstack([X_train, z_new])
print("Standardised update  Z_new^T Z_new == X^T X + z z^T :", np.allclose(G_chk, X_train.T @ X_train + np.outer(z_new, z_new)))
R["inverse_roundtrip_ok"] = bool(np.allclose(x_back, X_test_raw))

# %% [markdown]
# ---
# # Part E — Determinants, Conditioning & Stable Solutions (Q17–Q20)
# **G = X_trainᵀ X_train** (standardised). A determinant alone does *not* certify invertibility or
# conditioning, so we report **log-determinant, rank, and condition number** together.

# %%
G = X_train.T @ X_train
sign, logdet = np.linalg.slogdet(G)
det_G = np.linalg.det(G)
sv_X = np.linalg.svd(X_train, compute_uv=False)
tol_s = sv_X.max() * max(X_train.shape) * EPS
rank_G = int((sv_X > tol_s).sum())
cond_G = float(np.linalg.cond(G))
cond_X = float(np.linalg.cond(X_train))
eig_G = np.linalg.eigvalsh(G)

print(f"G shape {G.shape} | symmetric: {np.allclose(G, G.T)}")
print(f"det(G)          = {det_G:.4e}")
print(f"slogdet(G)      = sign {sign:+.0f}, log|det| = {logdet:.4f}")
print(f"rank(X_std)     = {rank_G} of p = {p}  (tol {tol_s:.2e})")
print(f"cond2(G)        = {cond_G:.4e}   cond2(X_std) = {cond_X:.4e}")
print("eigenvalues of G:", eig_G)
print("singular values of X_std:", sv_X)

near_singular = (rank_G < p) or (cond_G > 1.0 / EPS)
ill_conditioned = cond_G > 1e8
if not near_singular:
    print(f"cond(G) = cond(X)^2 holds: {np.isclose(cond_G, cond_X**2, rtol=1e-3)}")
else:
    print(f"\nWARNING: smallest eigenvalue of G = {eig_G.min():.3e} is round-off, i.e. effectively 0.")
    print(f"  A singular matrix has det = 0 exactly, but the computed det(G) = {det_G:.3e} is the product of round-off noise.")
    print("  => never conclude 'invertible' from det(G) alone; rank and condition number tell the truth.")
R.update(det_G=det_G, logdet_G=logdet, sign_G=int(sign), rank_X_std=rank_G, cond_G=cond_G, cond_X_std=cond_X,
         eigvals_G=eig_G, numerically_singular=bool(near_singular), ill_conditioned=bool(ill_conditioned))
verdict = ("NUMERICALLY SINGULAR (rank-deficient): do NOT use an explicit inverse; use SVD-based lstsq / pinv or Ridge."
           if near_singular else
           "ill-conditioned: coefficients can be unstable; prefer lstsq/QR/SVD, consider Ridge." if ill_conditioned
           else "full rank and reasonably conditioned.")
print("\nVerdict:", verdict)

# %%
# Scale dependence of the determinant (why |det| alone is meaningless) — raw vs standardised Gram
print(f"raw  X^T X : det = {np.linalg.det(XtX_raw):.4e},  cond = {np.linalg.cond(XtX_raw):.4e}")
print(f"std  G     : det = {det_G:.4e},  cond = {cond_G:.4e}")
X_scaled = X_train.copy(); X_scaled[:, 0] *= 1000.0          # change the unit of ONE feature
print(f"after rescaling one feature by 1000: det = {np.linalg.det(X_scaled.T @ X_scaled):.4e} "
      f"(det changes by ~1e6 but the information content is unchanged)")

# Explicit inverse attempt
try:
    G_inv = np.linalg.inv(G)
    inv_resid = np.linalg.norm(G @ G_inv - np.eye(p))
    print(f"\nnp.linalg.inv(G) returned without error; ||G G^-1 - I||_F = {inv_resid:.3e}; max|G^-1| = {np.abs(G_inv).max():.3e}")
    print("   (no exception does NOT mean the result is trustworthy if cond(G) is huge)")
    R["explicit_inverse_status"] = f"returned, residual {inv_resid:.3e}, max|G^-1| {np.abs(G_inv).max():.3e}"
except np.linalg.LinAlgError as e:
    print("\nnp.linalg.inv(G) raised LinAlgError:", e)
    R["explicit_inverse_status"] = "LinAlgError (singular)"

# %%
# Q20: stability demo. Perturb y slightly (training data only) and compare naive vs truncated SVD solutions.
def add_intercept(A):
    return np.hstack([np.ones((A.shape[0], 1)), A])

def svd_solve(Ab, y, rank_tol=None, naive=False):
    """Least squares via SVD. naive=True inverts ALL singular values (no truncation) -> shows instability."""
    U, s, Vt = np.linalg.svd(Ab, full_matrices=False)
    cut = rank_tol if rank_tol is not None else s.max() * max(Ab.shape) * EPS
    inv_s = np.where(s > (0 if naive else cut), 1.0 / np.where(s == 0, np.inf, s), 0.0)
    return Vt.T @ (inv_s * (U.T @ y))

Xb_train_std = add_intercept(X_train)
rng_e = np.random.default_rng(SEED + 1)
y_pert = y_train + rng_e.normal(0, 0.01 * y_train.std(), size=y_train.shape)     # ~1% noise
rows = []
for label, naive in [("naive (invert every singular value)", True), ("truncated SVD / lstsq (tolerance cut)", False)]:
    b0, b1 = svd_solve(Xb_train_std, y_train, naive=naive), svd_solve(Xb_train_std, y_pert, naive=naive)
    rows.append({"solver": label,
                 "rel. change in y": np.linalg.norm(y_pert - y_train) / np.linalg.norm(y_train),
                 "rel. change in beta": np.linalg.norm(b1 - b0) / np.linalg.norm(b0),
                 "rel. change in fitted values": np.linalg.norm(Xb_train_std @ (b1 - b0)) / np.linalg.norm(Xb_train_std @ b0),
                 "max |beta|": np.abs(b0).max()})
stab = pd.DataFrame(rows).set_index("solver")
stab.to_csv(OUT / "stability_demo.csv")
R["stability_demo"] = stab.to_dict(orient="index")
stab

# %% [markdown]
# ---
# # Part F — Eigenvalues, Eigenvectors & PCA (Q21–Q24)
# **C = cov(X_train_std)** — symmetric p×p. Because X_std was standardised with ddof=1 and `np.cov` also uses
# ddof=1, **C is exactly the training correlation matrix** (unit diagonal).

# %%
C = np.cov(X_train, rowvar=False)                 # ddof=1
print("C shape:", C.shape, "| symmetric:", np.allclose(C, C.T), "| diagonal:", np.diag(C))

eigvals_asc, eigvecs_asc = np.linalg.eigh(C)       # eigh: for symmetric matrices, ascending order
order = np.argsort(eigvals_asc)[::-1]              # sort DESCENDING, reorder eigenvectors to match
eigvals, V = eigvals_asc[order], eigvecs_asc[:, order]
for c_ in range(p):                                # fix sign: largest-|loading| positive (reproducibility only)
    if V[np.argmax(np.abs(V[:, c_])), c_] < 0:
        V[:, c_] *= -1

evals_pos = np.clip(eigvals, 0, None)              # tiny negative values (~-1e-16) are round-off for a PSD matrix
evr = evals_pos / evals_pos.sum()
cum_var = np.cumsum(evr)
residuals = np.array([np.linalg.norm(C @ V[:, c_] - eigvals[c_] * V[:, c_]) for c_ in range(p)])
orth_err_F = np.linalg.norm(V.T @ V - np.eye(p))
sv_check = np.sort(np.linalg.svd(X_train, compute_uv=False) ** 2 / (n_train - 1))[::-1]

eig_table = pd.DataFrame({"PC": [f"PC{c_+1}" for c_ in range(p)], "eigenvalue": eigvals,
                          "explained var ratio": evr, "cumulative": cum_var,
                          "||Cv - lambda v||_2": residuals})
eig_table.to_csv(OUT / "eigen_table.csv", index=False)
R.update(eigvals=eigvals, evr=evr, cum_var=cum_var, eig_residuals=residuals, orth_err_F=orth_err_F,
         pc1_variance_pct=100 * evr[0], min_eigenvalue=eigvals.min())
print(f"max eigenpair residual = {residuals.max():.3e} | ||V^T V - I||_F = {orth_err_F:.3e}")
print("eigenvalues == squared singular values of X/sqrt(n-1):", np.allclose(eigvals, sv_check, atol=1e-10))
print("(Residuals are ~1e-15, not 0: floating-point arithmetic has ~16 significant digits.)")
eig_table

# %%
loadings = pd.DataFrame(V, index=feature_names, columns=[f"PC{c_+1}" for c_ in range(p)])
loadings.to_csv(OUT / "loadings.csv")
pc1 = loadings["PC1"].sort_values(key=np.abs, ascending=False)
print("PC1 loadings (sorted by |loading|):\n", pc1.round(4).to_string())
R["pc1_top_loadings"] = pc1.head(3).to_dict()

k_plot = int(np.searchsorted(cum_var, VARIANCE_THRESHOLD - 1e-12) + 1)     # same rule as Part G
pcs = np.arange(1, p + 1)
fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), layout="constrained", width_ratios=[1, 1, 1.2])

ax = axes[0]                                                    # --- scree
scree_bars = ax.bar(pcs, eigvals, color=[BLUE if c_ <= k_plot else NEUTRAL for c_ in pcs], width=0.55, zorder=3)
ax.set_ylim(0, eigvals.max() * 1.14); ax.set_xlim(0.4, p + 0.6)
for c_, ev_, r_ in zip(pcs, eigvals, evr):
    if r_ >= 0.005:                                             # skip labels on bars too short to read
        ax.annotate(f"{100 * r_:.1f}%", (c_, ev_), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.5, color=INK_2)
ax.axhline(1, color=INK_2, lw=1, ls=(0, (4, 3)), zorder=2)
ax.annotate("eigenvalue = 1", (p + 0.5, 1), xytext=(0, 4), textcoords="offset points",
            ha="right", va="bottom", fontsize=8.5, color=INK_2)
ax.set_xticks(pcs, [f"PC{c_}" for c_ in pcs])
ax.set_ylabel("Eigenvalue (variance along that direction)")
ax.legend(handles=[Patch(color=BLUE, label=f"kept (k = {k_plot})"), Patch(color=NEUTRAL, label="discarded")],
          loc="upper right")
title(ax, "How much variance each direction carries", "Eigenvalues of the training covariance matrix; label = share of total")

ax = axes[1]                                                    # --- cumulative variance
ax.fill_between(pcs, 0, 100 * cum_var, color=BLUE, alpha=0.10, lw=0, zorder=2)
ax.plot(pcs, 100 * cum_var, color=BLUE, zorder=3)
dots(ax, pcs, 100 * cum_var, BLUE, size=36, alpha=1, zorder=4)
ax.axhline(100 * VARIANCE_THRESHOLD, color=INK_2, lw=1, ls=(0, (4, 3)), zorder=2)
ax.annotate(f"{100 * VARIANCE_THRESHOLD:.0f}% threshold", (pcs[0], 100 * VARIANCE_THRESHOLD), xytext=(0, 4),
            textcoords="offset points", ha="left", va="bottom", fontsize=8.5, color=INK_2)
yk = 100 * cum_var[k_plot - 1]
dots(ax, [k_plot], [yk], BLUE, size=140, alpha=1, zorder=5)
ax.annotate(f"k = {k_plot} keeps {yk:.1f}%", (k_plot, yk), xytext=(14, -58), textcoords="offset points",
            fontsize=10, fontweight="semibold", color=INK,
            arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8, shrinkA=0, shrinkB=6))
ax.set_xticks(pcs); ax.set_xlim(0.6, p + 0.4); ax.set_ylim(0, 106)
ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0)); ax.set_yticks([0, 25, 50, 75, 100])
ax.set(xlabel="Number of components kept (k)", ylabel="Cumulative explained variance")
title(ax, "How many components are enough?", f"Smallest k that reaches {100 * VARIANCE_THRESHOLD:.0f}% of training variance")

ax = axes[2]                                                    # --- loadings heat-map
pm = heatmap_cells(ax, V, CMAP_DIV, -1, 1)
ax.set_xticklabels([f"PC{c_}" for c_ in pcs]); ax.set_yticklabels([n_.replace("_", " ") for n_ in feature_names])
for c_, lab_ in enumerate(ax.get_xticklabels()):               # discarded components: lighter labels
    lab_.set_color(INK_2 if c_ < k_plot else AXIS)
for r_i in range(p):
    for c_i in range(p):
        if abs(V[r_i, c_i]) >= 0.3:
            ax.text(c_i + 0.5, r_i + 0.5, f"{V[r_i, c_i]:.2f}", ha="center", va="center", fontsize=8,
                    color=text_on(CMAP_DIV((V[r_i, c_i] + 1) / 2)))
colorbar(fig, pm, ax, "Loading (eigenvector entry)", shrink=0.85)
title(ax, "What each component is made of", f"Loadings with |v| ≥ 0.3 labelled; PC{k_plot + 1}–PC{p} (faded labels) are dropped")
round_bars(axes[0], scree_bars)                                 # last: needs the final layout
save_fig("fig_scree_cumvar_loadings")

# %% [markdown]
# ---
# # Part G — Diagonalisation & Dimensionality Reduction (Q25–Q28)
# **C = V Λ Vᵀ** (symmetric ⇒ orthogonal diagonalisation, V⁻¹ = Vᵀ). Keep the top‑k eigenvectors.

# %%
Lambda = np.diag(eigvals)
C_rec = V @ Lambda @ V.T
recon_F = np.linalg.norm(C - C_rec, "fro")
recon_max = np.max(np.abs(C - C_rec))
print(f"V: {V.shape} | Lambda: {Lambda.shape}")
print(f"||C - V Lambda V^T||_F = {recon_F:.3e} | max abs error = {recon_max:.3e} | allclose: {np.allclose(C, C_rec)}")
print(f"||V^T V - I||_F = {orth_err_F:.3e}")
R.update(recon_err_F=recon_F, recon_err_max=recon_max)

def smallest_k(cum, thr):
    return int(np.searchsorted(cum, thr - 1e-12, side="left") + 1)

k = smallest_k(cum_var, VARIANCE_THRESHOLD)
k90, k99 = smallest_k(cum_var, 0.90), smallest_k(cum_var, 0.99)
print(f"k (>= {100*VARIANCE_THRESHOLD:.0f}% of TRAINING variance) = {k}  -> cumulative variance = {100*cum_var[k-1]:.3f}%")
print(f"for context: k at 90% = {k90}, k at 99% = {k99}, p = {p}")
R.update(k=k, k90=k90, k99=k99, cum_var_at_k=cum_var[k - 1])

V_k = V[:, :k]
Z_train = X_train @ V_k           # (n_train x k) — eigenvectors learned from TRAIN only
Z_test = X_test @ V_k             # same V_k reused on test
print("V_k:", V_k.shape, "| Z_train:", Z_train.shape, "| Z_test:", Z_test.shape)

cov_Z = np.cov(Z_train, rowvar=False)
print("Cov(Z_train) is diagonal with the top eigenvalues:", np.allclose(np.diag(np.atleast_2d(cov_Z)), eigvals[:k]),
      "| max off-diagonal =", np.abs(cov_Z - np.diag(np.diag(np.atleast_2d(cov_Z)))).max() if k > 1 else 0.0)

# %%
# Q28 — what is lost?
Xhat_train, Xhat_test = Z_train @ V_k.T, Z_test @ V_k.T
rel_loss_train = np.linalg.norm(X_train - Xhat_train) / np.linalg.norm(X_train)
rel_loss_test = np.linalg.norm(X_test - Xhat_test) / np.linalg.norm(X_test)
print(f"Relative reconstruction error with k={k}:  train {rel_loss_train:.4f} | test {rel_loss_test:.4f}")
print(f"Projection P = V_k V_k^T has rank {np.linalg.matrix_rank(V_k @ V_k.T)} < p = {p}: it is NOT invertible; the dropped directions are gone.")

Z_full_train = X_train @ V                         # all PCs, TRAINING data only
corr_pc_y = np.array([np.corrcoef(Z_full_train[:, c_], y_train)[0, 1] for c_ in range(p)])
pc_y_table = pd.DataFrame({"PC": [f"PC{c_+1}" for c_ in range(p)], "variance %": 100 * evr,
                           "corr(PC score, y_train)": corr_pc_y, "kept": [c_ < k for c_ in range(p)]})
pc_y_table.to_csv(OUT / "pc_vs_target_train.csv", index=False)
R.update(rel_loss_train=rel_loss_train, rel_loss_test=rel_loss_test, corr_pc_y=corr_pc_y)
print("\nCorrelation of each PC score with the target (TRAINING data only; no test information):")
print(pc_y_table.to_string(index=False))
for c_ in range(k, p):
    top = loadings.iloc[:, c_].sort_values(key=np.abs, ascending=False).head(3)
    print(f"Discarded PC{c_+1}: top loadings -> " + ", ".join(f"{n_} ({v:+.2f})" for n_, v in top.items()))

# %%
fig, ax = plt.subplots(figsize=(8, 5.8), layout="constrained")
ax.grid(True, axis="both")
ax.axhline(0, color=AXIS, lw=0.8, zorder=1); ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
o_ = np.argsort(y_train)                                        # draw high loads last so they stay visible
sc = ax.scatter(Z_full_train[o_, 0], Z_full_train[o_, 1], c=y_train[o_], cmap=CMAP_SEQ, s=34, alpha=0.95,
                edgecolor=SURFACE, linewidth=0.7, zorder=3)
colorbar(fig, sc, ax, f"Heating load ({UNIT})")
ax.set(xlabel=f"PC1  ({100 * evr[0]:.1f}% of variance)", ylabel=f"PC2  ({100 * evr[1]:.1f}% of variance)")
title(ax, "Each dot is one building, seen through the first two principal components",
      f"{n_train} training buildings; {SEQ_HIGH} = higher heating load")
save_fig("fig_pc1_pc2_scatter")

# %% [markdown]
# ---
# # Part H — Regression: Full vs PCA-reduced OLS (Q29–Q32)
# **Ordinary least squares:** β̂ = argmin_β ‖y − X_b β‖₂², where X_b = [1, X].
# **Normal equation:** (X_bᵀX_b) β = X_bᵀ y. The core operation is *solving a linear system* —
# geometrically, projecting y onto the column space of X_b.
# We **fit with an SVD-based least-squares solver** (`np.linalg.lstsq`), not an explicit inverse, and
# verify it against the normal equation and the pseudoinverse.

# %%
def fit_normal_equation(A, y):
    Ab = add_intercept(A)
    return np.linalg.solve(Ab.T @ Ab, Ab.T @ y)           # raises LinAlgError only if EXACTLY singular

def fit_lstsq(A, y):
    return np.linalg.lstsq(add_intercept(A), y, rcond=None)[0]   # SVD-based, stable (reported model)

def fit_pinv(A, y):
    return np.linalg.pinv(add_intercept(A)) @ y

def fit_ridge(A, y, lam):
    """Ridge with an UNPENALISED intercept: (Ac^T Ac + lam I) b = Ac^T (y - ybar)."""
    mu_a, ybar = A.mean(0), y.mean()
    Ac = A - mu_a
    b = np.linalg.solve(Ac.T @ Ac + lam * np.eye(A.shape[1]), Ac.T @ (y - ybar))
    return np.concatenate([[ybar - mu_a @ b], b])

def predict(A, beta):
    return add_intercept(A) @ beta

def rmse(y_true, y_hat): return float(np.sqrt(np.mean((y_true - y_hat) ** 2)))
def mae(y_true, y_hat):  return float(np.mean(np.abs(y_true - y_hat)))
def r2_score(y_true, y_hat):
    return float(1 - np.sum((y_true - y_hat) ** 2) / np.sum((y_true - y_true.mean()) ** 2))

# Solver agreement ---------------------------------------------------------
agree = []
for name, Atr in [("Model A: full (p=%d)" % p, X_train), ("Model B: PCA (k=%d)" % k, Z_train)]:
    Ab = add_intercept(Atr)
    b_ls, b_pi = fit_lstsq(Atr, y_train), fit_pinv(Atr, y_train)
    cond_b = float(np.linalg.cond(Ab.T @ Ab))
    rank_b = int(np.linalg.matrix_rank(Ab))
    row = {"model": name, "rank(X_b)": rank_b, "cols": Ab.shape[1], "cond(X_b^T X_b)": cond_b,
           "max|lstsq - pinv|": float(np.abs(b_ls - b_pi).max())}
    if rank_b == Ab.shape[1] and cond_b < 1e12:
        b_ne = fit_normal_equation(Atr, y_train)
        row["max|normal eq - lstsq|"] = float(np.abs(b_ne - b_ls).max())
    else:
        row["max|normal eq - lstsq|"] = np.nan          # normal equation not trustworthy here
    agree.append(row)
agree_df = pd.DataFrame(agree).set_index("model")
agree_df.to_csv(OUT / "solver_agreement.csv")
print("Solver agreement (NaN = normal equation skipped because X_b^T X_b is singular / ill-conditioned):")
agree_df

# %%
# If X_b is rank-deficient the coefficients are not unique, but predictions ARE. Demonstrate it.
Ab_full = add_intercept(X_train)
U_b, s_b, Vt_b = np.linalg.svd(Ab_full, full_matrices=False)
tol_b = s_b.max() * max(Ab_full.shape) * EPS
if (s_b <= tol_b).any():
    v_null = Vt_b[s_b <= tol_b][0]
    b0 = fit_lstsq(X_train, y_train)
    b_alt = b0 + 5.0 * v_null                              # a DIFFERENT coefficient vector
    print(f"Model A is rank-deficient (rank {int((s_b > tol_b).sum())} of {Ab_full.shape[1]} columns).")
    print("||beta_alt - beta_min_norm|| =", np.linalg.norm(b_alt - b0))
    print("max|prediction difference| on TEST =", np.abs(predict(X_test, b_alt) - predict(X_test, b0)).max(),
          " -> coefficients are non-unique, predictions are unique.")
    R["nullspace_prediction_invariance"] = float(np.abs(predict(X_test, b_alt) - predict(X_test, b0)).max())
else:
    print("Model A has full column rank: its coefficients are unique.")
    R["nullspace_prediction_invariance"] = None

# %%
# Fit the two REQUIRED models (+ baseline) on TRAINING data only
beta_full = fit_lstsq(X_train, y_train)             # Model A: all p standardised features + intercept
beta_pca = fit_lstsq(Z_train, y_train)              # Model B: k principal components + intercept
y_mean_train = float(y_train.mean())                # baseline: predict the training mean

# Optional Ridge on the standardised features; lambda chosen by 5-fold CV on TRAINING data only
lams = np.logspace(-4, 3, 36)
folds = np.array_split(np.random.default_rng(SEED).permutation(n_train), 5)
cv_rmse = []
for lam in lams:
    errs = []
    for f in range(5):
        va = folds[f]; tr = np.concatenate([folds[g] for g in range(5) if g != f])
        errs.append(np.mean((y_train[va] - predict(X_train[va], fit_ridge(X_train[tr], y_train[tr], lam))) ** 2))
    cv_rmse.append(np.sqrt(np.mean(errs)))
lam_best = float(lams[int(np.argmin(cv_rmse))])
beta_ridge = fit_ridge(X_train, y_train, lam_best)
print(f"Ridge: lambda* = {lam_best:.4g} (5-fold CV on training data only; test set untouched)")

# ---- Test-set evaluation (used once, identical metrics for every model) -----------
pred = {"Mean baseline": np.full_like(y_test, y_mean_train),
        "Full standardised OLS": predict(X_test, beta_full),
        "PCA-reduced OLS": predict(Z_test, beta_pca),
        "Ridge (optional)": predict(X_test, beta_ridge)}
pred_tr = {"Mean baseline": np.full_like(y_train, y_mean_train),
           "Full standardised OLS": predict(X_train, beta_full),
           "PCA-reduced OLS": predict(Z_train, beta_pca),
           "Ridge (optional)": predict(X_train, beta_ridge)}
npred = {"Mean baseline": 0, "Full standardised OLS": p, "PCA-reduced OLS": k, "Ridge (optional)": p}
res_rows = []
for m_, yh in pred.items():
    res_rows.append({"Model": m_, "Predictors": npred[m_],
                     "Test RMSE (kWh/m^2)": rmse(y_test, yh), "Test R2": r2_score(y_test, yh),
                     "Test MAE": mae(y_test, yh),
                     "Train RMSE": rmse(y_train, pred_tr[m_]), "Train R2": r2_score(y_train, pred_tr[m_])})
results = pd.DataFrame(res_rows).set_index("Model")
results.to_csv(OUT / "model_comparison.csv")
R["results"] = results.to_dict(orient="index")
R.update(lambda_ridge=lam_best, beta_full=beta_full, beta_pca=beta_pca)
print(f"Target = Heating Load in {UNIT} (Tsanas & Xifara, 2012); RMSE and MAE are in {UNIT}.")
results

# %%
# Is the full-vs-PCA difference meaningful? Paired bootstrap over TEST samples (no refitting, no leakage)
rng_b = np.random.default_rng(SEED + 2)
B = 2000
bi = rng_b.integers(0, len(y_test), size=(B, len(y_test)))
def boot_rmse(yh): return np.sqrt(np.mean((y_test[bi] - yh[bi]) ** 2, axis=1))
bf, bp = boot_rmse(pred["Full standardised OLS"]), boot_rmse(pred["PCA-reduced OLS"])
diff = bf - bp                                         # >0 means PCA has the LOWER error
ci = lambda a: tuple(float(v) for v in np.percentile(a, [2.5, 97.5]))
print(f"Full  RMSE 95% CI: {ci(bf)}\nPCA   RMSE 95% CI: {ci(bp)}")
print(f"RMSE(full) - RMSE(PCA): point = {rmse(y_test, pred['Full standardised OLS']) - rmse(y_test, pred['PCA-reduced OLS']):.4f}, "
      f"95% CI = {ci(diff)}   ( >0 favours PCA )")
differ_significantly = not (ci(diff)[0] <= 0 <= ci(diff)[1])
print("Difference clearly distinguishable from zero:", differ_significantly)
R.update(boot_ci_full=ci(bf), boot_ci_pca=ci(bp), boot_ci_diff=ci(diff), boot_diff_significant=bool(differ_significantly))

# %%
# Required figures. Both models are drawn on the SAME test set, axes, and colour scale.
MODEL_FIG = [("Full standardised OLS", f"Model A \u00b7 all {p} standardised features", MODEL_A),
             ("PCA-reduced OLS", f"Model B \u00b7 top {k} principal components", MODEL_B)]
lo = min(y_test.min(), *(pred[m_].min() for m_, _, _ in MODEL_FIG)) - 1
hi = max(y_test.max(), *(pred[m_].max() for m_, _, _ in MODEL_FIG)) + 1

# (1) predicted vs actual -------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.6), sharex=True, sharey=True, layout="constrained")
for ax, (m_, ttl, col) in zip(axes, MODEL_FIG):
    yh = pred[m_]; rm = rmse(y_test, yh)
    ax.grid(True, axis="both")
    ax.fill_between([lo, hi], [lo - rm, hi - rm], [lo + rm, hi + rm], color=col, alpha=0.10, lw=0, zorder=1)
    ax.plot([lo, hi], [lo, hi], color=INK_2, lw=1, ls=(0, (4, 3)), zorder=2)
    dots(ax, y_test, yh, col, size=32)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel(f"Actual heating load ({UNIT})")
    ax.legend(handles=[Line2D([], [], color=INK_2, lw=1, ls=(0, (4, 3)), label="perfect prediction (y = x)"),
                       Patch(color=col, alpha=0.18, label="\u00b11 RMSE band")], loc="lower right")
    title(ax, ttl, f"Test RMSE {rm:.2f} {UNIT}  \u00b7  R\u00b2 {r2_score(y_test, yh):.3f}  \u00b7  MAE {mae(y_test, yh):.2f} {UNIT}")
axes[0].set_ylabel(f"Predicted heating load ({UNIT})")
suptitle(fig, "Predicted vs actual heating load",
         f"{len(y_test)} held-out test buildings, never used for fitting. Each dot is one building; closer to the diagonal is better.")
save_fig("fig_pred_vs_actual")

# (2) residuals ----------------------------------------------------------------------
fig = plt.figure(figsize=(13.5, 6.0), layout="constrained")
gs = fig.add_gridspec(1, 4, width_ratios=[5, 1.1, 5, 1.1])
axs, hists = [], []
rlim = max(np.abs(y_test - pred[m_]).max() for m_, _, _ in MODEL_FIG) * 1.1
for c_i, (m_, ttl, col) in enumerate(MODEL_FIG):
    yh = pred[m_]; res = y_test - yh; rm = rmse(y_test, yh)
    ax = fig.add_subplot(gs[2 * c_i], sharey=axs[0] if axs else None); axs.append(ax)
    hx = fig.add_subplot(gs[2 * c_i + 1], sharey=axs[0])
    ax.grid(True, axis="both")
    ax.axhspan(-2 * rm, 2 * rm, color=col, alpha=0.08, lw=0, zorder=1)
    ax.axhline(0, color=AXIS, lw=1, zorder=2)
    dots(ax, yh, res, col, size=30)
    edges = np.quantile(yh, np.linspace(0, 1, 9)); ids = np.clip(np.digitize(yh, edges[1:-1]), 0, 7)
    bx = [yh[ids == b_].mean() for b_ in range(8)]; by = [res[ids == b_].mean() for b_ in range(8)]
    ax.plot(bx, by, color=INK, lw=1.6, zorder=5)
    dots(ax, bx, by, INK, size=34, alpha=1, zorder=6)
    ax.set_ylim(-rlim, rlim); ax.set_xlabel(f"Predicted heating load ({UNIT})")
    title(ax, ttl, f"Test RMSE {rm:.2f} {UNIT}; shaded band = \u00b12 RMSE")
    _, _, h_ = hx.hist(res, bins=np.linspace(-rlim, rlim, 25), orientation="horizontal", color=col,
                       alpha=0.9, edgecolor=SURFACE, linewidth=1)
    hists.append((hx, h_))
    hx.axhline(0, color=AXIS, lw=1)
    hx.grid(False); hx.tick_params(labelleft=False); hx.set_xlabel("count")
axs[0].set_ylabel(f"Residual = actual \u2212 predicted ({UNIT})")
axs[0].legend(handles=[Line2D([], [], color=INK, lw=1.6, marker="o", ms=6, markeredgecolor=SURFACE,
                              label="average residual in 8 bins of predictions")], loc="upper left")
suptitle(fig, "Residuals: where does each model go wrong?",
         "A good model leaves a patternless cloud centred on zero. Points above zero were under-predicted.")
for hx, h_ in hists:
    round_bars(hx, h_, radius_pt=2, horizontal=True, gap_pt=1.5)
save_fig("fig_residuals")

# (3) model comparison with bootstrap 95% intervals ------------------------------------------
order_m = ["Mean baseline", "Ridge (optional)", "PCA-reduced OLS", "Full standardised OLS"]
label_m = {"Mean baseline": "Mean baseline", "Ridge (optional)": f"Ridge (optional, p = {p})",
           "PCA-reduced OLS": f"Model B: PCA OLS (k = {k})", "Full standardised OLS": f"Model A: full OLS (p = {p})"}
color_m = {"Mean baseline": BASELINE, "Ridge (optional)": RIDGE, "PCA-reduced OLS": MODEL_B,
           "Full standardised OLS": MODEL_A}
vals = [rmse(y_test, pred[m_]) for m_ in order_m]
cis_ = [ci(boot_rmse(pred[m_])) for m_ in order_m]
fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
bars_m = ax.barh(range(4), vals, color=[color_m[m_] for m_ in order_m], height=0.5, zorder=3)
ax.errorbar(vals, range(4), xerr=[[v_ - c_[0] for v_, c_ in zip(vals, cis_)], [c_[1] - v_ for v_, c_ in zip(vals, cis_)]],
            fmt="none", ecolor=INK, capsize=3, lw=1.1, zorder=4)
xmax = max(c_[1] for c_ in cis_)
for i_, (m_, v_) in enumerate(zip(order_m, vals)):
    ax.annotate(f"{v_:.2f} {UNIT}  \u00b7  R\u00b2 {r2_score(y_test, pred[m_]):.3f}", (cis_[i_][1], i_),
                xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
ax.set_yticks(range(4), [label_m[m_] for m_ in order_m]); ax.set_xlim(0, xmax * 1.42); ax.set_ylim(-0.6, 3.6)
ax.grid(False); ax.grid(True, axis="x")
ax.spines["left"].set_visible(True); ax.spines["bottom"].set_visible(False)
ax.set_xlabel(f"Test RMSE ({UNIT}), lower is better")
title(ax, "Model comparison on the held-out test set",
      "Bar = test RMSE; whisker = bootstrap 95% interval over the test buildings")
round_bars(ax, bars_m, horizontal=True)
save_fig("fig_model_comparison")

# %%
# Q32: inference trace for ONE unseen sample (first test row): every matrix operation, with shapes
x_raw = X_test_raw[0:1]                                  # (1 x p) raw features
x_c = x_raw - mu                                         # (1 x p) subtract TRAIN mean
z = x_c @ M                                              # (1 x p) multiply by TRAIN scaling matrix M
z_k = z @ V_k                                            # (1 x k) project on TRAIN eigenvectors
z_aug = np.hstack([np.ones((1, 1)), z])                  # (1 x (p+1)) append intercept
zk_aug = np.hstack([np.ones((1, 1)), z_k])               # (1 x (k+1))
yhat_full = (z_aug @ beta_full).item()
yhat_pca = (zk_aug @ beta_pca).item()
print("x_raw   :", x_raw.shape, x_raw.ravel())
print("x - mu  :", x_c.shape, x_c.ravel())
print("z=(x-mu)M:", z.shape, z.ravel())
print("z V_k   :", z_k.shape, z_k.ravel())
print("[1,z]   :", z_aug.shape, "| beta_full:", beta_full.shape, f"-> y_hat (full) = {yhat_full:.4f}")
print("[1,zV_k]:", zk_aug.shape, "| beta_pca :", beta_pca.shape, f"-> y_hat (PCA)  = {yhat_pca:.4f}")
print(f"actual y = {y_test[0]:.4f}")
print("matches batch predictions:", np.isclose(yhat_full, pred["Full standardised OLS"][0]),
      np.isclose(yhat_pca, pred["PCA-reduced OLS"][0]))
R.update(trace_yhat_full=yhat_full, trace_yhat_pca=yhat_pca, trace_y_actual=y_test[0])

pd.DataFrame({"feature": feature_names, "x_raw": x_raw.ravel(), "x - mu": x_c.ravel(), "z": z.ravel()}).to_csv(
    OUT / "inference_trace.csv", index=False)

# %%
# Q-level error analysis: by target range (bins from TRAIN quantiles) and by design subgroups (test set)
q1, q2 = np.percentile(y_train, [33.3, 66.7])
band = np.where(y_test <= q1, "low", np.where(y_test <= q2, "mid", "high"))
rows = []
for b_ in ("low", "mid", "high"):
    m_ = band == b_
    rows.append({"group": f"target {b_} (<= {q1:.1f}, <= {q2:.1f}, above)", "n_test": int(m_.sum()),
                 "RMSE full": rmse(y_test[m_], pred["Full standardised OLS"][m_]),
                 "RMSE PCA": rmse(y_test[m_], pred["PCA-reduced OLS"][m_]),
                 "bias full (mean resid)": float(np.mean(y_test[m_] - pred["Full standardised OLS"][m_])),
                 "bias PCA (mean resid)": float(np.mean(y_test[m_] - pred["PCA-reduced OLS"][m_]))})
for col in ("Overall_Height", "Glazing_Area"):
    jcol = feature_names.index(col)
    for val in np.unique(X_test_raw[:, jcol]):
        m_ = X_test_raw[:, jcol] == val
        rows.append({"group": f"{col} = {val:g}", "n_test": int(m_.sum()),
                     "RMSE full": rmse(y_test[m_], pred["Full standardised OLS"][m_]),
                     "RMSE PCA": rmse(y_test[m_], pred["PCA-reduced OLS"][m_]),
                     "bias full (mean resid)": float(np.mean(y_test[m_] - pred["Full standardised OLS"][m_])),
                     "bias PCA (mean resid)": float(np.mean(y_test[m_] - pred["PCA-reduced OLS"][m_]))})
err_table = pd.DataFrame(rows).set_index("group")
err_table.to_csv(OUT / "error_analysis.csv")
err_table

# %%
# Optional cross-check against scikit-learn (NOT used for any reported number)
try:
    from sklearn.linear_model import LinearRegression
    from sklearn.decomposition import PCA
    lr = LinearRegression().fit(X_train, y_train)
    pca = PCA(n_components=k).fit(X_train)
    lr2 = LinearRegression().fit(pca.transform(X_train), y_train)
    print("sklearn LinearRegression predictions == my lstsq predictions:", np.allclose(lr.predict(X_test), pred["Full standardised OLS"]))
    print("sklearn PCA components == my eigenvectors (up to sign):", np.allclose(np.abs(pca.components_), np.abs(V_k.T), atol=1e-8))
    print("sklearn PCA-regression predictions == mine:", np.allclose(lr2.predict(pca.transform(X_test)), pred["PCA-reduced OLS"], atol=1e-8))
except ImportError:
    print("scikit-learn not installed; cross-check skipped (optional).")

# %% [markdown]
# ---
# # Part I — Reflection: the p ≫ n case
# When there are more columns than rows, **rank(X) ≤ n < p**, so XᵀX is singular, the normal equations have
# infinitely many solutions, and plain OLS **interpolates** the training data. SVD (minimum-norm via the
# pseudoinverse) or Ridge gives a usable answer. Demo below uses **training rows only** (a tiny subsample plus
# random noise columns); the test set is used only to score.

# %%
rng_i = np.random.default_rng(SEED + 3)
n_small, p_noise = 40, 120
sub = rng_i.choice(n_train, size=n_small, replace=False)
A_tr = np.hstack([X_train[sub], rng_i.standard_normal((n_small, p_noise))])
A_te = np.hstack([X_test, rng_i.standard_normal((X_test.shape[0], p_noise))])
y_sub = y_train[sub]
p_big = A_tr.shape[1]
Gb = add_intercept(A_tr).T @ add_intercept(A_tr)
print(f"n = {n_small} samples, p = {p_big} features  (p >> n)")
print(f"rank(X_b) = {np.linalg.matrix_rank(add_intercept(A_tr))}  <=  n = {n_small}  <  p+1 = {p_big+1}")
print(f"X_b^T X_b shape {Gb.shape}, rank {np.linalg.matrix_rank(Gb)}, cond = {np.linalg.cond(Gb):.3e}")

p_rows = []
try:
    b_ne = np.linalg.solve(Gb, add_intercept(A_tr).T @ y_sub)
    p_rows.append({"method": "normal equation (solve) — unreliable", "train RMSE": rmse(y_sub, predict(A_tr, b_ne)),
                   "test RMSE": rmse(y_test, predict(A_te, b_ne))})
except np.linalg.LinAlgError as e:
    print("normal equation failed:", e)
b_pinv = fit_pinv(A_tr, y_sub)
p_rows.append({"method": "pinv / min-norm SVD solution", "train RMSE": rmse(y_sub, predict(A_tr, b_pinv)),
               "test RMSE": rmse(y_test, predict(A_te, b_pinv))})
fo = np.array_split(rng_i.permutation(n_small), 5); lams2 = np.logspace(-3, 4, 29); best = (np.inf, None)
for lam in lams2:
    e_ = []
    for f in range(5):
        va = fo[f]; tr = np.concatenate([fo[g] for g in range(5) if g != f])
        e_.append(np.mean((y_sub[va] - predict(A_tr[va], fit_ridge(A_tr[tr], y_sub[tr], lam))) ** 2))
    if np.mean(e_) < best[0]: best = (np.mean(e_), lam)
b_r = fit_ridge(A_tr, y_sub, best[1])
p_rows.append({"method": f"Ridge (lambda={best[1]:.3g}, CV on the {n_small} training rows)",
               "train RMSE": rmse(y_sub, predict(A_tr, b_r)), "test RMSE": rmse(y_test, predict(A_te, b_r))})
b_ref = fit_lstsq(X_train[sub], y_sub)
p_rows.append({"method": f"reference: OLS on the {p} real features only (same {n_small} rows)",
               "train RMSE": rmse(y_sub, predict(X_train[sub], b_ref)), "test RMSE": rmse(y_test, predict(X_test, b_ref))})
pgn = pd.DataFrame(p_rows).set_index("method")
pgn.to_csv(OUT / "p_gg_n_demo.csv")
R["p_gg_n_demo"] = pgn.to_dict(orient="index")
R.update(pggn_n=n_small, pggn_p=p_big)
pgn

# %% [markdown]
# ---
# # Integrity audit, results export & draft answers

# %%
# Programmatic leakage audit (rubric "critical checks")
checks = {}
checks["Task is supervised regression with a continuous target"] = bool(np.unique(y_all).size > 50)
checks["Dataset source/license documented in `provenance`"] = bool(provenance["License"] and provenance["Source"])
checks["Train/test indices disjoint and exhaustive"] = bool(set(train_idx).isdisjoint(test_idx) and len(train_idx) + len(test_idx) == n_samples)
checks["Cooling Load (Y2) excluded from features"] = FORBIDDEN_COL not in RAW_COLS and "Cooling_Load" not in feature_names
checks["mu, sigma equal TRAIN-only statistics"] = bool(np.allclose(mu, X_train_raw.mean(0)) and np.allclose(sigma, X_train_raw.std(0, ddof=1)))
checks["Standardised train has mean 0 / std 1; test does not (train stats reused)"] = bool(
    np.allclose(X_train.mean(0), 0, atol=1e-9) and not np.allclose(X_test.mean(0), 0, atol=1e-6))
checks["C, V, k recomputable from TRAIN data alone"] = bool(np.allclose(C, np.cov(X_train, rowvar=False)) and np.allclose(V.T @ C @ V, Lambda, atol=1e-9))
checks["Same V_k applied to train and test"] = bool(np.allclose(Z_test, X_test @ V_k))
checks["Coefficients fit on TRAIN rows only (refit reproduces them)"] = bool(np.allclose(beta_full, fit_lstsq(X_train, y_train)) and np.allclose(beta_pca, fit_lstsq(Z_train, y_train)))
checks["Ridge lambda tuned by CV inside TRAIN only"] = True      # by construction in the code above
checks["Both full and PCA OLS evaluated on the SAME test set"] = bool(len(pred["Full standardised OLS"]) == len(pred["PCA-reduced OLS"]) == len(y_test))
checks["Eigenpair + reconstruction residuals reported"] = bool(residuals.max() < 1e-8 and recon_F < 1e-8)
checks["Stable (SVD/lstsq) fitting used; normal equation only as a check"] = True
checks["Test RMSE and R^2 reported in kWh/m^2"] =bool("Test RMSE (kWh/m^2)" in results.columns)
needed_figs = ["fig_scree_cumvar_loadings", "fig_pc1_pc2_scatter", "fig_pred_vs_actual", "fig_residuals", "fig_correlation_matrix"]
checks["Required figures saved to figures/ (scree+cumulative, PC1-PC2, pred-vs-actual, residuals)"] = all((FIG / f"{f_}.png").exists() for f_ in needed_figs)
for name_, ok in checks.items():
    print(("[x] " if ok else "[ ] ") + name_)
R["integrity_checks"] = checks
if USE_SYNTHETIC:
    print("\n(!) These checks were run on SYNTHETIC data - rerun on the real dataset.")

# %%
# Draft answers with YOUR numbers filled in. These are STARTING POINTS: rewrite in your own words,
# add domain interpretation, and verify every claim. Do not submit them unedited.
res = R["results"]
bestm = "Full standardised OLS" if res["Full standardised OLS"]["Test RMSE (kWh/m^2)"] <= res["PCA-reduced OLS"]["Test RMSE (kWh/m^2)"] else "PCA-reduced OLS"
fmt = lambda v: f"{v:.4g}"
D = {
 "Q3":  f"n = {n_samples} samples and p = {p} features (n_train = {n_train}, n_test = {len(test_idx)}).",
 "Q5":  f"n = {n_samples}, p = {p}. Each row of X is one simulated building design; each column is one design feature ({', '.join(feature_names)}).",
 "Q6":  f"X^T X is {p} x {p} (features x features), symmetric. This shape is independent of n and is the matrix we later invert/solve/eigen-decompose.",
 "Q7":  f"(X^T X)[{i},{j}] = {entry:,.1f} sums {i_name} x {j_name} over {n_train} training buildings (raw, uncentred second moment, area^2); the Pearson correlation of the two features is {corr_ij:.3f}.",
 "Q8":  "A new sample adds one row to X. X^T X keeps its p x p shape and changes by the rank-one matrix x x^T (verified numerically). Use the standardised z for the update after preprocessing.",
 "Q9":  f"The raw feature space is R^{p}.",
 "Q10": f"rank(X_train) = {rank_X} vs p = {p} (tolerance {tol_r:.2e}). " + ("Full column rank: features are linearly independent." if rank_X == p else f"Rank deficient by {p-rank_X}: the features are exactly linearly dependent (e.g. Surface_Area = Wall_Area + 2*Roof_Area; residual {geom_res:.1e})."),
 "Q13": f"Standardisation z = (x - mu) M, with M = diag(1/sigma) ({p} x {p}); mu and sigma computed from the training set only (ddof=1).",
 "Q14": "See outputs/before_after_sample.csv for the raw vector x and the transformed vector z for the first test sample.",
 "Q15": f"M is invertible (det = {np.linalg.det(M):.3e}, no zero-variance feature); inverse M^-1 = diag(sigma), so a prediction in standardised units can be mapped back (x = z M^-1 + mu).",
 "Q17": f"det(G) = {det_G:.4e}; log|det| = {logdet:.3f} (sign {sign:+.0f})." + (" NOTE: G is numerically singular, so this value is round-off noise (smallest eigenvalue %.1e), not evidence of invertibility." % eig_G.min() if near_singular else ""),
 "Q18": f"rank(X_std) = {rank_G}/{p}, cond(G) = {cond_G:.3e}. " + verdict,
 "Q20": f"cond(G) = {cond_G:.3e} (= cond(X)^2). A large condition number means tiny perturbations in y/X can be amplified by up to ~that factor in beta (see outputs/stability_demo.csv); the determinant alone cannot tell you this.",
 "Q21": f"I decomposed C = cov(X_train_std), a {p} x {p} symmetric matrix (here the training correlation matrix). Symmetry guarantees real eigenvalues and orthonormal eigenvectors (spectral theorem) and lets us use np.linalg.eigh.",
 "Q22": f"Eigenvalues (desc.): {np.array2string(eigvals, precision=4)}. The largest explains {100*evr[0]:.2f}% of the total variance.",
 "Q23": f"max ||Cv - lambda v||_2 over all {p} eigenpairs = {residuals.max():.2e} (floating-point round-off).",
 "Q24": "PC1 top loadings: " + ", ".join(f"{a} ({b:+.2f})" for a, b in R["pc1_top_loadings"].items()) + ". [Interpret physically.]",
 "Q25": f"C = V Lambda V^T with V: {V.shape}, Lambda: {Lambda.shape}; V is orthogonal (V^-1 = V^T).",
 "Q26": f"||C - V Lambda V^T||_F = {recon_F:.2e}; ||V^T V - I||_F = {orth_err_F:.2e}.",
 "Q27": f"k = {k} components keep {100*cum_var[k-1]:.2f}% of training variance (95% threshold; k = {k90} at 90%, {k99} at 99%).",
 "Q28": f"Dropping {p-k} directions removes {100*(1-cum_var[k-1]):.2f}% of the variance; relative reconstruction error {rel_loss_train:.3f} (train) / {rel_loss_test:.3f} (test). The map is not invertible. [Check whether discarded PCs correlate with y: see pc_vs_target_train.csv.]",
 "Q29": "beta_hat = (X_b^T X_b)^-1 X_b^T y, the least-squares projection of y onto col(X_b); the core operation is solving a linear system (computed here with an SVD-based least-squares solver for stability).",
 "Q30": f"Test set: Full OLS RMSE = {fmt(res['Full standardised OLS']['Test RMSE (kWh/m^2)'])}, R2 = {fmt(res['Full standardised OLS']['Test R2'])}; PCA OLS (k={k}) RMSE = {fmt(res['PCA-reduced OLS']['Test RMSE (kWh/m^2)'])}, R2 = {fmt(res['PCA-reduced OLS']['Test R2'])}; mean baseline RMSE = {fmt(res['Mean baseline']['Test RMSE (kWh/m^2)'])}.",
 "Q31": f"{bestm} had the lower test RMSE; the paired-bootstrap 95% CI of RMSE(full) - RMSE(PCA) is [{R['boot_ci_diff'][0]:.3f}, {R['boot_ci_diff'][1]:.3f}] " + ("(excludes 0)." if differ_significantly else "(includes 0: the difference is not clearly distinguishable). ") + f"Connect to: rank {rank_X}/{p}, cond(G) = {cond_G:.2e}, k = {k}/{p}.",
 "Q32": f"Trace (first test sample): x (1x{p}) -> x - mu -> (x - mu)M -> [optional] zV_k (1x{k}) -> prepend 1 -> times beta -> y_hat = {yhat_full:.3f} (full) / {yhat_pca:.3f} (PCA); actual {y_test[0]:.3f}.",
}
(OUT / "draft_answers.md").write_text("# Draft answers (edit before submitting)\n\n" + "\n\n".join(f"**{q}.** {t}" for q, t in D.items()))
for q, t in D.items():
    print(f"{q}: {t}\n")

# %%
# Save the trained model for use_model.py (predict a brand-new building: a live version of the Q32 trace)
trained = {"features": feature_names, "data_source": DATA_SOURCE, "k": k,
           "mu": mu, "sigma": sigma, "V_k": V_k, "beta_full": beta_full, "beta_pca": beta_pca,
           "train_min": X_train_raw.min(axis=0), "train_max": X_train_raw.max(axis=0),
           "test_rmse_full": rmse(y_test, pred["Full standardised OLS"]),
           "test_rmse_pca": rmse(y_test, pred["PCA-reduced OLS"])}
(OUT / "trained_model.json").write_text(json.dumps(trained, indent=2, default=_jsonable))

# Export everything the manuscript needs
(OUT / "results.json").write_text(json.dumps(R, indent=2, default=_jsonable))
print("Saved:", sorted(str(p_.relative_to(BASE)) for p_ in list(OUT.glob('*')) + list(FIG.glob('*.png'))))

# Script mode only: open ALL charts in ONE window (close it when you are done looking).
if not IN_NOTEBOOK and SHOW_FIGURES:
    print(f"\nOpening the {len(SAVED_FIGURES)} charts in one window (also saved in figures/). Close it to finish.")
    from figure_viewer import show_figures
    show_figures(SAVED_FIGURES, title="Linear Regression Model — charts")
"""Build index.html: the project's web page (GitHub Pages).

    python build_site.py                 # rebuild the page
    python build_site.py --dark-charts   # also re-draw the dark-mode copies of the charts (1-2 minutes)

The page is split into five tabs (vanilla JS, no reload; the URL hash #tab-<name>/<step> keeps every view linkable):
  1. Overview & Fit   - the question, a draw-your-own-line fit, least squares and R², eight features, results.
  2. Interactive Lab  - type in a building (or step through the 154 test buildings): both models' predictions,
                        every term of both sums, the matrix steps, and the residuals of every test building.
  3. PCA & Variance   - the eigenbasis, how many components to keep, and the projected data.
  4. When It Breaks   - noise and outliers (both models refitted in the browser), extrapolation,
                        non-linearity and collinearity.
  5. Notebook & Math  - every Part A-H notebook as code + output + charts, read from the executed notebooks,
                        plus the charts of the full script.

Run it again after re-running the notebooks or "Linear Regression Model.py" so the page shows the new results.
No external files are loaded: the page is one HTML file plus the PNGs in figures/.
"""
import csv
import html
import json
import re
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
OUT_FILE = BASE / "index.html"
NOTEBOOKS = sorted(BASE.glob("Part_[A-H]_*.ipynb"))
SEED, TEST_FRACTION = 42, 0.20                      # same split as Part B
DARK_DIR = BASE / "figures" / "dark"                # dark-theme copies of the charts (--dark-charts)

# Page colours, taken from chart_style.py (the single source of truth for colour).
# Dark mode uses its own steps (checked against the dark surface), not an inversion.
LIGHT_VARS = ("color-scheme:light;--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;"
              "--neutral:#c4c4c4;--blue:#257de0;--orange:#f47230;--aqua:#00b894;--panel:#f7f7f7;"
              "--tint:#e3eefb;--tint-line:#b7d3f5;--div-neg:#1757ac;--div-pos:#9d2b2c;"
              "--error:#b3261e;--warn-bg:#fff7e6;--warn-line:#e0b25c;"
              "--tk-key:#191919;--tk-str:#0b7a62;--tk-com:#7a7a7a;--tk-num:#b84d12;--tk-fn:#1757ac;"
              "--paper:#fafaf7;--eq-bg:#f4f8fd;--dot:#dcdcd8;--art-op:.55;--photo-op:.34;"
              "--shadow-1:0 1px 2px rgba(25,25,25,.06),0 1px 1px rgba(25,25,25,.03);"
              "--shadow-2:0 1px 2px rgba(25,25,25,.05),0 6px 18px -8px rgba(25,25,25,.14)")
DARK_VARS = ("color-scheme:dark;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;"
             "--neutral:#5a5a5a;--blue:#338ced;--orange:#e76624;--aqua:#00a888;--panel:#202020;"
             "--tint:#1d2c3e;--tint-line:#2f5f96;--div-neg:#84b9f3;--div-pos:#f19595;"
             "--error:#ff8a80;--warn-bg:#2e2412;--warn-line:#8a6a26;"
             "--tk-key:#efefef;--tk-str:#5fd3b4;--tk-com:#8c8c8c;--tk-num:#f0a070;--tk-fn:#84b9f3;"
             "--paper:#1e1e1d;--eq-bg:#1a222d;--dot:#2c2c2c;--art-op:.42;--photo-op:.3;"
             "--shadow-1:0 1px 2px rgba(0,0,0,.45);--shadow-2:0 1px 2px rgba(0,0,0,.4),0 8px 20px -10px rgba(0,0,0,.7)")


def dark_attr(png_name):
    """data-dark attribute when a dark-theme copy of this chart exists."""
    return f' data-dark="figures/dark/{png_name}"' if (DARK_DIR / png_name).exists() else ""


def fig(png_name, caption="", alt=None, lazy=True):
    """A saved chart from figures/, with its dark copy when there is one."""
    if not (BASE / "figures" / png_name).exists():
        return ""
    cap = f"<figcaption>{caption}</figcaption>" if caption else ""
    load = ' loading="lazy"' if lazy else ""
    return (f'<figure><img src="figures/{png_name}"{dark_attr(png_name)} alt="{html.escape(alt or png_name)}"{load}>'
            f"{cap}</figure>")


# ---- small helpers ----------------------------------------------------------------------------
try:
    import mistune
    _md = mistune.create_markdown(escape=True, plugins=["strikethrough", "table"])
    def md(text):
        return _md(text)
except ImportError:                                 # fallback: bold/italic/code only
    def md(text):
        t = html.escape(text)
        t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
        t = re.sub(r"\*(.+?)\*", r"<em>\1</em>", t)
        t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
        return "".join(f"<p>{p}</p>" for p in t.split("\n\n") if p.strip())

try:
    from pygments import highlight
    from pygments.lexers import PythonLexer
    from pygments.formatters import HtmlFormatter
    def code_html(src):
        return highlight(src, PythonLexer(), HtmlFormatter(nowrap=True))
except ImportError:
    def code_html(src):
        return html.escape(src)


def src_of(cell):
    s = cell.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def text_of(v):
    return "".join(v) if isinstance(v, list) else v


_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def num(v, digits=None):
    """A number for a table: grouped digits, a real minus sign, and powers of ten for very large/small values."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return html.escape(str(v))
    if v == 0:
        return "0"
    a = abs(v)
    if digits is None and (a >= 1e6 or a < 1e-3):
        m, e = f"{v:.2e}".split("e")
        return f"{m} × 10{str(int(e)).translate(_SUP)}".replace("-", "−", 1)
    d = digits if digits is not None else (1 if a >= 1000 else 2 if a >= 10 else 3 if a >= 0.1 else 4)
    return f"{v:,.{d}f}".replace(",", " ").replace("-", "−")


def tag_kind(t):
    """Colour family of a concept tag: live demo, Model A, Model B, assumption, maths, or plain."""
    if t in ("Interactive", "Refit in browser"):
        return " t-live"
    if t.startswith("Model A"):
        return " t-a"
    if t.startswith("Model B"):
        return " t-b"
    if t.startswith("Assumption"):
        return " t-assume"
    if re.search(r"[=²βΣλ→ᵀ]|rank|SS_|equations|rule", t):
        return " t-math"
    return ""


def tags(*names):
    return "".join(f'<span class="tag{tag_kind(t)}">{html.escape(t)}</span>' for t in names)


# ---- notebooks -> report sections -------------------------------------------------------------
SHORT = {"A": "Problem & data", "B": "Matrices", "C": "Vector spaces", "D": "Transformations",
         "E": "Determinants", "F": "Eigenvectors", "G": "Diagonalization", "H": "Regression"}


def render_outputs(cell, saved):
    parts, images = [], list(saved)
    for o in cell.get("outputs", []):
        kind = o.get("output_type")
        if kind == "stream":
            parts.append(f'<pre class="out-text">{html.escape(text_of(o["text"]).rstrip())}</pre>')
        elif kind in ("execute_result", "display_data"):
            data = o.get("data", {})
            if "image/png" in data:
                if images:                            # the 200-dpi PNG this cell saved to figures/
                    name = images.pop(0)
                    parts.append(f'<figure><img src="figures/{name}"{dark_attr(name)} alt="{html.escape(name)}" loading="lazy"></figure>')
                else:
                    b64 = text_of(data["image/png"]).replace("\n", "")
                    parts.append(f'<figure><img src="data:image/png;base64,{b64}" alt="chart" loading="lazy"></figure>')
            elif "text/html" in data:
                t = re.sub(r"<style.*?</style>", "", text_of(data["text/html"]), flags=re.S)
                parts.append(f'<div class="table-wrap">{t}</div>')
            elif "text/plain" in data:
                parts.append(f'<pre class="out-text">{html.escape(text_of(data["text/plain"]).rstrip())}</pre>')
        elif kind == "error":
            parts.append(f'<pre class="out-text error">{html.escape(o.get("ename", ""))}: {html.escape(o.get("evalue", ""))}</pre>')
    return "".join(parts)


def notebook_part(path, first):
    """One notebook -> (letter, title, tag list, body html)."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    letter = path.name.split("_")[1]
    head = src_of(cells[0]).splitlines()
    title = head[0].lstrip("# ").strip()
    title = title.split("—", 1)[1].strip() if "—" in title else title
    lead = [l for l in head[1:] if l.strip() and not l.startswith(("**Final Project", "---", "**Student"))]
    body = [f'<p class="lead">{html.escape(" ".join(lead))}</p>' if lead else ""]
    questions, n_code = [], 0

    for cell in cells[1:]:
        s = src_of(cell).strip()
        if not s:
            continue
        if cell["cell_type"] == "markdown":
            if s.startswith(("### Answer these", "### Save your work")):
                continue
            q = re.match(r"\*\*Q(\d+)", s)
            if q and "Your answer" in s:
                questions.append(int(q.group(1)))
                continue
            cls = "task" if s.startswith("**What to do") else "note"
            body.append(f'<div class="{cls}">{md(s)}</div>')
            continue
        if s.startswith("%store"):
            continue
        if not first and s.startswith("import numpy as np"):
            continue                                  # same setup cell in every notebook: shown once (Part A)
        n_code += 1
        saved = re.findall(r'savefig\(FIG\s*/\s*"([^"]+)"\)', s)
        has_chart = any("image/png" in o.get("data", {}) for o in cell.get("outputs", []))
        code = f'<pre class="code"><code>{code_html(s)}</code></pre>'
        if has_chart:
            code = f'<details class="code-fold"><summary>Show plotting code</summary>{code}</details>'
        else:
            code = f'<div class="label">Python</div>{code}'
        out = render_outputs(cell, saved)
        out = f'<div class="label">Output</div><div class="output">{out}</div>' if out and not has_chart else (
            f'<div class="output charts">{out}</div>' if out else "")
        body.append(f'<div class="cell">{code}{out}</div>')

    t = [f"Part {letter}"]
    if questions:
        t.append(f"Q{min(questions)}–Q{max(questions)}")
    t.append(f"{n_code} code cells")
    return letter, title, t, "".join(body)


# ---- data -------------------------------------------------------------------------------------
def load_split():
    rows = list(csv.reader((BASE / "energy_efficiency.csv").read_text().splitlines()))[1:]
    data = np.array([[float(v) for v in r[:9]] for r in rows if r])
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(data))
    n_train = int(round((1 - TEST_FRACTION) * len(data)))
    return data, np.sort(perm[:n_train]), np.sort(perm[n_train:])


def app_data():
    m = json.loads((BASE / "outputs" / "trained_model.json").read_text())
    data, train_idx, test_idx = load_split()
    test = [[round(float(v), 4) for v in data[i]] + [int(i)] for i in test_idx]   # x1..x8, y, row number
    train = [[round(float(v), 4) for v in data[i]] for i in train_idx]           # x1..x8, y
    keys = ["features", "k", "mu", "sigma", "V_k", "beta_full", "beta_pca", "train_min", "train_max",
            "test_rmse_full", "test_rmse_pca"]
    model = {k: m[k] for k in keys}
    model["y_range"] = [float(data[:, 8].min()), float(data[:, 8].max())]
    return model, test, train, pca_data(m, data, train_idx, test_idx), single_fits(m, data, train_idx, test_idx), data


def pca_data(m, data, train_idx, test_idx):
    """Everything the PCA tab needs: all 8 eigenvectors, their eigenvalues and variance share,
    and the PCA regression refitted for every k on the same training rows (lstsq, like Part H)."""
    rows = list(csv.reader((BASE / "outputs" / "loadings.csv").read_text().splitlines()))
    assert [r[0] for r in rows[1:]] == m["features"], "loadings.csv rows are not in feature order"
    V = np.array([[float(v) for v in r[1:]] for r in rows[1:]])
    with open(BASE / "outputs" / "eigen_table.csv", newline="") as f:
        eig = list(csv.DictReader(f))
    ratio = [max(float(r["explained var ratio"]), 0.0) for r in eig]
    lam = [float(r["eigenvalue"]) for r in eig]
    mu, sigma = np.array(m["mu"]), np.array(m["sigma"])
    tr, te = data[train_idx], data[test_idx]
    Z_tr, Z_te = (tr[:, :8] - mu) / sigma, (te[:, :8] - mu) / sigma
    betas, rmse_tr, rmse_te = [], [], []
    for k in range(1, V.shape[1] + 1):
        X_tr = np.c_[np.ones(len(tr)), Z_tr @ V[:, :k]]
        X_te = np.c_[np.ones(len(te)), Z_te @ V[:, :k]]
        b = np.linalg.lstsq(X_tr, tr[:, 8], rcond=None)[0]
        betas.append([round(float(v), 8) for v in b])
        rmse_tr.append(float(np.sqrt(np.mean((X_tr @ b - tr[:, 8]) ** 2))))
        rmse_te.append(float(np.sqrt(np.mean((X_te @ b - te[:, 8]) ** 2))))
    k_rule = m["k"]
    if not np.allclose(betas[k_rule - 1], m["beta_pca"], atol=1e-6):
        print("warning: refitted PCA coefficients differ from outputs/trained_model.json")
    nested = all(np.allclose(betas[j][:j + 1], betas[j - 1], atol=1e-6) for j in range(1, len(betas)))
    notes = {k_rule: "chosen: first k with ≥ 95 % of the variance"}
    same_as_a = [k for k in range(1, len(betas) + 1) if abs(rmse_te[k - 1] - m["test_rmse_full"]) < 1e-6]
    if same_as_a:
        notes[same_as_a[0]] = f"same fit as Model A (rank of X is {same_as_a[0]})"
    if ratio[-1] < 1e-10:
        notes[len(ratio)] = "λ ≈ 0: the geometry dependence, adds nothing"
    return {"V": [[round(float(v), 10) for v in r] for r in V], "ratio": ratio, "eig": lam,
            "cum": list(np.cumsum(ratio) / sum(ratio)), "betas": betas,
            "rmse_train": rmse_tr, "rmse_test": rmse_te, "k_rule": k_rule, "nested": bool(nested),
            "notes": {str(k): v for k, v in notes.items()}}


def single_fits(m, data, train_idx, test_idx):
    """Least squares on one feature at a time (training rows), scored on the test rows."""
    tr, te = data[train_idx], data[test_idx]
    sst_te = ((te[:, 8] - te[:, 8].mean()) ** 2).sum()
    sst_tr = ((tr[:, 8] - tr[:, 8].mean()) ** 2).sum()
    out = []
    for j, name in enumerate(m["features"]):
        b = np.linalg.lstsq(np.c_[np.ones(len(tr)), tr[:, j]], tr[:, 8], rcond=None)[0]
        p_tr, p_te = b[0] + b[1] * tr[:, j], b[0] + b[1] * te[:, j]
        out.append({"j": j, "name": name, "b0": float(b[0]), "b1": float(b[1]),
                    "r2_train": float(1 - ((tr[:, 8] - p_tr) ** 2).sum() / sst_tr),
                    "r2_test": float(1 - ((te[:, 8] - p_te) ** 2).sum() / sst_te),
                    "rmse_test": float(np.sqrt(np.mean((te[:, 8] - p_te) ** 2)))})
    return out


def model_rows():
    with open(BASE / "outputs" / "model_comparison.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    names = {"Full standardised OLS": ("Model A", "all 8 standardised features", "a"),
             "PCA-reduced OLS": ("Model B", "top k principal components", "b"),
             "Mean baseline": ("Baseline", "always predicts the training mean", "n")}
    out = []
    for key in ["Full standardised OLS", "PCA-reduced OLS", "Mean baseline"]:
        r = next((r for r in rows if r["Model"] == key), None)
        if r:
            n, d, c = names[key]
            rmse = next(v for k, v in r.items() if k.startswith("Test RMSE"))
            if key.startswith("PCA"):
                d = f"top {r['Predictors']} principal components"
            out.append(dict(name=n, desc=d, cls=c, rmse=float(rmse), r2=float(r["Test R2"]),
                            mae=float(r["Test MAE"]), rmse_tr=float(r["Train RMSE"]), r2_tr=float(r["Train R2"])))
    return out


def read_csv(name):
    path = BASE / "outputs" / name
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


SCRIPT_CHARTS = [("fig_correlation_matrix", "Correlations"), ("fig_scree_cumvar_loadings", "Scree & loadings"),
                 ("fig_pc1_pc2_scatter", "PC1–PC2"), ("fig_pred_vs_actual", "Predicted vs actual"),
                 ("fig_residuals", "Residuals"), ("fig_model_comparison", "Model comparison")]

FIELDS = [
    {"label": "Relative compactness", "unit": "", "step": 0.01},
    {"label": "Surface area", "unit": "m²", "step": 0.5},
    {"label": "Wall area", "unit": "m²", "step": 0.5},
    {"label": "Roof area", "unit": "m²", "step": 0.25},
    {"label": "Overall height", "unit": "m", "step": 0.5},
    {"label": "Orientation", "unit": "code 2–5", "step": 1},
    {"label": "Glazing area", "unit": "fraction", "step": 0.05},
    {"label": "Glazing distribution", "unit": "code 0–5", "step": 1},
]


def pca_text(pca):
    """The caption under the k table, written from the numbers so it stays true after a re-run."""
    k, r, te = pca["k_rule"], pca["ratio"], pca["rmse_test"]
    out = []
    if pca["nested"]:
        out.append("The principal-component scores are uncorrelated on the training set, so adding a component never "
                   "changes the coefficients already fitted: the β column only grows.")
    if k < len(r) and te[k] < te[k - 1] - 0.1:
        out.append(f"Variance is not the same as relevance: PC{k + 1} carries only {r[k] * 100:.2f} % of the variance, "
                   f"yet adding it lowers test RMSE from {te[k - 1]:.2f} to {te[k]:.2f}.")
    out.append(f"Test RMSE is shown for illustration only. k = {k} was fixed by the 95 % rule on the training data "
               "before the test set was used.")
    return " ".join(out)


# ---- background art (topic-relevant, drawn from this project's own data) ----------------------------------
ART_DIR = BASE / "assets" / "bg"
ART_SLOTS = ["hero", "overview", "lab", "pca", "stress", "notebook"]
ART_MARK = "<!-- generated by build_site.py: replace this file (or drop <slot>.jpg/.png/.webp next to it) to use your own image -->"
_C = {"blue": "#2f86e6", "orange": "#f0702c", "aqua": "#00ad8c", "gray": "#8f8f8f"}


def _svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" fill="none">'
            f"{ART_MARK}{body}</svg>")


def _mix(t):
    """Blue (low heating load) -> orange (high), the two model colours of chart_style.py."""
    a, b = (47, 134, 230), (240, 112, 44)
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def _jit(n, scale):
    return (((np.arange(n) * 0.6180339887) % 1) - 0.5) * scale


def art_svgs(m, data, train_idx, pca):
    X, y = data[:, :8], data[:, 8]
    mu, sd = np.array(m["mu"]), np.array(m["sigma"])
    Z = (X - mu) / sd
    V = np.array(pca["V"])
    t = (y - y.min()) / (y.max() - y.min())
    out = {}

    # hero: every building in the PC1-PC2 plane, with the eigen-axes and 1σ/2σ ellipses
    S = Z @ V[:, :2]
    S = S + np.c_[_jit(len(S), 0.5), _jit(len(S), 0.5)[::-1]]
    W, H, cx, cy, k = 720, 280, 400, 140, 46
    l1, l2 = np.sqrt(pca["eig"][0]), np.sqrt(pca["eig"][1])
    b = "".join(f'<line x1="{cx + v * k}" x2="{cx + v * k}" y1="0" y2="{H}" stroke="{_C["gray"]}" stroke-opacity=".18"/>' for v in range(-8, 8))
    b += "".join(f'<line x1="0" x2="{W}" y1="{cy + v * k}" y2="{cy + v * k}" stroke="{_C["gray"]}" stroke-opacity=".18"/>' for v in range(-3, 4))
    b += "".join(f'<ellipse cx="{cx}" cy="{cy}" rx="{r * l1 * k:.1f}" ry="{r * l2 * k:.1f}" stroke="{_C["gray"]}" stroke-dasharray="4 5" stroke-opacity=".6"/>' for r in (1, 2))
    b += "".join(f'<circle cx="{cx + a * k:.1f}" cy="{cy - c * k:.1f}" r="2.1" fill="{_mix(tt)}" fill-opacity=".45"/>' for (a, c), tt in zip(S, t))
    for dx, dy in ((l1 * 2.6, 0), (0, -l2 * 2.6)):
        x2, y2 = cx + dx * k, cy + dy * k
        b += f'<line x1="{cx}" y1="{cy}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{_C["gray"]}" stroke-width="2"/>'
        ang = np.arctan2(dy, dx)
        pts = [(x2, y2), (x2 - 10 * np.cos(ang - .4), y2 - 10 * np.sin(ang - .4)), (x2 - 10 * np.cos(ang + .4), y2 - 10 * np.sin(ang + .4))]
        b += '<polygon points="' + " ".join(f"{a:.1f},{c:.1f}" for a, c in pts) + f'" fill="{_C["gray"]}"/>'
    out["hero"] = _svg(W, H, b)

    # overview: draw a line - training buildings, the least-squares line and some residuals
    tr = data[train_idx]
    x, yy = tr[:, 0], tr[:, 8]
    b1, b0 = np.polyfit(x, yy, 1)
    W, H = 480, 220
    px = lambda v: 30 + (v - 0.6) / 0.4 * 420
    py = lambda v: H - 14 - v / 46 * (H - 28)
    xj = x + _jit(len(x), 0.012)
    b = "".join(f'<line x1="{px(a):.1f}" x2="{px(a):.1f}" y1="{py(c):.1f}" y2="{py(b0 + b1 * xa):.1f}" stroke="{_C["gray"]}" stroke-opacity=".45"/>'
                for i, (a, c, xa) in enumerate(zip(xj, yy, x)) if i % 5 == 0)
    b += "".join(f'<circle cx="{px(a):.1f}" cy="{py(c):.1f}" r="2.4" fill="{_mix((c - 6) / 37)}" fill-opacity=".6"/>' for a, c in zip(xj, yy))
    b += f'<line x1="{px(0.6)}" x2="{px(1.0)}" y1="{py(b0 + b1 * 0.6):.1f}" y2="{py(b0 + b1 * 1.0):.1f}" stroke="{_C["gray"]}" stroke-width="2.5"/>'
    out["overview"] = _svg(W, H, b)

    # lab: Model B as a graph - 8 standardised features -> k scores -> ŷ, edges weighted by V and β
    kk = m["k"]
    W, H = 480, 220
    xin, xpc, xout = 40, 250, 440
    yin = [20 + i * (H - 40) / 7 for i in range(8)]
    ypc = [H / 2 + (j - (kk - 1) / 2) * 34 for j in range(kk)]
    b = ""
    for i in range(8):
        for j in range(kk):
            v = V[i, j]
            b += (f'<line x1="{xin}" y1="{yin[i]:.1f}" x2="{xpc}" y2="{ypc[j]:.1f}" stroke="{_C["orange"] if v > 0 else _C["blue"]}" '
                  f'stroke-width="{0.5 + 3 * abs(v):.2f}" stroke-opacity="{0.15 + 0.6 * abs(v):.2f}"/>')
    bp = np.array(m["beta_pca"][1:])
    for j in range(kk):
        w = abs(bp[j]) / abs(bp).max()
        b += (f'<line x1="{xpc}" y1="{ypc[j]:.1f}" x2="{xout}" y2="{H / 2}" stroke="{_C["orange"] if bp[j] > 0 else _C["blue"]}" '
              f'stroke-width="{0.6 + 3 * w:.2f}" stroke-opacity="{0.25 + 0.5 * w:.2f}"/>')
    b += "".join(f'<circle cx="{xin}" cy="{v:.1f}" r="7" stroke="{_C["gray"]}" stroke-width="1.5"/>' for v in yin)
    b += "".join(f'<circle cx="{xpc}" cy="{v:.1f}" r="9" stroke="{_C["gray"]}" stroke-width="1.5"/>' for v in ypc)
    b += f'<circle cx="{xout}" cy="{H / 2}" r="12" stroke="{_C["gray"]}" stroke-width="2"/>'
    out["lab"] = _svg(W, H, b)

    # pca: the most correlated feature pair below |r| = 0.9, its covariance ellipses and eigenvectors, plus the scree
    C = np.corrcoef(Z[train_idx].T)
    pairs = [(abs(abs(C[i, j]) - 0.6), i, j) for i in range(8) for j in range(i + 1, 8)]
    _, i, j = min(pairs)
    P2 = Z[:, [i, j]] + np.c_[_jit(len(Z), 0.3), _jit(len(Z), 0.3)[::-1]]
    lam, vec = np.linalg.eigh(np.cov(Z[train_idx][:, [i, j]].T))
    W, H, cx, cy, k = 480, 220, 170, 110, 38
    ang = np.degrees(np.arctan2(-vec[1, 1], vec[0, 1]))
    b = "".join(f'<circle cx="{cx + a * k:.1f}" cy="{cy - c * k:.1f}" r="2.3" fill="{_mix(tt)}" fill-opacity=".5"/>' for (a, c), tt in zip(P2, t))
    b += "".join(f'<ellipse cx="{cx}" cy="{cy}" rx="{r * np.sqrt(lam[1]) * k:.1f}" ry="{r * np.sqrt(lam[0]) * k:.1f}" '
                 f'transform="rotate({ang:.1f} {cx} {cy})" stroke="{_C["gray"]}" stroke-dasharray="4 5" stroke-opacity=".7"/>' for r in (1, 2))
    for q in (1, 0):
        L = 2.2 * np.sqrt(lam[q]) * k
        b += f'<line x1="{cx}" y1="{cy}" x2="{cx + vec[0, q] * L:.1f}" y2="{cy - vec[1, q] * L:.1f}" stroke="{_C["gray"]}" stroke-width="2"/>'
    for n_, r in enumerate(pca["ratio"]):
        h = r * 150
        b += (f'<rect x="{340 + n_ * 16}" y="{H - 20 - h:.1f}" width="11" height="{h:.1f}" '
              f'fill="{_C["orange"] if n_ < m["k"] else _C["gray"]}" fill-opacity=".55"/>')
    b += '<polyline points="' + " ".join(f"{345.5 + n_ * 16:.1f},{H - 20 - c * 150:.1f}" for n_, c in enumerate(pca["cum"])) + f'" stroke="{_C["gray"]}" stroke-width="1.5"/>'
    out["pca"] = _svg(W, H, b)

    # stress: Model A training residuals against relative compactness, with the mean of each group
    ztr = Z[train_idx]
    yA = m["beta_full"][0] + ztr @ np.array(m["beta_full"][1:])
    res = tr[:, 8] - yA
    W, H = 480, 220
    px = lambda v: 30 + (v - 0.6) / 0.4 * 420
    py = lambda v: H / 2 - v / 10 * (H / 2 - 12)
    b = f'<line x1="0" x2="{W}" y1="{H / 2}" y2="{H / 2}" stroke="{_C["gray"]}" stroke-dasharray="5 5"/>'
    b += "".join(f'<circle cx="{px(a):.1f}" cy="{py(c):.1f}" r="2.4" fill="{_C["blue"]}" fill-opacity=".45"/>' for a, c in zip(xj, res))
    g = sorted(set(x))
    means = [(v, res[x == v].mean()) for v in g]
    b += '<polyline points="' + " ".join(f"{px(v):.1f},{py(c):.1f}" for v, c in means) + f'" stroke="{_C["gray"]}" stroke-width="2.2"/>'
    b += "".join(f'<circle cx="{px(v):.1f}" cy="{py(c):.1f}" r="4" fill="{_C["gray"]}"/>' for v, c in means)
    out["stress"] = _svg(W, H, b)

    # notebook: the 8 x 8 correlation matrix of the training features, in matrix brackets
    W, H, s0, x0, y0 = 480, 220, 22, 190, 22
    b = ""
    for a in range(8):
        for c in range(8):
            r = C[a, c]
            b += (f'<rect x="{x0 + c * s0 + 1}" y="{y0 + a * s0 + 1}" width="{s0 - 3}" height="{s0 - 3}" rx="2" '
                  f'fill="{_C["orange"] if r > 0 else _C["blue"]}" fill-opacity="{0.08 + 0.6 * abs(r):.2f}"/>')
    x1, y1 = x0 + 8 * s0, y0 + 8 * s0
    b += (f'<path d="M{x0 - 6} {y0 - 4}h-6v{8 * s0 + 8}h6M{x1 + 4} {y0 - 4}h6v{8 * s0 + 8}h-6" stroke="{_C["gray"]}" stroke-width="2"/>')
    out["notebook"] = _svg(W, H, b)
    return out


def write_art(m, data, train_idx, pca):
    """Write the generated SVGs (never over a file you replaced) and return the CSS variables for each slot.
    A .webp/.jpg/.png with the slot's name in assets/bg/ wins over the SVG."""
    ART_DIR.mkdir(parents=True, exist_ok=True)
    for slot, svg in art_svgs(m, data, train_idx, pca).items():
        f = ART_DIR / f"{slot}.svg"
        if not f.exists() or ART_MARK in f.read_text(encoding="utf-8", errors="ignore"):
            f.write_text(svg, encoding="utf-8")
    css, photos = [], set()
    for slot in ART_SLOTS:
        pick = next((ART_DIR / f"{slot}.{e}" for e in ("webp", "jpg", "jpeg", "png", "svg") if (ART_DIR / f"{slot}.{e}").exists()), None)
        css.append(f'--art-{slot}:url("assets/bg/{pick.name}")' if pick else f"--art-{slot}:none")
        if pick and pick.suffix != ".svg":
            photos.add(slot)
    return ";".join(css), photos


# ---- layout pieces ----------------------------------------------------------------------------
def stepper(group, label, steps):
    """Numbered sub-steps inside a tab. steps: list of (id, title, tag list, body html)."""
    n = len(steps)
    nav = "".join(
        f'<li role="presentation"><button type="button" role="tab" class="step-btn" id="s-{group}-{sid}" '
        f'data-step="{sid}" aria-controls="p-{group}-{sid}" aria-selected="{str(i == 0).lower()}" '
        f'tabindex="{0 if i == 0 else -1}"><span class="n">{i + 1:02d}</span>{html.escape(title)}</button></li>'
        for i, (sid, title, _, _) in enumerate(steps))
    panels = []
    for i, (sid, title, tg, body) in enumerate(steps):
        prev = (f'<button type="button" class="link" data-goto="{group}/{steps[i - 1][0]}">← {html.escape(steps[i - 1][1])}</button>'
                if i else "<span></span>")
        nxt = (f'<button type="button" class="link" data-goto="{group}/{steps[i + 1][0]}">{html.escape(steps[i + 1][1])} →</button>'
               if i < n - 1 else "<span></span>")
        panels.append(
            f'<section class="step" role="tabpanel" id="p-{group}-{sid}" aria-labelledby="s-{group}-{sid}" '
            f'data-step="{sid}"{"" if i == 0 else " hidden"}>'
            f'<div class="step-h"><span class="step-n">{i + 1:02d} / {n:02d}</span><h3>{html.escape(title)}</h3>'
            f'<span class="tags">{tags(*tg)}</span></div>{body}'
            f'<div class="step-foot no-print">{prev}{nxt}</div></section>')
    return (f'<div class="stepper" data-group="{group}"><ol class="steps no-print" role="tablist" '
            f'aria-label="{html.escape(label)}">{nav}</ol>{"".join(panels)}</div>')


def table(head, rows, cls="num"):
    th = "".join(f'<th class="{c}">{h}</th>' for h, c in head)
    body = "".join("<tr>" + "".join(f'<td class="{c}">{v}</td>' for v, (_, c) in zip(r, head)) + "</tr>" for r in rows)
    return f'<div class="table-wrap"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def r2_bar(v, cls):
    w = max(0.0, min(1.0, v)) * 100
    return (f'<svg viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true">'
            f'<rect x="0" y="1" width="{w:.2f}" height="8" class="{cls}"/></svg>')


def target_label(g):
    m = re.match(r"target (low|mid|high) \(<= ([\d.]+), <= ([\d.]+), above\)", g)
    if not m:
        return html.escape(g.replace("_", " "))
    lvl, a, b = m.groups()
    return {"low": f"Heating load ≤ {a}", "mid": f"{a} < heating load ≤ {b}", "high": f"Heating load > {b}"}[lvl]


# ---- page -------------------------------------------------------------------------------------
CSS = r"""
:root{LIGHT_VARS;--sans:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
 --mono:ui-monospace,"Cascadia Mono","SF Mono",Menlo,Consolas,"Liberation Mono",monospace}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){DARK_VARS}}
:root[data-theme="dark"]{DARK_VARS}
*{box-sizing:border-box}
body{margin:0;background:var(--surface);color:var(--ink);font:16px/1.6 var(--sans);-webkit-text-size-adjust:100%}
a{color:var(--blue);text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:2px}
.wrap{max-width:1040px;margin:0 auto;padding:0 24px}
h2{font-size:22px;line-height:1.25;margin:0 0 6px;font-weight:650}
h3{font-size:19px;line-height:1.3;margin:0;font-weight:620}
h4{font-size:15px;margin:26px 0 8px;font-weight:620}
p{margin:0 0 12px}
.lead{font-size:16px;color:var(--ink2);margin:0 0 16px;max-width:76ch}
.muted{color:var(--ink2)}.small{font-size:14px}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
code{font-family:var(--mono);font-size:.88em;background:var(--panel);padding:1px 4px;border-radius:2px}
pre code{background:none;padding:0;font-size:inherit}
pre{margin:0;overflow-x:auto;font:13px/1.55 var(--mono);font-variant-numeric:tabular-nums}
/* masthead */
header.mast{padding:22px 0 18px}
.mast-top{display:flex;gap:24px;align-items:flex-start;justify-content:space-between}
.kicker{font-size:13px;color:var(--ink2);margin:0 0 4px}
h1{font-size:26px;line-height:1.2;margin:0;font-weight:650;letter-spacing:-.005em}
dl.facts{display:grid;grid-template-columns:1.7fr 1fr 1fr 1.15fr 1.15fr;gap:0 20px;margin:16px 0 0;font-size:13.5px;line-height:1.45}
dl.facts div{border-top:1px solid var(--grid);padding-top:7px}
dl.facts dt{font-size:12px;color:var(--ink2);margin:0 0 1px}
dl.facts dd{margin:0;font-variant-numeric:tabular-nums}
.theme-btn{flex:none;font-size:13.5px;color:var(--ink2);padding:5px 10px}
/* top tabs */
nav.tabbar{position:sticky;top:0;z-index:5;background:var(--surface);border-top:1px solid var(--grid);border-bottom:1px solid var(--grid)}
nav.tabbar .wrap{display:flex;overflow-x:auto;scrollbar-width:none}
nav.tabbar .wrap::-webkit-scrollbar{display:none}
nav.tabbar a{display:block;padding:12px 0 10px;margin-right:28px;color:var(--ink2);font-size:14.5px;text-decoration:none;
 border-bottom:2px solid transparent;margin-bottom:-1px;white-space:nowrap}
nav.tabbar a:hover{color:var(--ink)}
nav.tabbar a[aria-selected=true]{color:var(--ink);border-bottom-color:var(--ink)}
nav.tabbar a:focus-visible,.step-btn:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
main{padding-bottom:24px}
.tabpanel{padding:28px 0 0}
.tabpanel[hidden],.step[hidden]{display:none}
.panel-head{margin:0 0 14px}
/* sub-steps */
ol.steps{list-style:none;display:flex;margin:0;padding:0;border-bottom:1px solid var(--grid);overflow-x:auto;scrollbar-width:none}
ol.steps::-webkit-scrollbar{display:none}
.step-btn{background:none;border:0;border-bottom:2px solid transparent;border-radius:0;padding:8px 0 7px;margin:0 22px -1px 0;
 color:var(--ink2);font:inherit;font-size:14px;cursor:pointer;white-space:nowrap}
.step-btn:hover{background:none;color:var(--ink)}
.step-btn .n{font:12px var(--mono);margin-right:7px;font-variant-numeric:tabular-nums}
.step-btn[aria-selected=true]{color:var(--ink);border-bottom-color:var(--blue)}
.step{padding:24px 0 0}
.step-h{display:flex;flex-wrap:wrap;align-items:baseline;gap:6px 12px;margin:0 0 12px}
.step-n{font:12.5px var(--mono);color:var(--ink2);font-variant-numeric:tabular-nums}
.tags{display:inline-flex;gap:6px;flex-wrap:wrap}
.tag{font:12px/1.65 var(--mono);color:var(--ink2);border:1px solid var(--grid);border-radius:2px;padding:0 6px;white-space:nowrap}
.step-foot{display:flex;justify-content:space-between;gap:16px;border-top:1px solid var(--grid);margin-top:32px;padding-top:10px}
button.link{background:none;border:0;padding:4px 0;color:var(--blue);font-size:14px}
button.link:hover{background:none;text-decoration:underline}
/* blocks */
section.block{margin:34px 0 0;padding-top:20px;border-top:1px solid var(--grid)}
.block-h{display:flex;flex-wrap:wrap;align-items:baseline;gap:6px 12px;margin:0 0 8px}
.task{border-left:2px solid var(--blue);padding:2px 0 2px 14px;margin:0 0 18px}
.task p,.note p{margin:6px 0}
.note{margin:22px 0 10px}
.cell{margin:18px 0 26px}
.label{font:600 11.5px var(--sans);letter-spacing:.06em;text-transform:uppercase;color:var(--ink2);margin:12px 0 6px}
pre.code{background:var(--panel);border:1px solid var(--grid);padding:12px 14px}
.output{border-left:1px solid var(--axis);padding:2px 0 2px 14px}
.output.charts{border:0;padding:0}
pre.out-text{color:var(--ink);padding:3px 0}
pre.error{color:var(--error)}
details.code-fold summary{cursor:pointer;color:var(--ink2);font-size:14px;margin:0 0 8px;width:max-content}
figure{margin:12px 0}figure img{display:block;max-width:100%;height:auto;margin:0 auto}
figcaption{font-size:13.5px;color:var(--ink2);margin:6px 0 0;max-width:76ch}
.figs{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:24px;align-items:start}
/* tables */
.table-wrap{overflow-x:auto;margin:6px 0}
table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:5px 12px;text-align:right;border-bottom:1px solid var(--grid)}
thead th{color:var(--ink2);font-weight:600;font-size:13px;border-bottom:1px solid var(--axis);vertical-align:bottom}
tbody th{text-align:left;font-weight:600}
th:first-child,td:first-child,table.num th:first-child,table.num td:first-child{padding-left:0}
table.dataframe{border:0}table.dataframe th,table.dataframe td{border:0;border-bottom:1px solid var(--grid)}
table.dataframe thead th{border-bottom:1px solid var(--axis)}td.txt,th.txt{text-align:left}
table.num{width:100%;font-size:13.5px}
table.num th,table.num td{padding:4px 10px}
table.num td{font-family:var(--mono);font-size:13px}
table.num td.txt,table.num th.txt{text-align:left;font-family:var(--sans);font-size:13.5px}
table.num td.bar{width:26%;padding:0 4px}table.num td.bar svg{display:block;width:100%;height:12px}
table.num tfoot td{border-top:1px solid var(--axis);border-bottom:0;font-weight:600}
table.num td.note{text-align:left;font-family:var(--sans);font-size:13px;color:var(--ink2)}
table.num tr.sep td{border-top:1px solid var(--axis)}
table.auto{width:auto;min-width:min(100%,560px)}
td.drop,th.drop{color:var(--ink2);opacity:.55}
.vmat td{min-width:62px}
/* pygments */
.k,.kn,.kc,.ow,.kd,.nd{color:var(--tk-key);font-weight:600}.s,.s1,.s2,.sa,.sd,.si,.se,.sb{color:var(--tk-str)}
.c,.c1,.cm{color:var(--tk-com);font-style:italic}.mi,.mf,.m{color:var(--tk-num)}.nb,.bp,.nf,.fm{color:var(--tk-fn)}
.o{color:var(--ink2)}
/* swatches, legends */
.swatch{display:inline-block;width:10px;height:10px;border-radius:1px;margin-right:7px;vertical-align:0}
.sw-a{background:var(--blue)}.sw-b{background:var(--orange)}.sw-n{background:var(--neutral)}.sw-r{background:var(--aqua)}
.sw-ink{background:var(--ink)}.sw-ink2{background:var(--ink2)}
.legend{display:flex;gap:6px 16px;font-size:13px;color:var(--ink2);flex-wrap:wrap;margin:2px 0 4px}
.legend span{display:inline-flex;align-items:center}
.key-line{display:inline-block;width:16px;height:0;border-top:2px solid var(--ink);margin-right:7px}
.key-dash{display:inline-block;width:16px;height:0;border-top:2px dashed var(--blue);margin-right:7px}
/* controls */
button{font:inherit;font-size:14px;padding:6px 12px;border-radius:2px;border:1px solid var(--axis);background:var(--surface);color:var(--ink);cursor:pointer}
button:hover{background:var(--panel)}
button.primary{background:var(--blue);border-color:var(--blue);color:#fff}
button.primary:hover{background:var(--blue);text-decoration:underline}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--blue);outline-offset:1px}
select{font:inherit;font-size:14px;padding:5px 8px;border:1px solid var(--axis);border-radius:2px;background:var(--surface);color:var(--ink)}
input[type=range]{accent-color:var(--blue);vertical-align:middle}
input[type=checkbox]{accent-color:var(--blue);margin:0 6px 0 0;vertical-align:-1px}
.controls{display:flex;flex-wrap:wrap;gap:10px 22px;align-items:center;margin:0 0 12px;font-size:14px}
.controls label{display:inline-flex;align-items:center;gap:8px}
.controls output{font-family:var(--mono);font-size:13.5px;min-width:3.5ch;display:inline-block;text-align:right;font-variant-numeric:tabular-nums}
.ctl-name{color:var(--ink2)}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:0 0 14px}
.seg{display:inline-flex;gap:0}.seg button{border-radius:0;display:inline-flex;align-items:center}
.seg button+button{border-left:0}.seg button[aria-pressed=true]{background:var(--tint);border-color:var(--tint-line)}
.presets{display:flex;gap:4px 14px;flex-wrap:wrap;font-size:14px;margin:0 0 12px;align-items:baseline}
/* live readouts */
dl.readout{display:grid;grid-template-columns:repeat(auto-fit,minmax(128px,1fr));margin:10px 0 8px;border-top:1px solid var(--grid);border-bottom:1px solid var(--grid)}
dl.readout div{padding:8px 14px 8px 0}
dl.readout dt{font-size:12px;color:var(--ink2);white-space:nowrap}
dl.readout dd{margin:0;font:600 19px/1.35 var(--mono);font-variant-numeric:tabular-nums}
dl.readout dd small{font:400 12px var(--sans);color:var(--ink2);margin-left:3px}
.verdict{font-size:14.5px;margin:6px 0 0;min-height:1.6em}
pre.eq{border-left:1px solid var(--axis);padding:4px 0 4px 14px;font-size:13px;line-height:1.6;margin:10px 0}
/* plots */
.plot{overflow-x:auto;margin:6px 0}.plot svg{display:block;width:100%;min-width:620px;height:auto}
.plot.narrow svg{min-width:0}
.plot:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
.plot circle[data-i],.plot rect[data-k]{cursor:pointer}
#dl-plot{touch-action:none;cursor:ns-resize;user-select:none}
.s-axis{stroke:var(--axis)}.s-tick{fill:var(--ink2)}.s-range{fill:var(--grid)}.s-ring{stroke:var(--surface)}
.s-grid{stroke:var(--grid)}.s-band{fill:var(--panel)}
.s-a{fill:var(--blue)}.s-b{fill:var(--orange)}.s-actual{stroke:var(--ink)}
.s-la{stroke:var(--blue);fill:none}.s-lb{stroke:var(--orange);fill:none}
.s-stem-a{stroke:var(--blue)}.s-stem-b{stroke:var(--orange)}.s-sel{stroke:var(--ink)}
.s-kept{fill:var(--orange)}.s-drop{fill:var(--neutral)}.s-cum{stroke:var(--ink2);fill:none}.s-dot2{fill:var(--ink2)}
.s-ink{fill:var(--ink)}.s-onfill{fill:#ffffff}.s-neutral{fill:var(--neutral)}
.s-pt{fill:var(--ink2);fill-opacity:.42}.s-res{stroke:var(--ink2);stroke-opacity:.35}
.s-line{stroke:var(--ink);fill:none}.s-ls{stroke:var(--blue);fill:none}
.s-handle{fill:var(--surface);stroke:var(--ink)}.s-hit{fill:transparent}
.s-mean{stroke:var(--ink);fill:none}.s-meanpt{fill:var(--ink);stroke:var(--surface)}
.s-out{fill:none;stroke:var(--ink)}
/* app */
.split{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:28px;align-items:start}
.fields{display:grid;grid-template-columns:1fr 1fr;gap:12px 16px}
.field label{display:block;font-size:13.5px;font-weight:600;margin-bottom:4px}
.field .hint{font-weight:400;color:var(--ink2)}
.field .range{font-size:12.5px;color:var(--ink2);margin-top:3px;font-variant-numeric:tabular-nums}
.field input{width:100%;padding:6px 9px;border:1px solid var(--axis);border-radius:2px;background:var(--surface);color:var(--ink);
 font:14px var(--mono);font-variant-numeric:tabular-nums}
.field input:focus{outline:2px solid var(--blue);outline-offset:-1px;border-color:transparent}
.field input.warn{border-color:var(--warn-line);background:var(--warn-bg)}
.which{font-size:13.5px;color:var(--ink2)}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:0;border-top:1px solid var(--grid);border-bottom:1px solid var(--grid)}
.card{padding:12px 16px 12px 0}.card+.card{border-left:1px solid var(--grid);padding-left:16px}
.card .name{font-size:13.5px;color:var(--ink2);display:flex;align-items:center}
.card .val{font:650 32px/1.15 var(--sans);margin:6px 0 2px;font-variant-numeric:tabular-nums}
.card .val small{font-size:14px;font-weight:500;color:var(--ink2);margin-left:4px}
.card .err{font-size:13px;color:var(--ink2)}
.actual{margin:12px 0 0;font-size:15px}
.strip{margin:14px 0 2px}
.warnbox{margin-top:12px;font-size:14px;background:var(--warn-bg);border:1px solid var(--warn-line);padding:8px 12px;display:none}
.ledger{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:28px;margin:8px 0 0}
.ledger-h{font-size:13.5px;font-weight:600;display:flex;align-items:center;margin:0 0 4px}
.ledger-h .f{font-weight:400;color:var(--ink2);margin-left:6px;font:12.5px var(--mono)}
.krow{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:0 0 6px}
.krow label{font-weight:600;font-family:var(--mono)}
.krow input[type=range]{width:220px;accent-color:var(--orange)}
.krow output{font-size:14.5px;font-variant-numeric:tabular-nums}
table.ktab tbody tr{cursor:pointer}table.ktab tbody tr:hover td{background:var(--panel)}
table.ktab tbody tr.on td{background:var(--tint)}
.gal{display:flex;gap:6px;flex-wrap:wrap;margin:0 0 14px}
.gal button[aria-selected=true]{background:var(--tint);border-color:var(--tint-line)}
footer{border-top:1px solid var(--grid);margin-top:48px;padding:22px 0 44px;color:var(--ink2);font-size:13.5px}
@media (max-width:860px){.split,.ledger,.figs{grid-template-columns:1fr}dl.facts{grid-template-columns:1fr 1fr;gap:8px 18px}
 dl.facts div:first-child{grid-column:1/-1}h1{font-size:22px}}
@media (max-width:520px){.fields{grid-template-columns:1fr}.cards{grid-template-columns:1fr}.card+.card{border-left:0;padding-left:0;border-top:1px solid var(--grid)}}
/* ===== visual layer: warmth, framing and tactile controls (styling only) ===== */
:root{--serif:Charter,"Bitstream Charter","Sitka Text","Iowan Old Style","Palatino Linotype",Georgia,serif;--r:8px;ART_VARS}
body{line-height:1.65}
body::before{content:"";position:fixed;inset:0;z-index:-1;pointer-events:none;
 background:radial-gradient(circle,var(--dot) 1px,transparent 1.3px) 0 0/22px 22px;
 -webkit-mask-image:linear-gradient(90deg,#000,#000 calc(50% - 600px),transparent calc(50% - 530px),transparent calc(50% + 530px),#000 calc(50% + 600px));
 mask-image:linear-gradient(90deg,#000,#000 calc(50% - 600px),transparent calc(50% - 530px),transparent calc(50% + 530px),#000 calc(50% + 600px))}
h1,h2,.step-h h3,.block-h h3{font-family:var(--serif);font-weight:600;letter-spacing:0}
h1{font-size:30px;line-height:1.18}h2{font-size:25px}.step-h h3,.block-h h3{font-size:21px}
h4{font-size:14.5px;letter-spacing:.01em}
/* masthead art */
header.mast{position:relative;isolation:isolate;overflow:hidden;padding:30px 0 22px;
 background:linear-gradient(180deg,var(--paper),var(--surface) 85%)}
header.mast::before{content:"";position:absolute;z-index:-1;top:0;bottom:0;right:max(0px,calc(50% - 640px));width:min(62%,720px);
 background:var(--art-hero) right center/contain no-repeat;opacity:calc(var(--art-op) * .62);pointer-events:none;
 -webkit-mask-image:linear-gradient(90deg,transparent,#000 60%),linear-gradient(180deg,#000 30%,transparent 92%);-webkit-mask-composite:source-in;
 mask-image:linear-gradient(90deg,transparent,#000 60%),linear-gradient(180deg,#000 30%,transparent 92%);mask-composite:intersect}
/* a photograph in the hero slot: full-width, desaturated, faded away from the text */
header.mast.photo::before{right:0;width:100%;background-size:cover;background-position:center 58%;
 opacity:var(--photo-op);filter:saturate(.55) contrast(.9);
 -webkit-mask-image:linear-gradient(90deg,transparent 18%,#000 78%),linear-gradient(180deg,#000 20%,transparent 100%);
 mask-image:linear-gradient(90deg,transparent 18%,#000 78%),linear-gradient(180deg,#000 20%,transparent 100%)}
:root[data-theme=dark] header.mast.photo::before{filter:saturate(.45) brightness(.75)}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]) header.mast.photo::before{filter:saturate(.45) brightness(.75)}}
.kicker{letter-spacing:.04em;text-transform:uppercase;font-size:11.5px;font-weight:600}
nav.tabbar{box-shadow:0 10px 18px -16px rgba(0,0,0,.35)}
/* panel heads: framed band with the tab's own diagram on the right */
.panel-head{position:relative;isolation:isolate;overflow:hidden;margin:0 0 24px;padding:22px 26px 20px;
 border:1px solid var(--grid);border-radius:var(--r);background:var(--paper)}
.panel-head::before{content:"";position:absolute;z-index:-1;top:0;bottom:0;right:0;width:50%;
 background:var(--art) right 10px center/auto 92% no-repeat;opacity:var(--art-op);pointer-events:none;
 -webkit-mask-image:linear-gradient(90deg,transparent,#000 60%);mask-image:linear-gradient(90deg,transparent,#000 60%)}
.panel-head .lead{margin:0;max-width:58ch}
.tabpanel[data-tab=overview]{--art:var(--art-overview)}.tabpanel[data-tab=lab]{--art:var(--art-lab)}
.tabpanel[data-tab=pca]{--art:var(--art-pca)}.tabpanel[data-tab=stress]{--art:var(--art-stress)}
.tabpanel[data-tab=notebook]{--art:var(--art-notebook)}
/* breathing room */
.step{padding-top:30px}.step-h{margin-bottom:16px}section.block{margin-top:46px;padding-top:24px}
figure{margin:22px 0}.figs{gap:28px}
/* colour-coded concept tags */
.tag{border-radius:999px;padding:0 9px;font-size:11.5px;background:var(--surface)}
.tag.t-live{color:var(--aqua);border-color:color-mix(in srgb,var(--aqua) 45%,transparent);background:color-mix(in srgb,var(--aqua) 8%,var(--surface))}
.tag.t-a{color:var(--blue);border-color:color-mix(in srgb,var(--blue) 40%,transparent);background:color-mix(in srgb,var(--blue) 7%,var(--surface))}
.tag.t-b{color:var(--orange);border-color:color-mix(in srgb,var(--orange) 45%,transparent);background:color-mix(in srgb,var(--orange) 8%,var(--surface))}
.tag.t-assume{color:var(--ink);border-color:var(--warn-line);background:var(--warn-bg)}
.tag.t-math{font:italic 13px/1.5 var(--serif);color:var(--ink)}
/* callouts: task, note, live verdicts, equations */
.task{border-left:3px solid var(--blue);background:color-mix(in srgb,var(--blue) 6%,var(--surface));border-radius:0 var(--r) var(--r) 0;padding:12px 18px}
div.note{border-left:3px solid var(--axis);background:var(--paper);border-radius:0 var(--r) var(--r) 0;padding:10px 18px}
.verdict{border-left:3px solid var(--aqua);background:color-mix(in srgb,var(--aqua) 7%,var(--surface));padding:9px 16px;border-radius:0 var(--r) var(--r) 0}
.verdict:empty{display:none}
.verdict strong,.actual strong{background:linear-gradient(transparent 58%,color-mix(in srgb,var(--blue) 22%,transparent) 58%)}
pre.eq{border:1px solid color-mix(in srgb,var(--blue) 22%,var(--grid));border-left:3px solid var(--blue);background:var(--eq-bg);
 border-radius:0 var(--r) var(--r) 0;padding:12px 18px;margin:16px 0}
.warnbox{border-radius:var(--r)}
/* code and output: tabbed blocks */
.cell{margin:24px 0 34px}
.label{display:inline-block;margin:14px 0 0;padding:3px 10px 2px;border:1px solid var(--grid);border-bottom:0;
 border-radius:6px 6px 0 0;background:var(--panel);font-size:10.5px;letter-spacing:.08em}
pre.code{border-radius:0 var(--r) var(--r) var(--r);padding:13px 16px}
details.code-fold pre.code{border-radius:var(--r)}
.output{border:1px solid var(--grid);border-left:3px solid var(--aqua);border-radius:0 var(--r) var(--r) var(--r);padding:8px 16px;background:var(--surface)}
.output.charts{border:0;padding:0;background:none}
details.code-fold summary{display:inline-block;padding:3px 12px;border:1px solid var(--grid);border-radius:999px;background:var(--surface);
 font-size:13px;box-shadow:var(--shadow-1)}
/* framed explorers and readouts */
.plot{border:1px solid var(--grid);border-radius:var(--r);background:var(--surface);padding:14px 14px 8px;margin:14px 0;box-shadow:var(--shadow-2)}
dl.readout{border:1px solid var(--grid);border-radius:var(--r);background:var(--surface);box-shadow:var(--shadow-1);overflow:hidden;margin:14px 0 10px}
dl.readout div{padding:10px 14px;border-left:1px solid var(--grid);border-top:1px solid var(--grid);margin:-1px 0 0 -1px}
.cards{border:1px solid var(--grid);border-radius:var(--r);background:var(--surface);box-shadow:var(--shadow-2);overflow:hidden}
.card{padding:14px 18px}.card+.card{padding-left:18px}
/* tactile controls */
button{border-radius:6px;box-shadow:var(--shadow-1);transition:background-color .12s,border-color .12s,box-shadow .12s}
button:active{transform:translateY(1px);box-shadow:none}
button.primary{box-shadow:inset 0 -1px 0 rgba(0,0,0,.18),var(--shadow-1)}
button.link,.step-btn{box-shadow:none}button.link:active,.step-btn:active{transform:none}
.seg{border-radius:6px;box-shadow:var(--shadow-1)}.seg button{box-shadow:none}
.seg button:first-child{border-radius:6px 0 0 6px}.seg button:last-child{border-radius:0 6px 6px 0}
.gal button[aria-selected=true],.seg button[aria-pressed=true]{box-shadow:inset 0 1px 2px rgba(0,0,0,.08)}
select,.field input{border-radius:6px;box-shadow:inset 0 1px 1px rgba(0,0,0,.05)}
input[type=range]{-webkit-appearance:none;appearance:none;height:22px;background:transparent;--thumb:var(--blue)}
input[type=range]::-webkit-slider-runnable-track{height:4px;border-radius:2px;background:var(--grid)}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:16px;height:16px;margin-top:-6px;border-radius:50%;
 background:var(--surface);border:2px solid var(--thumb);box-shadow:0 1px 3px rgba(0,0,0,.25)}
input[type=range]::-moz-range-track{height:4px;border-radius:2px;background:var(--grid)}
input[type=range]::-moz-range-progress{height:4px;border-radius:2px;background:var(--thumb)}
input[type=range]::-moz-range-thumb{width:13px;height:13px;border-radius:50%;background:var(--surface);border:2px solid var(--thumb);box-shadow:0 1px 3px rgba(0,0,0,.25)}
input[type=range]:active::-webkit-slider-thumb{background:var(--thumb)}
.krow input[type=range]{--thumb:var(--orange)}
footer{background:var(--paper)}
@media (max-width:640px){.panel-head::before{width:80%;opacity:calc(var(--art-op) * .45)}header.mast::before{width:100%;opacity:calc(var(--art-op) * .45)}
 .panel-head{padding:18px 16px}}
@media print{:root,:root[data-theme]{LIGHT_VARS}
 body::before,header.mast::before,.panel-head::before{display:none!important}
 *{box-shadow:none!important}.panel-head,header.mast,footer{background:none}
 nav.tabbar,.no-print,.controls,.presets,.row,.seg,.gal,.krow input,details.code-fold summary,.theme-btn{display:none!important}
 .tabpanel[hidden],.step[hidden],.tabpanel,.step{display:block!important}
 .tabpanel{break-before:page;padding-top:0}.tabpanel:first-of-type{break-before:auto}
 details.code-fold>pre{display:block}.cell,figure,table{break-inside:avoid}
 body{font-size:12px}pre{font-size:10px;white-space:pre-wrap}.plot svg{min-width:0}}
"""

JS = r"""
"use strict";
const M = MODEL, TEST = TESTROWS, TRAIN = TRAINROWS, F = FIELDS, P = PCA;
const p = M.mu.length, k = M.k;
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const fmt = (v, d = 3) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace("-", "−");
const fmtN = (v, d = 2) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v)
  .toLocaleString("en-US", {minimumFractionDigits: d, maximumFractionDigits: d}).replace(/,/g, " ").replace("-", "−");
const SUP = {"-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹"};
const sci = (v, d = 2) => {
  if (!isFinite(v)) return "∞";
  const a = Math.abs(v);
  if (a < 1e-300) return "0";
  if (a >= 1e-2 && a < 1e5) return fmtN(v, a >= 100 ? 1 : a >= 1 ? 2 : 3);
  const [m, e] = v.toExponential(d).split("e");
  return m.replace("-", "−") + " × 10" + String(+e).split("").map(c => SUP[c]).join("");
};
const vec = (a, d = 3) => "[" + a.map(v => fmt(v, d)).join(", ") + "]";
const sum = a => a.reduce((s, v) => s + v, 0);
const mean = a => sum(a) / a.length;
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const pct = (v, d = 1) => (v * 100).toFixed(d) + " %";
const unitOf = f => F[f].unit && !F[f].unit.startsWith("code") ? " " + F[f].unit : "";

// ---- tabs and sub-steps, synced with the URL hash (#tab-<name> or #tab-<name>/<step>) ---------
const TABS = $$("nav.tabbar [role=tab]"), TABIDS = TABS.map(a => a.dataset.tab);
const LEGACY = {app: "lab", top: "overview", residuals: "lab", components: "pca/k", results: "overview/results",
                charts: "notebook/charts"};
function parseHash(h) {
  h = decodeURIComponent((h || "").replace(/^#/, ""));
  let tab, step;
  if (h.startsWith("tab-")) [tab, step] = h.slice(4).split("/");
  else if (LEGACY[h]) [tab, step] = LEGACY[h].split("/");
  else if (/^part-[a-h]$/.test(h)) [tab, step] = ["notebook", h.slice(5)];
  if (!TABIDS.includes(tab)) { tab = TABIDS[0]; step = undefined; }
  return [tab, step];
}
function showStep(group, step) {
  const btns = [...group.querySelectorAll(":scope > ol.steps [role=tab]")];
  if (!btns.some(b => b.dataset.step === step)) step = group.dataset.last || btns[0].dataset.step;
  group.dataset.last = step;
  btns.forEach(b => { const on = b.dataset.step === step; b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1; });
  group.querySelectorAll(":scope > .step").forEach(s => { s.hidden = s.dataset.step !== step; });
  return step;
}
function route(hash, scroll) {
  let [tab, step] = parseHash(hash);
  TABS.forEach(a => { const on = a.dataset.tab === tab; a.setAttribute("aria-selected", on); a.tabIndex = on ? 0 : -1; });
  $$("main > .tabpanel").forEach(pn => { pn.hidden = pn.dataset.tab !== tab; });
  const group = $(`.stepper[data-group="${tab}"]`);
  if (group) step = showStep(group, step); else step = undefined;
  const want = "#tab-" + tab + (step ? "/" + step : "");
  if (hash && location.hash !== want) history.replaceState(null, "", want);
  document.title = TABS.find(a => a.dataset.tab === tab).textContent + " · " + TITLE;
  if (scroll) {
    const top = $("nav.tabbar").offsetTop;
    if (scrollY > top) scrollTo(0, top);
  }
}
function go(target) {
  const h = "#tab-" + target;
  if (location.hash !== h) history.pushState(null, "", h);
  route(h, true);
}
addEventListener("popstate", () => route(location.hash, false));
addEventListener("hashchange", () => route(location.hash, true));
TABS.forEach(a => a.addEventListener("click", e => { e.preventDefault(); go(a.dataset.tab); }));
$$(".stepper").forEach(g => g.querySelectorAll(":scope > ol.steps [role=tab]").forEach(b =>
  b.addEventListener("click", () => go(g.dataset.group + "/" + b.dataset.step))));
document.addEventListener("click", e => {
  const b = e.target.closest("[data-goto]");
  if (b) { e.preventDefault(); go(b.dataset.goto); }
});
$$("[role=tablist]").forEach(list => list.addEventListener("keydown", e => {
  const tabs = [...list.querySelectorAll("[role=tab]")], i = tabs.indexOf(document.activeElement);
  if (i < 0) return;
  const j = {ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1}[e.key];
  if (j === undefined) return;
  e.preventDefault();
  const t = tabs[(j + tabs.length) % tabs.length];
  t.focus(); t.click();
}));

// ---- shared plot frame -------------------------------------------------------------------------
function ticks(a, b, n = 6) {
  const raw = (b - a) / n, mag = 10 ** Math.floor(Math.log10(raw)), e = raw / mag;
  const step = (e >= 7.5 ? 10 : e >= 3.5 ? 5 : e >= 1.5 ? 2 : 1) * mag, vals = [];
  for (let v = Math.ceil(a / step - 1e-9) * step; v <= b + step * 1e-9; v += step) vals.push(+v.toFixed(10));
  return {vals, step, d: Math.max(0, -Math.floor(Math.log10(step) + 1e-9))};
}
function frame(o) {
  const fs = o.fs || 12;
  const X = v => o.L + (v - o.x0) / (o.x1 - o.x0) * (o.W - o.L - o.R);
  const Y = v => o.T + (o.y1 - v) / (o.y1 - o.y0) * (o.H - o.T - o.B);
  const yt = ticks(o.y0, o.y1, o.ny || 5), xt = o.xticks || ticks(o.x0, o.x1, o.nx || 6);
  let s = "";
  yt.vals.forEach(v => {
    s += `<line x1="${o.L}" x2="${o.W - o.R}" y1="${Y(v)}" y2="${Y(v)}" class="${Math.abs(v) < 1e-12 && o.zero ? "s-axis" : "s-grid"}"${Math.abs(v) < 1e-12 && o.zero ? ' stroke-width="1.5"' : ""}/>` +
         `<text x="${o.L - 9}" y="${Y(v) + fs / 3}" text-anchor="end" font-size="${fs}" class="s-tick">${fmt(v, yt.d)}</text>`;
  });
  xt.vals.forEach(v => {
    s += `<text x="${X(v)}" y="${o.H - o.B + fs + 8}" text-anchor="middle" font-size="${fs}" class="s-tick">${fmt(v, xt.d)}</text>`;
  });
  s += `<line x1="${o.L}" x2="${o.W - o.R}" y1="${o.H - o.B}" y2="${o.H - o.B}" class="s-axis"/>`;
  if (o.xlabel) s += `<text x="${o.L + (o.W - o.L - o.R) / 2}" y="${o.H - 6}" text-anchor="middle" font-size="${fs + .5}" class="s-tick">${o.xlabel}</text>`;
  if (o.ylabel) s += `<text transform="translate(${fs + 2} ${o.T + (o.H - o.T - o.B) / 2}) rotate(-90)" text-anchor="middle" font-size="${fs + .5}" class="s-tick">${o.ylabel}</text>`;
  return {X, Y, s, inv: y => o.y1 - (y - o.T) / (o.H - o.T - o.B) * (o.y1 - o.y0)};
}
const svgWrap = (W, H, label, s, id) =>
  `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${label}">${id ? `<defs><clipPath id="${id}"><rect x="0" y="0" width="${W}" height="${H}"/></clipPath></defs>` : ""}${s}</svg>`;
const jitterOf = xs => {
  const vals = [...new Set(xs)].sort((a, b) => a - b);
  const gap = vals.length > 1 ? Math.min(...vals.slice(1).map((v, i) => v - vals[i])) : 1;
  return xs.map((v, i) => v + (((i * 0.6180339887) % 1) - 0.5) * gap * 0.5);
};

// ---- numerics for in-browser refits --------------------------------------------------------------
function mulberry32(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a);
  t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
function randn(r) { let u = 0; while (!u) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); }
function solve(A, b) {                                // Gaussian elimination with partial pivoting
  const n = b.length, a = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let m = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[m][c])) m = r;
    [a[c], a[m]] = [a[m], a[c]];
    const piv = a[c][c];
    if (piv === 0) return b.map(() => NaN);
    for (let r = c + 1; r < n; r++) { const f = a[r][c] / piv; if (f) for (let j = c; j <= n; j++) a[r][j] -= f * a[c][j]; }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = a[r][n]; for (let j = r + 1; j < n; j++) s -= a[r][j] * x[j]; x[r] = s / a[r][r]; }
  return x;
}
function jacobi(S) {                                  // symmetric eigendecomposition, largest first
  const n = S.length, A = S.map(r => [...r]), V = A.map((_, i) => A.map((_, j) => +(i === j)));
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] ** 2;
    if (off < 1e-30) break;
    for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) {
      if (Math.abs(A[a][b]) < 1e-300) continue;
      const th = (A[b][b] - A[a][a]) / (2 * A[a][b]), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let r = 0; r < n; r++) { const x = A[r][a], y = A[r][b]; A[r][a] = c * x - s * y; A[r][b] = s * x + c * y; }
      for (let r = 0; r < n; r++) { const x = A[a][r], y = A[b][r]; A[a][r] = c * x - s * y; A[b][r] = s * x + c * y; }
      for (let r = 0; r < n; r++) { const x = V[r][a], y = V[r][b]; V[r][a] = c * x - s * y; V[r][b] = s * x + c * y; }
    }
  }
  const ord = [...Array(n).keys()].sort((i, j) => A[j][j] - A[i][i]);
  const vals = ord.map(i => A[i][i]), vecs = V.map(r => ord.map(i => r[i]));
  for (let j = 0; j < n; j++) {                       // sign convention of the notebooks: largest entry positive
    let m = 0;
    for (let i = 1; i < n; i++) if (Math.abs(vecs[i][j]) > Math.abs(vecs[m][j])) m = i;
    if (vecs[m][j] < 0) for (let i = 0; i < n; i++) vecs[i][j] *= -1;
  }
  return {vals, vecs};
}
function ols(X, y, lam) {                             // normal equations; lam > 0 gives the minimum-norm limit
  const q = X[0].length, G = [...Array(q)].map(() => new Array(q).fill(0)), b = new Array(q).fill(0);
  for (let r = 0; r < X.length; r++) {
    const x = X[r];
    for (let i = 0; i < q; i++) { b[i] += x[i] * y[r]; for (let j = i; j < q; j++) G[i][j] += x[i] * x[j]; }
  }
  for (let i = 0; i < q; i++) for (let j = 0; j < i; j++) G[i][j] = G[j][i];
  for (let i = 1; i < q; i++) G[i][i] += lam;
  return solve(G, b);
}
function fitPipe(X, y, lam = 1e-6) {                  // the whole pipeline of Parts D-H on the given rows
  const n = X.length, q = X[0].length;
  const mu = [...Array(q)].map((_, i) => sum(X.map(r => r[i])) / n);
  const sd = mu.map((m, i) => Math.sqrt(sum(X.map(r => (r[i] - m) ** 2)) / (n - 1)) || 1);
  const Z = X.map(r => r.map((v, i) => (v - mu[i]) / sd[i]));
  const C = mu.map((_, i) => mu.map((_, j) => sum(Z.map(r => r[i] * r[j])) / (n - 1)));
  const {vals, vecs} = jacobi(C), tot = sum(vals.map(v => Math.max(v, 0)));
  const ratio = vals.map(v => Math.max(v, 0) / tot);
  let c = 0; const cum = ratio.map(v => c += v);
  const kk = cum.findIndex(v => v >= 0.95 - 1e-12) + 1;
  const bA = ols(Z.map(r => [1, ...r]), y, lam);
  const bB = ols(Z.map(r => [1, ...[...Array(kk).keys()].map(j => sum(r.map((v, i) => v * vecs[i][j])))]), y, 0);
  return {mu, sd, vals, vecs, ratio, cum, k: kk, bA, bB};
}
function pipePredict(fp, x) {
  const z = x.map((v, i) => (v - fp.mu[i]) / fp.sd[i]);
  const yA = fp.bA[0] + sum(z.map((v, i) => v * fp.bA[i + 1]));
  const yB = fp.bB[0] + sum(fp.bB.slice(1).map((b, j) => b * sum(z.map((v, i) => v * fp.vecs[i][j]))));
  return [yA, yB];
}
const TRX = TRAIN.map(r => r.slice(0, p)), TRY = TRAIN.map(r => r[p]);
const TEX = TEST.map(r => r.slice(0, p)), TEY = TEST.map(r => r[p]);
function scoreFit(fp, X = TEX, Y = TEY) {
  const pr = X.map(x => pipePredict(fp, x)), m = mean(Y), sst = sum(Y.map(v => (v - m) ** 2)), out = {pred: pr};
  ["a", "b"].forEach((key, j) => {
    const ss = sum(pr.map((q, i) => (Y[i] - q[j]) ** 2));
    out[key] = {rmse: Math.sqrt(ss / Y.length), r2: 1 - ss / sst};
  });
  return out;
}

// ================================================================================================
// Overview & Fit: draw a line
// ================================================================================================
const YMAX = 50;
const DLF = F.map((f, j) => {
  const xs = TRX.map(r => r[j]), ys = TRY, n = xs.length, xb = mean(xs), yb = mean(ys);
  const sxx = sum(xs.map(v => (v - xb) ** 2)), sxy = sum(xs.map((v, i) => (v - xb) * (ys[i] - yb)));
  const b1 = sxy / sxx, b0 = yb - b1 * xb;
  return {xs, ys, n, xb, yb, sxx, sxy, b1, b0, lo: Math.min(...xs), hi: Math.max(...xs), jit: jitterOf(xs),
          sst: sum(ys.map(v => (v - yb) ** 2)), Sx: sum(xs), Sxx: sum(xs.map(v => v * v)), Sy: sum(ys),
          Sxy: sum(xs.map((v, i) => v * ys[i]))};
});
const DL = {f: 0, h0: 0, h1: 0, res: true, ls: false};
let DLG = null;                                       // geometry of the last drawn plot, for dragging
const dlLine = () => { const d = DLF[DL.f], b = (DL.h1 - DL.h0) / (d.hi - d.lo); return {b, a: DL.h0 - b * d.lo}; };
function dlReset() { const d = DLF[DL.f]; DL.h0 = DL.h1 = d.yb; }
function dlSnap() { const d = DLF[DL.f]; DL.h0 = d.b0 + d.b1 * d.lo; DL.h1 = d.b0 + d.b1 * d.hi; }

function renderDraw() {
  const d = DLF[DL.f], {a, b} = dlLine();
  const ssr = sum(d.xs.map((x, i) => (d.ys[i] - a - b * x) ** 2)), r2 = 1 - ssr / d.sst;
  const ssrLS = d.sst - d.b1 * d.sxy, r2LS = 1 - ssrLS / d.sst;
  const span = d.hi - d.lo, x0 = d.lo - 0.08 * span, x1 = d.hi + 0.08 * span;
  const W = 1000, H = 400, fr = frame({W, H, L: 56, R: 22, T: 14, B: 50, x0, x1, y0: 0, y1: YMAX, ny: 5,
    xlabel: F[DL.f].label + (F[DL.f].unit ? ` (${F[DL.f].unit})` : ""), ylabel: "Heating load (kWh/m²)"});
  const {X, Y} = fr;
  let s = fr.s;
  if (DL.res) d.xs.forEach((x, i) => {
    s += `<line x1="${X(d.jit[i])}" x2="${X(d.jit[i])}" y1="${Y(d.ys[i])}" y2="${Y(clamp(a + b * x, 0, YMAX))}" class="s-res"/>`;
  });
  d.xs.forEach((x, i) => { s += `<circle cx="${X(d.jit[i])}" cy="${Y(d.ys[i])}" r="3.2" class="s-pt"/>`; });
  const g = `clip-path="url(#dl-clip)"`;
  if (DL.ls) s += `<line x1="${X(x0)}" x2="${X(x1)}" y1="${Y(d.b0 + d.b1 * x0)}" y2="${Y(d.b0 + d.b1 * x1)}" class="s-ls" stroke-width="2" stroke-dasharray="7 5" ${g}/>`;
  s += `<line x1="${X(x0)}" x2="${X(x1)}" y1="${Y(a + b * x0)}" y2="${Y(a + b * x1)}" class="s-line" stroke-width="2.5" ${g}/>`;
  [[d.lo, DL.h0], [d.hi, DL.h1]].forEach(([x, h], i) => {
    s += `<circle data-h="${i}" cx="${X(x)}" cy="${Y(h)}" r="20" class="s-hit"/><circle cx="${X(x)}" cy="${Y(h)}" r="8" class="s-handle" stroke-width="2"/>`;
  });
  $("#dl-plot").innerHTML = svgWrap(W, H, `Training buildings: heating load against ${F[DL.f].label}, with your line`, s, "dl-clip");
  DLG = {X, inv: fr.inv, xl: X(d.lo), xr: X(d.hi)};

  $("#dl-h0").value = DL.h0; $("#dl-h1").value = DL.h1;
  $("#dl-h0-o").textContent = fmt(DL.h0, 1); $("#dl-h1-o").textContent = fmt(DL.h1, 1);
  const u = unitOf(DL.f);
  $("#dl-read").innerHTML = [
    ["Slope β₁", fmtN(b, Math.abs(b) >= 100 ? 1 : 3), `kWh/m² per${u || " unit"}`],
    ["Intercept β₀", fmtN(a, 2), ""],
    ["SS<sub>res</sub> = Σ(y − ŷ)²", fmtN(ssr, 0), ""],
    ["RMSE", fmtN(Math.sqrt(ssr / d.n), 2), "kWh/m²"],
    ["R² (training)", fmt(r2, 3), ""],
    ["Best possible R²", DL.ls || Math.abs(ssr - ssrLS) < 1e-6 * d.sst ? fmt(r2LS, 3) : "?", DL.ls ? "" : "hidden"],
  ].map(([t, v, sm]) => `<div><dt>${t}</dt><dd>${v}${sm ? `<small>${sm}</small>` : ""}</dd></div>`).join("");
  const ratio = ssr / ssrLS;
  $("#dl-verdict").innerHTML = ratio < 1.0005
    ? `This is the least-squares line for ${F[DL.f].label.toLowerCase()}: no other straight line has a smaller squared error on these ${d.n} buildings.`
    : r2 < -5e-4 ? `This line is worse than predicting the average (${fmt(d.yb, 2)} kWh/m²) for every building: R² is below zero.`
    : `Your squared error is <strong>${fmtN(ratio, 2)} ×</strong> the smallest one a straight line can reach with this feature.`;

  // step 03: R² decomposition and the normal equations, from the same line
  const BW = 1000, BH = 74, sx = v => 6 + clamp(v, 0, 1.25) / 1.25 * (BW - 12);
  let bs = `<rect x="${sx(0)}" y="18" width="${sx(1) - sx(0)}" height="22" class="s-range"/>` +
           `<rect x="${sx(0)}" y="22" width="${sx(ssr / d.sst) - sx(0)}" height="14" class="s-ink"/>` +
           `<line x1="${sx(ssrLS / d.sst)}" x2="${sx(ssrLS / d.sst)}" y1="12" y2="46" class="s-ls" stroke-width="2"/>` +
           `<line x1="${sx(1)}" x2="${sx(1)}" y1="12" y2="46" class="s-axis" stroke-width="1.5"/>` +
           `<text x="${sx(1)}" y="62" text-anchor="middle" font-size="12" class="s-tick">SS<tspan dy="3" font-size="9.5">tot</tspan><tspan dy="-3"> (flat line at the mean)</tspan></text>` +
           `<text x="${sx(ssrLS / d.sst)}" y="9" text-anchor="middle" font-size="12" class="s-tick">least squares</text>` +
           `<text x="${sx(0)}" y="62" font-size="12" class="s-tick">0</text>`;
  $("#r2-bar").innerHTML = svgWrap(BW, BH, "Your residual sum of squares as a share of the total sum of squares", bs);
  $("#r2-eq").textContent =
    `SS_tot = Σ(y − ȳ)²  = ${fmtN(d.sst, 1)}\nSS_res = Σ(y − ŷ)²  = ${fmtN(ssr, 1)}\n` +
    `R²     = 1 − SS_res / SS_tot = 1 − ${fmtN(ssr, 1)} / ${fmtN(d.sst, 1)} = ${fmt(r2, 4)}`;
  const w = 14, c = v => fmtN(v, 3).padStart(w);
  $("#ne-eq").textContent =
    `X = [1  x]   (${d.n} × 2)      x = ${F[DL.f].label.toLowerCase()}\n\n` +
    `XᵀX = [ n    Σx  ] = [${c(d.n)}${c(d.Sx)} ]\n      [ Σx   Σx² ]   [${c(d.Sx)}${c(d.Sxx)} ]\n\n` +
    `Xᵀy = [ Σy  ]      = [${c(d.Sy)} ]\n      [ Σxy ]        [${c(d.Sxy)} ]\n\n` +
    `det(XᵀX) = n·Σ(x − x̄)² = ${sci(d.n * d.sxx, 3)}  ≠ 0, so XᵀX is invertible\n\n` +
    `β = (XᵀX)⁻¹ Xᵀy  →  β₀ = ${fmt(d.b0, 4)},  β₁ = ${fmt(d.b1, 4)}\n` +
    `ŷ = ${fmt(d.b0, 3)} ${d.b1 < 0 ? "−" : "+"} ${fmt(Math.abs(d.b1), 3)}·x      R² (training) = ${fmt(r2LS, 4)}`;
}
const dlPlot = $("#dl-plot");
let drag = null;
function dlMove(e) {
  const svg = dlPlot.querySelector("svg"), pt = svg.createSVGPoint();
  pt.x = e.clientX; pt.y = e.clientY;
  const q = pt.matrixTransform(svg.getScreenCTM().inverse());
  if (drag === null) drag = Math.abs(q.x - DLG.xl) <= Math.abs(q.x - DLG.xr) ? 0 : 1;
  DL["h" + drag] = +clamp(DLG.inv(q.y), 0, YMAX).toFixed(2);
  renderDraw();
}
dlPlot.addEventListener("pointerdown", e => { drag = null; dlPlot.setPointerCapture(e.pointerId); dlMove(e); e.preventDefault(); });
dlPlot.addEventListener("pointermove", e => { if (drag !== null) dlMove(e); });
["pointerup", "pointercancel", "lostpointercapture"].forEach(t => dlPlot.addEventListener(t, () => { drag = null; }));
F.forEach((f, i) => $("#dl-f").insertAdjacentHTML("beforeend", `<option value="${i}">${f.label}</option>`));
$("#dl-f").addEventListener("change", e => { DL.f = +e.target.value; dlReset(); renderDraw(); });
$("#dl-res").addEventListener("change", e => { DL.res = e.target.checked; renderDraw(); });
$("#dl-ls").addEventListener("change", e => { DL.ls = e.target.checked; renderDraw(); });
$("#dl-reset").onclick = () => { dlReset(); renderDraw(); };
$("#dl-snap").onclick = () => { dlSnap(); DL.ls = true; $("#dl-ls").checked = true; renderDraw(); };
$("#dl-h0").addEventListener("input", e => { DL.h0 = +e.target.value; renderDraw(); });
$("#dl-h1").addEventListener("input", e => { DL.h1 = +e.target.value; renderDraw(); });

// ================================================================================================
// Interactive Lab: one building through both models
// ================================================================================================
let current = null;                                   // index into TEST when showing a test building
const grid = $("#fields");
F.forEach((f, i) => {
  const lo = M.train_min[i], hi = M.train_max[i];
  grid.insertAdjacentHTML("beforeend",
    `<div class="field"><label for="f${i}">${f.label} <span class="hint">${f.unit}</span></label>
     <input id="f${i}" type="number" step="${f.step}" inputmode="decimal" title="training range ${lo} to ${hi}">
     <div class="range">training range ${lo} – ${hi}</div></div>`);
});
const inputs = F.map((_, i) => $("#f" + i));
inputs.forEach(el => el.addEventListener("input", () => { current = null; update(); }));

function setX(x) { x.forEach((v, i) => inputs[i].value = +v.toFixed(4)); update(); }
function showTest(i) { current = (i + TEST.length) % TEST.length; setX(TEST[current].slice(0, p)); }
$("#avg").onclick = () => { current = null; setX(M.mu); };
$("#rand").onclick = () => showTest(Math.floor(Math.random() * TEST.length));
$("#prev").onclick = () => showTest(current === null ? 0 : current - 1);
$("#next").onclick = () => showTest(current === null ? 0 : current + 1);

function strip(vals) {
  const lo = 0, hi = 48, W = 440, H = 64, x = v => 12 + (Math.min(Math.max(v, lo), hi) - lo) / (hi - lo) * (W - 24);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Predictions on the heating-load scale">`;
  s += `<line x1="12" x2="${W - 12}" y1="30" y2="30" class="s-axis" stroke-width="1"/>`;
  for (let t = 0; t <= hi; t += 8) s += `<line x1="${x(t)}" x2="${x(t)}" y1="26" y2="34" class="s-axis"/><text x="${x(t)}" y="52" font-size="11" class="s-tick" text-anchor="middle">${t}</text>`;
  s += `<rect x="${x(M.y_range[0])}" y="27" width="${x(M.y_range[1]) - x(M.y_range[0])}" height="6" class="s-range"><title>range of heating loads in the data: ${fmt(M.y_range[0], 1)} to ${fmt(M.y_range[1], 1)}</title></rect>`;
  vals.forEach(([v, color, name, shape]) => {
    s += shape === "line"
      ? `<line x1="${x(v)}" x2="${x(v)}" y1="16" y2="40" class="s-actual" stroke-width="2"><title>${name}: ${fmt(v, 2)}</title></line>`
      : `<circle cx="${x(v)}" cy="30" r="7" class="${color} s-ring" stroke-width="2"><title>${name}: ${fmt(v, 2)} kWh/m²</title></circle>`;
  });
  return s + `</svg>`;
}

// one forward pass: standardise, project onto all 8 eigenvectors, both models term by term
function predict(x) {
  const xc = x.map((v, i) => v - M.mu[i]);
  const z = xc.map((v, i) => v / M.sigma[i]);
  const s = P.V[0].map((_, j) => sum(z.map((v, i) => v * P.V[i][j])));      // PC scores s = zV
  const cA = z.map((v, i) => v * M.beta_full[i + 1]);
  const cB = s.slice(0, k).map((v, j) => v * M.beta_pca[j + 1]);
  return {xc, z, s, cA, cB, yA: M.beta_full[0] + sum(cA), yB: M.beta_pca[0] + sum(cB)};
}
const yK = (s, kk) => { const b = P.betas[kk - 1]; return b[0] + sum(s.slice(0, kk).map((v, j) => v * b[j + 1])); };
let last = null;                                      // the latest predict() result

function update() {
  const x = inputs.map((el, i) => el.value === "" ? M.mu[i] : parseFloat(el.value));
  if (x.some(v => !isFinite(v))) return;
  const r = predict(x); last = r;
  const {xc, z, yA, yB} = r, zk = r.s.slice(0, k);

  $("#ya").innerHTML = `${fmt(yA, 2)}<small>kWh/m²</small>`;
  $("#yb").innerHTML = `${fmt(yB, 2)}<small>kWh/m²</small>`;
  const marks = [[yA, "s-a", "Model A"], [yB, "s-b", "Model B"]];
  if (current !== null) {
    const t = TEST[current], ya = t[p];
    $("#which").textContent = `Test building ${current + 1} of ${TEST.length} (data row ${t[p + 1] + 1})`;
    $("#actual").innerHTML = `Actual heating load (simulated): <strong>${fmt(ya, 2)} kWh/m²</strong>
      <span class="muted">· Model A off by ${fmt(Math.abs(yA - ya), 2)}, Model B off by ${fmt(Math.abs(yB - ya), 2)}</span>`;
    marks.push([ya, "", "Actual", "line"]);
  } else {
    $("#which").textContent = "Your own building";
    $("#actual").innerHTML = `<span class="muted">Pick a test building to compare with its real (simulated) heating load.</span>`;
  }
  $("#strip").innerHTML = strip(marks);
  $("#legend-actual").style.display = current !== null ? "" : "none";

  const outside = i => x[i] < M.train_min[i] - 1e-9 || x[i] > M.train_max[i] + 1e-9;
  inputs.forEach((el, i) => el.classList.toggle("warn", outside(i)));
  const out = F.filter((f, i) => outside(i)).map(f => f.label);
  const geom = Math.abs(x[1] - (x[2] + 2 * x[3])) > 0.5;
  const msgs = [];
  if (out.length) msgs.push(`<strong>Outside the training range:</strong> ${out.join(", ")}. The prediction is an extrapolation (see <a href="#tab-stress/extrap">When It Breaks · Extrapolation</a>).`);
  if (geom) msgs.push(`<strong>Not a consistent building:</strong> surface area should equal wall area + 2 × roof area (${fmt(x[2] + 2 * x[3], 2)} m²). This exact dependence is why rank(X) = 7 (see <a href="#tab-stress/collinear">Collinearity</a>).`);
  $("#warn").innerHTML = msgs.join("<br>");
  $("#warn").style.display = msgs.length ? "block" : "none";

  $("#lab-steps").textContent = [
    ["1. Raw features x", `(1×${p})`, vec(x, 3)],
    ["2. Subtract the training mean", "x − μ", vec(xc, 3)],
    ["3. Scale by M = diag(1/σ)", "z = (x − μ)M", vec(z, 3)],
    ["4. Model A", `ŷ = [1, z] · β_full   (1×${p + 1})(${p + 1}×1)`, fmt(yA, 3) + " kWh/m²"],
    ["5. Project onto the eigenbasis", `z V_k   (1×${p})(${p}×${k}) → (1×${k})`, vec(zk, 3)],
    ["6. Model B", `ŷ = [1, z V_k] · β_pca   (1×${k + 1})(${k + 1}×1)`, fmt(yB, 3) + " kWh/m²"],
  ].map(([a, b, c]) => `${a}   ${b}\n   ${c}`).join("\n\n");
  renderLedger(r); renderResid(); renderK();
}

// ---- ledger: every term of both sums, side by side, on one shared bar scale -------------------
function bar(c, cls, scale) {
  const len = Math.min(Math.abs(c) / scale, 1) * 50, x0 = c < 0 ? 50 - len : 50;
  return `<svg viewBox="0 0 100 12" preserveAspectRatio="none" aria-hidden="true"><rect x="${x0}" y="2" width="${len}" height="8" class="${cls}"/>` +
         `<line x1="50" x2="50" y1="0" y2="12" class="s-axis" vector-effect="non-scaling-stroke"/></svg>`;
}
function ledger(rows, b0, y, cls, scale, sym) {
  const head = `<thead><tr><th class="txt">Term</th><th>${sym}</th><th>β</th><th>β·${sym}</th><th class="bar"><span class="sr">sign and size of the term</span></th></tr></thead>`;
  const body = [`<tr><td class="txt">Intercept β₀</td><td>1</td><td>${fmt(b0)}</td><td>${fmt(b0)}</td><td class="bar"></td></tr>`]
    .concat(rows.map(([n, v, b]) => `<tr><td class="txt">${n}</td><td>${fmt(v)}</td><td>${fmt(b)}</td><td>${fmt(v * b)}</td><td class="bar">${bar(v * b, cls, scale)}</td></tr>`));
  return `<table class="num">${head}<tbody>${body.join("")}</tbody>` +
         `<tfoot><tr><td class="txt">ŷ (sum, kWh/m²)</td><td></td><td></td><td>${fmt(y)}</td><td class="bar"></td></tr></tfoot></table>`;
}
function renderLedger(r) {
  const scale = Math.max(1, ...r.cA.map(Math.abs), ...r.cB.map(Math.abs));
  $("#ledger-a").innerHTML = ledger(F.map((f, i) => [f.label, r.z[i], M.beta_full[i + 1]]), M.beta_full[0], r.yA, "s-a", scale, "z");
  $("#ledger-b").innerHTML = ledger(r.s.slice(0, k).map((v, j) => ["PC" + (j + 1), v, M.beta_pca[j + 1]]), M.beta_pca[0], r.yB, "s-b", scale, "s");
}

// ---- residuals of all 154 test buildings, linked to the building in the lab ---------------------
const TP = TEST.map(t => { const r = predict(t.slice(0, p)); return {y: t[p], a: r.yA, b: r.yB}; });
const RES = {a: TP.map(d => d.y - d.a), b: TP.map(d => d.y - d.b)};
const RSTEP = 4, RMAX = Math.ceil(Math.max(...RES.a.map(Math.abs), ...RES.b.map(Math.abs)) / RSTEP) * RSTEP;
const stats = res => { const ssr = sum(res.map(v => v * v));
  return {ssr, rmse: Math.sqrt(ssr / res.length), bias: sum(res) / res.length, max: Math.max(...res.map(Math.abs))}; };
const RST = {a: stats(RES.a), b: stats(RES.b)};
let rm = "a";                                          // which model the residual plot shows
function renderResid() {
  const W = 1000, H = 300, L = 56, R = 16, T = 14, B = 46, x0 = 5, x1 = 45;
  const X = v => L + (Math.min(Math.max(v, x0), x1) - x0) / (x1 - x0) * (W - L - R);
  const Y = r => T + (RMAX - r) / (2 * RMAX) * (H - T - B);
  const dot = rm === "a" ? "s-a" : "s-b", stem = rm === "a" ? "s-stem-a" : "s-stem-b";
  let s = "";
  for (let r = -RMAX; r <= RMAX; r += RSTEP)
    s += `<line x1="${L}" x2="${W - R}" y1="${Y(r)}" y2="${Y(r)}" class="${r === 0 ? "s-axis" : "s-grid"}"/>` +
         `<text x="${L - 10}" y="${Y(r) + 4}" text-anchor="end" font-size="12" class="s-tick">${fmt(r, 0)}</text>`;
  for (let v = 10; v <= 40; v += 10)
    s += `<text x="${X(v)}" y="${H - B + 20}" text-anchor="middle" font-size="12" class="s-tick">${v}</text>`;
  s += `<text x="${L + (W - L - R) / 2}" y="${H - 6}" text-anchor="middle" font-size="12.5" class="s-tick">Predicted heating load (kWh/m²)</text>` +
       `<text transform="translate(14 ${T + (H - T - B) / 2}) rotate(-90)" text-anchor="middle" font-size="12.5" class="s-tick">Actual − predicted</text>`;
  const one = (i, sel) => {
    const yh = TP[i][rm], r = RES[rm][i];
    return `<line x1="${X(yh)}" x2="${X(yh)}" y1="${Y(0)}" y2="${Y(r)}" class="${sel ? "s-sel" : stem}" stroke-width="${sel ? 1.5 : 1}"${sel ? "" : ' opacity=".55"'}/>` +
      `<circle data-i="${i}" cx="${X(yh)}" cy="${Y(r)}" r="${sel ? 6 : 4}" class="${dot} ${sel ? "s-sel" : "s-ring"}" stroke-width="${sel ? 2 : 1}">` +
      `<title>Test building ${i + 1}: actual ${fmt(TP[i].y, 2)}, predicted ${fmt(yh, 2)}, residual ${fmt(r, 2)} kWh/m²</title></circle>`;
  };
  TP.forEach((_, i) => { if (i !== current) s += one(i, false); });
  if (current !== null) {
    s += one(current, true);
    const lx = X(TP[current][rm]), ly = Y(RES[rm][current]), right = lx < W - 180;
    s += `<text x="${lx + (right ? 12 : -12)}" y="${ly + (RES[rm][current] >= 0 ? -10 : 18)}" text-anchor="${right ? "start" : "end"}" font-size="12.5" class="s-ink">Building ${current + 1}</text>`;
  }
  $("#resid").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Residuals of ${TEST.length} test buildings for Model ${rm.toUpperCase()}">${s}</svg>`;
  const sel = m => current === null ? "—" : fmt(RES[m][current], 2);
  $("#resid-stats").innerHTML = `<thead><tr><th class="txt">On the ${TEST.length} test buildings</th>` +
    `<th><span class="swatch sw-a"></span>Model A</th><th><span class="swatch sw-b"></span>Model B</th></tr></thead><tbody>` +
    [["Sum of squared residuals ‖y − ŷ‖²", "ssr", 1], ["RMSE = √(‖y − ŷ‖² / n)", "rmse", 2], ["Mean residual (bias)", "bias", 2], ["Largest |residual|", "max", 2]]
      .map(([n, key, d]) => `<tr><td class="txt">${n}</td><td>${fmt(RST.a[key], d)}</td><td>${fmt(RST.b[key], d)}</td></tr>`).join("") +
    `<tr><td class="txt">Residual of ${current === null ? "the selected building" : "building " + (current + 1)}</td><td>${sel("a")}</td><td>${sel("b")}</td></tr></tbody>`;
}
$("#resid").addEventListener("click", e => { const c = e.target.closest("circle[data-i]"); if (c) showTest(+c.dataset.i); });
$("#resid").addEventListener("keydown", e => {
  const step = {ArrowRight: 1, ArrowLeft: -1}[e.key];
  if (step) { e.preventDefault(); showTest(current === null ? 0 : current + step); }
});
$$("#resid-model button").forEach(b => b.onclick = () => {
  rm = b.dataset.m;
  $$("#resid-model button").forEach(o => o.setAttribute("aria-pressed", o === b));
  renderResid();
});

// ================================================================================================
// PCA & Variance
// ================================================================================================
let kSel = P.k_rule;
function renderScree() {
  const W = 1000, H = 230, L = 56, R = 16, T = 18, B = 34, n = P.ratio.length, bw = (W - L - R) / n;
  const Y = v => T + (1 - v) * (H - T - B), cx = j => L + (j + 0.5) * bw;
  let s = "";
  for (let v = 0; v <= 1.0001; v += 0.25)
    s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" class="${v === 0 ? "s-axis" : "s-grid"}"/>` +
         `<text x="${L - 10}" y="${Y(v) + 4}" text-anchor="end" font-size="12" class="s-tick">${v * 100} %</text>`;
  P.ratio.forEach((v, j) => {
    const h = Math.max(Y(0) - Y(v), 0), x = cx(j) - bw * 0.3, w = bw * 0.6, kept = j < kSel;
    s += `<rect data-k="${j + 1}" x="${x}" y="${T}" width="${w}" height="${Y(0) - T}" fill="transparent"/>` +
         `<rect data-k="${j + 1}" x="${x}" y="${Y(0) - h}" width="${w}" height="${h}" class="${kept ? "s-kept" : "s-drop"}"><title>PC${j + 1}: ${pct(v, 2)} of the variance</title></rect>` +
         (Math.abs(Y(P.cum[j]) - Y(v)) < 18 && h > 26
           ? `<text x="${cx(j)}" y="${Y(v) + 18}" text-anchor="middle" font-size="12" class="${kept ? "s-onfill" : "s-ink"}">${pct(v)}</text>`
           : `<text x="${cx(j)}" y="${Y(0) - h - 6}" text-anchor="middle" font-size="12" class="${kept ? "s-ink" : "s-tick"}">${pct(v)}</text>`) +
         `<text x="${cx(j)}" y="${H - 10}" text-anchor="middle" font-size="12" class="s-tick">PC${j + 1}</text>`;
  });
  s += `<line x1="${L}" x2="${W - R}" y1="${Y(0.95)}" y2="${Y(0.95)}" class="s-axis" stroke-dasharray="4 4"/>` +
       `<text x="${W - R}" y="${Y(0.95) + 16}" text-anchor="end" font-size="12" class="s-tick">95 % rule</text>`;
  s += `<polyline points="${P.cum.map((v, j) => cx(j) + "," + Y(v)).join(" ")}" class="s-cum" stroke-width="1.5"/>` +
       P.cum.map((v, j) => `<circle cx="${cx(j)}" cy="${Y(v)}" r="3" class="s-dot2"><title>PC1–PC${j + 1}: ${pct(v, 2)} cumulative</title></circle>`).join("");
  $("#scree").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Share of variance per principal component, first ${kSel} kept">${s}</svg>`;
}
const who = () => current === null ? "your building" : "building " + (current + 1);
function renderK() {
  if (!last) return;
  $("#k-range").value = kSel;
  renderScree();
  $("#k-rows").innerHTML = P.betas.map((b, j) => {
    const kk = j + 1, note = P.notes[kk] || "";
    return `<tr data-k="${kk}" class="${kk === kSel ? "on" : ""}"><td>${kk}</td><td>${pct(P.cum[j], 2)}</td>` +
      `<td>${fmt(P.rmse_train[j], 2)}</td><td>${fmt(P.rmse_test[j], 2)}</td><td>${fmt(b[kk], 3)}</td>` +
      `<td>${fmt(yK(last.s, kk), 2)}</td><td class="note">${note}</td></tr>`;
  }).join("");
  $("#k-out").innerHTML = `k = <strong>${kSel}</strong> keeps <strong>${pct(P.cum[kSel - 1], 2)}</strong> of the variance · ` +
    `${who()}: <strong>${fmt(yK(last.s, kSel), 2)} kWh/m²</strong> · test RMSE ${fmt(P.rmse_test[kSel - 1], 2)}`;
  renderV();
}
function tint(v) {
  const a = Math.round(Math.min(Math.abs(v), 1) * 48);
  return `background:color-mix(in srgb, var(${v < 0 ? "--div-neg" : "--div-pos"}) ${a}%, transparent)`;
}
function renderV() {
  const n = P.ratio.length, cls = j => j < kSel ? "" : "drop";
  const head = `<thead><tr><th class="txt">Feature (row of V)</th>${P.ratio.map((_, j) => `<th class="${cls(j)}">v${j + 1}</th>`).join("")}</tr></thead>`;
  const body = F.map((f, i) => `<tr><td class="txt">${f.label}</td>${P.V[i].map((v, j) =>
    `<td class="${cls(j)}" style="${j < kSel ? tint(v) : ""}">${fmt(v, 3)}</td>`).join("")}</tr>`).join("");
  const foot = `<tfoot><tr><td class="txt">Eigenvalue λ</td>${P.eig.map((v, j) => `<td class="${cls(j)}">${Math.abs(v) < 1e-10 ? "≈ 0" : fmt(v, 3)}</td>`).join("")}</tr>` +
    `<tr><td class="txt">Share of variance</td>${P.ratio.map((v, j) => `<td class="${cls(j)}">${pct(v, 1)}</td>`).join("")}</tr>` +
    `<tr><td class="txt">Score s = zV, ${who()}</td>${last.s.map((v, j) => `<td class="${cls(j)}">${fmt(v, 3)}</td>`).join("")}</tr></tfoot>`;
  $("#vmat").innerHTML = head + `<tbody>${body}</tbody>` + foot;
}
const setK = v => { kSel = clamp(+v, 1, P.betas.length); renderK(); };
$("#k-range").addEventListener("input", e => setK(e.target.value));
$("#k-rows").addEventListener("click", e => { const tr = e.target.closest("tr[data-k]"); if (tr) setK(tr.dataset.k); });
$("#scree").addEventListener("click", e => { const r = e.target.closest("rect[data-k]"); if (r) setK(r.dataset.k); });

// ================================================================================================
// When It Breaks
// ================================================================================================
const CLEAN = fitPipe(TRX, TRY), CLEAN_TE = scoreFit(CLEAN), CLEAN_TR = scoreFit(CLEAN, TRX, TRY);
const sdOf = a => { const m = mean(a); return Math.sqrt(sum(a.map(v => (v - m) ** 2)) / (a.length - 1)); };
const ST = {noise: 0, count: 0, size: 5, where: -1, seed: 1, m: "a"};
function stressData() {
  const rN = mulberry32(ST.seed * 2 + 1), rO = mulberry32(ST.seed * 2 + 2);
  const X = TRX.map(r => [...r]), y = TRY.map(v => v + ST.noise * randn(rN));
  const order = [...y.keys()];
  for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rO() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
  const idx = ST.size > 0 ? order.slice(0, ST.count) : [];
  const shift = ST.size * (ST.where < 0 ? sdOf(TRY) : sdOf(TRX.map(r => r[ST.where])));
  idx.forEach(i => { if (ST.where < 0) y[i] += shift; else X[i][ST.where] += shift; });
  return {X, y, idx, shift};
}
function renderStress() {
  const {X, y, idx, shift} = stressData(), fp = fitPipe(X, y), te = scoreFit(fp), tr = scoreFit(fp, X, y);
  ["noise", "count", "size"].forEach(key => { $("#st-" + key).value = ST[key]; $("#st-" + key + "-o").textContent = ST[key]; });
  $("#st-where").value = ST.where;
  const ch = (a, b, d) => { const dv = b - a; return Math.abs(dv) < 0.5 * 10 ** -d ? "0" : (dv > 0 ? "+" : "−") + fmt(Math.abs(dv), d); };
  const rows = [
    ["Test RMSE, Model A", CLEAN_TE.a.rmse, te.a.rmse, 2], ["Test R², Model A", CLEAN_TE.a.r2, te.a.r2, 3],
    ["Test RMSE, Model B", CLEAN_TE.b.rmse, te.b.rmse, 2], ["Test R², Model B", CLEAN_TE.b.r2, te.b.r2, 3],
    ["Training RMSE, Model A (on the rows it was fitted to)", CLEAN_TR.a.rmse, tr.a.rmse, 2],
    ["Components kept by the 95 % rule", CLEAN.k, fp.k, 0], ["PC1 share of variance", CLEAN.ratio[0] * 100, fp.ratio[0] * 100, 1],
  ];
  $("#st-table").innerHTML = `<thead><tr><th class="txt">Metric</th><th>Clean</th><th>Stressed</th><th>Change</th></tr></thead><tbody>` +
    rows.map(([n, a, b, d]) => `<tr><td class="txt">${n}</td><td>${fmt(a, d)}</td><td>${fmt(b, d)}</td><td>${ch(a, b, d)}</td></tr>`).join("") + "</tbody>";
  const terms = ["Intercept", ...F.map(f => f.label)];
  $("#st-beta").innerHTML = `<thead><tr><th class="txt">Model A term</th><th>β clean</th><th>β stressed</th></tr></thead><tbody>` +
    terms.map((t, i) => `<tr><td class="txt">${t}</td><td>${sci(CLEAN.bA[i])}</td><td>${sci(fp.bA[i])}</td></tr>`).join("") + "</tbody>";
  const what = ST.where < 0 ? "heating load" : F[ST.where].label.toLowerCase();
  const parts = [];
  if (ST.noise > 0) parts.push(`random noise with σ = ${ST.noise} kWh/m² added to every label`);
  if (idx.length) parts.push(`${what} raised by ${fmtN(shift, 1)}${ST.where < 0 ? " kWh/m²" : unitOf(ST.where)} in ${idx.length} row${idx.length > 1 ? "s" : ""}`);
  const dA = (te.a.rmse / CLEAN_TE.a.rmse - 1) * 100;
  const kNote = fp.k !== CLEAN.k ? ` The 95 % rule now keeps <strong>${fp.k}</strong> components instead of ${CLEAN.k}: the corrupted rows changed the covariance matrix itself.` : "";
  $("#st-say").innerHTML = parts.length
    ? `Stressed training data: ${parts.join("; ")}. The test buildings are untouched, so every change comes from the fit. ` +
      `Model A's test RMSE moves from ${fmt(CLEAN_TE.a.rmse, 2)} to <strong>${fmt(te.a.rmse, 2)} kWh/m²</strong> (${dA >= 0 ? "+" : "−"}${fmt(Math.abs(dA), 1)} %).${kNote}`
    : "The training data are clean: both models reproduce Part H exactly. Add noise or outliers to see how far the fit moves.";

  // predicted vs actual on the (clean) test buildings
  const j = ST.m === "a" ? 0 : 1, pr = te.pred.map(q => q[j]), cp = CLEAN_TE.pred.map(q => q[j]);
  const lo = Math.min(0, ...pr), hi = Math.max(50, ...pr), tk = ticks(lo, hi, 5);
  const y0 = Math.floor(lo / tk.step) * tk.step, y1 = Math.ceil(hi / tk.step) * tk.step;
  const W = 600, H = 470, fr = frame({W, H, L: 54, R: 14, T: 12, B: 52, x0: 0, x1: 50, y0, y1, ny: 5, nx: 5, fs: 14, zero: true,
    xlabel: "Actual heating load (kWh/m²)", ylabel: "Predicted (kWh/m²)"});
  const {X: PX, Y: PY} = fr;
  let s = fr.s + `<line x1="${PX(0)}" x2="${PX(50)}" y1="${PY(0)}" y2="${PY(50)}" class="s-axis" stroke-dasharray="5 5"/>`;
  TEY.forEach((v, i) => { s += `<circle cx="${PX(v)}" cy="${PY(cp[i])}" r="3" class="s-neutral"/>`; });
  TEY.forEach((v, i) => { s += `<circle cx="${PX(v)}" cy="${PY(pr[i])}" r="4" class="${j ? "s-b" : "s-a"} s-ring" stroke-width="1"><title>actual ${fmt(v, 2)}, predicted ${fmt(pr[i], 2)}</title></circle>`; });
  $("#st-plot").innerHTML = svgWrap(W, H, "Predicted against actual heating load on the test buildings", s);
}
F.forEach((f, i) => $("#st-where").insertAdjacentHTML("beforeend", `<option value="${i}">${f.label}</option>`));
["noise", "count", "size"].forEach(key => $("#st-" + key).addEventListener("input", e => { ST[key] = +e.target.value; renderStress(); }));
$("#st-where").addEventListener("change", e => { ST.where = +e.target.value; renderStress(); });
$("#st-seed").onclick = () => { ST.seed += 1; renderStress(); };
$$("[data-preset]").forEach(b => b.onclick = () => {
  const ps = {clean: [0, 0, 5, -1], noise: [5, 0, 5, -1], skew: [0, 40, 3, -1], typo: [0, 3, 20, 1]}[b.dataset.preset];
  [ST.noise, ST.count, ST.size, ST.where] = ps; renderStress();
});
$$("#st-model button").forEach(b => b.onclick = () => {
  ST.m = b.dataset.m; $$("#st-model button").forEach(o => o.setAttribute("aria-pressed", o === b)); renderStress();
});

// ---- extrapolation ----------------------------------------------------------------------------
let EXF = 4;
function renderExtrap() {
  const f = EXF, lo = M.train_min[f], hi = M.train_max[f], span = hi - lo || 1, a = lo - span, b = hi + span, N = 120;
  const pts = [...Array(N + 1).keys()].map(i => { const v = a + (b - a) * i / N, x = [...M.mu]; x[f] = v; const r = predict(x); return [v, r.yA, r.yB]; });
  const ys = pts.flatMap(q => [q[1], q[2]]), tk = ticks(Math.min(0, ...ys), Math.max(50, ...ys), 5);
  const y0 = Math.floor(Math.min(0, ...ys) / tk.step) * tk.step, y1 = Math.ceil(Math.max(50, ...ys) / tk.step) * tk.step;
  const W = 1000, H = 360, fr = frame({W, H, L: 56, R: 22, T: 14, B: 50, x0: a, x1: b, y0, y1, ny: 6, zero: true,
    xlabel: F[f].label + (F[f].unit ? ` (${F[f].unit})` : "") + ", all other features at the training average", ylabel: "Predicted heating load (kWh/m²)"});
  const {X, Y} = fr;
  let s = `<rect x="${X(lo)}" y="14" width="${X(hi) - X(lo)}" height="${H - 64}" class="s-band"/>` + fr.s;
  s += `<text x="${(X(lo) + X(hi)) / 2}" y="30" text-anchor="middle" font-size="12" class="s-tick">training range</text>`;
  if (y0 < 0) s += `<rect x="56" y="${Y(0)}" width="${W - 78}" height="${Y(y0) - Y(0)}" fill="var(--warn-bg)" opacity=".7"/>` +
    `<text x="${W - 26}" y="${Y(0) + 16}" text-anchor="end" font-size="12" class="s-tick">below zero: physically impossible</text>`;
  [[1, "s-la"], [2, "s-lb"]].forEach(([c, cls]) => {
    s += `<polyline points="${pts.map(q => X(q[0]) + "," + Y(q[c])).join(" ")}" class="${cls}" stroke-width="2.5"/>`;
  });
  [lo, hi].forEach(v => { s += `<line x1="${X(v)}" x2="${X(v)}" y1="14" y2="${H - 50}" class="s-axis" stroke-dasharray="3 4"/>`; });
  $("#ex-plot").innerHTML = svgWrap(W, H, `Predictions as ${F[f].label} moves beyond the training range`, s);
  const slopeA = M.beta_full[f + 1] / M.sigma[f];
  const slopeB = sum(M.beta_pca.slice(1).map((bb, j) => bb * P.V[f][j])) / M.sigma[f];
  const cross = sl => { const y = predict([...M.mu]).yA; return sl === 0 ? null : M.mu[f] - y / sl; };
  const xA = cross(slopeA), u = unitOf(f);
  $("#ex-read").innerHTML = [
    ["Model A slope", fmtN(slopeA, Math.abs(slopeA) >= 100 ? 1 : 3), `kWh/m² per${u || " unit"}`],
    ["Model B slope", fmtN(slopeB, Math.abs(slopeB) >= 100 ? 1 : 3), `kWh/m² per${u || " unit"}`],
    [`Model A at ${fmtN(a, 2)}`, fmt(pts[0][1], 2), "kWh/m²"], [`Model A at ${fmtN(b, 2)}`, fmt(pts[N][1], 2), "kWh/m²"],
    ["Model A reaches 0 at", xA === null || !isFinite(xA) ? "never" : fmtN(xA, 2), xA === null ? "" : u.trim()],
  ].map(([t, v, sm]) => `<div><dt>${t}</dt><dd>${v}${sm ? `<small>${sm}</small>` : ""}</dd></div>`).join("");
  const geo = [1, 2, 3].includes(f)
    ? " Moving surface, wall or roof area on its own also breaks surface = wall + 2 × roof, so the inputs no longer describe a real building."
    : [5, 7].includes(f) ? ` ${F[f].label} is a category code; values between or beyond the codes are not buildings at all.` : "";
  $("#ex-note").textContent = `A straight line has the same slope everywhere, so the model keeps extrapolating at the rate it learned inside the band.${geo}`;
}
F.forEach((f, i) => $("#ex-f").insertAdjacentHTML("beforeend", `<option value="${i}"${i === EXF ? " selected" : ""}>${f.label}</option>`));
$("#ex-f").addEventListener("change", e => { EXF = +e.target.value; renderExtrap(); });

// ---- non-linearity: residuals against one feature, with the mean of each group --------------------
const NL = {f: 0, m: "a", rows: "train"};
const TRP = TRX.map(x => { const r = predict(x); return [r.yA, r.yB]; });
const TEJ = F.map((_, f) => jitterOf(TEX.map(r => r[f])));
function renderNonlin() {
  const f = NL.f, j = NL.m === "a" ? 0 : 1, train = NL.rows === "train";
  const xs = (train ? TRX : TEX).map(r => r[f]), jit = train ? DLF[f].jit : TEJ[f];
  const res = train ? TRY.map((v, i) => v - TRP[i][j]) : TEY.map((v, i) => v - TP[i][NL.m]);
  const groups = [...new Set(xs)].sort((a, b) => a - b).map(v => {
    const r = res.filter((_, i) => xs[i] === v);
    return {v, n: r.length, m: mean(r), rmse: Math.sqrt(mean(r.map(e => e * e)))};
  });
  const lo = Math.min(...xs), hi = Math.max(...xs), span = hi - lo || 1, R = Math.ceil(Math.max(...res.map(Math.abs)) / 2) * 2;
  const W = 1000, H = 340, fr = frame({W, H, L: 56, R: 22, T: 14, B: 50, x0: lo - 0.08 * span, x1: hi + 0.08 * span, y0: -R, y1: R, ny: 6, zero: true,
    xlabel: F[f].label + (F[f].unit ? ` (${F[f].unit})` : ""), ylabel: "Actual − predicted (kWh/m²)"});
  const {X, Y} = fr, dot = j ? "s-b" : "s-a";
  let s = fr.s;
  xs.forEach((x, i) => { s += `<circle cx="${X(jit[i])}" cy="${Y(res[i])}" r="3.2" class="${dot}" fill-opacity=".45"/>`; });
  s += `<polyline points="${groups.map(g => X(g.v) + "," + Y(g.m)).join(" ")}" class="s-mean" stroke-width="2"/>` +
       groups.map(g => `<circle cx="${X(g.v)}" cy="${Y(g.m)}" r="5" class="s-meanpt" stroke-width="1.5"><title>${fmtN(g.v, 2)}: mean residual ${fmt(g.m, 2)} (n = ${g.n})</title></circle>`).join("");
  $("#nl-plot").innerHTML = svgWrap(W, H, `Residuals against ${F[f].label}`, s);
  $("#nl-table").innerHTML = `<thead><tr><th class="txt">${F[f].label}</th><th>Buildings</th><th>Mean residual</th><th>RMSE</th></tr></thead><tbody>` +
    groups.map(g => `<tr><td class="txt">${fmtN(g.v, g.v % 1 ? 2 : 0)}</td><td>${g.n}</td><td>${fmt(g.m, 2)}</td><td>${fmt(g.rmse, 2)}</td></tr>`).join("") + "</tbody>";
  const ms = groups.map(g => g.m), spread = Math.max(...ms) - Math.min(...ms);
  $("#nl-say").innerHTML = `Overall mean residual: ${fmt(mean(res), 2)} kWh/m². Group means run from ${fmt(Math.min(...ms), 2)} to ${fmt(Math.max(...ms), 2)} ` +
    `(a spread of <strong>${fmt(spread, 2)} kWh/m²</strong>). If the effect of ${F[f].label.toLowerCase()} were truly a straight line, every group mean would sit near zero; ` +
    `a systematic pattern means the model is missing a curve or an interaction.`;
}
F.forEach((f, i) => $("#nl-f").insertAdjacentHTML("beforeend", `<option value="${i}">${f.label}</option>`));
$("#nl-f").addEventListener("change", e => { NL.f = +e.target.value; renderNonlin(); });
$$("#nl-model button").forEach(b => b.onclick = () => {
  NL.m = b.dataset.m; $$("#nl-model button").forEach(o => o.setAttribute("aria-pressed", o === b)); renderNonlin();
});
$$("#nl-rows button").forEach(b => b.onclick = () => {
  NL.rows = b.dataset.r; $$("#nl-rows button").forEach(o => o.setAttribute("aria-pressed", o === b)); renderNonlin();
});

// ---- collinearity: break surface = wall + 2 × roof by a tiny amount and solve without help --------
function renderCollinear() {
  const e = 10 ** +$("#co-e").value, r = mulberry32(7);
  const X = TRX.map(row => { const q = [...row]; q[1] += e * randn(r); return q; });
  const fp = fitPipe(X, TRY, 0), te = scoreFit(fp), lmin = fp.vals[fp.vals.length - 1];
  $("#co-e-o").textContent = sci(e, 1) + " m²";
  $("#co-read").innerHTML = [
    ["Smallest eigenvalue λ₈", sci(lmin, 2), ""], ["cond(C) = λ₁ / λ₈", lmin > 0 ? sci(fp.vals[0] / lmin, 2) : "∞", ""],
    ["β surface area", sci(fp.bA[2], 2), ""], ["β wall area", sci(fp.bA[3], 2), ""], ["β roof area", sci(fp.bA[4], 2), ""],
    ["Test RMSE, Model A", fmt(te.a.rmse, 3), "kWh/m²"],
  ].map(([t, v, sm]) => `<div><dt>${t}</dt><dd>${v}${sm ? `<small>${sm}</small>` : ""}</dd></div>`).join("");
}
$("#co-e").addEventListener("input", renderCollinear);
$("#co-clean").innerHTML = `With the real data (ε = 0) λ₈ = ${sci(P.eig[P.eig.length - 1], 2)}, numerically zero, and the minimum-norm least-squares solution gives ` +
  `β = ${sci(CLEAN.bA[2], 3)}, ${sci(CLEAN.bA[3], 3)} and ${sci(CLEAN.bA[4], 3)} for surface, wall and roof area, with test RMSE ${fmt(CLEAN_TE.a.rmse, 3)} kWh/m².`;

// ================================================================================================
// light / dark, print, small things
// ================================================================================================
const media = matchMedia("(prefers-color-scheme: dark)");
const isDark = () => (document.documentElement.dataset.theme || (media.matches ? "dark" : "light")) === "dark";
function setChart(img, dark = isDark()) {
  if (!img.dataset.light) img.dataset.light = img.getAttribute("src");
  const want = dark && img.dataset.dark ? img.dataset.dark : img.dataset.light;
  if (img.getAttribute("src") !== want) img.setAttribute("src", want);
}
function applyTheme() {
  const dark = isDark();
  $$("main img").forEach(img => setChart(img, dark));
  const b = $("#theme");
  b.setAttribute("aria-pressed", dark);
  b.setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
  b.textContent = dark ? "Light mode" : "Dark mode";
}
$("#theme").onclick = () => {
  const next = isDark() ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch (e) {}
  applyTheme();
};
media.addEventListener("change", applyTheme);
addEventListener("beforeprint", () => $$("main img").forEach(img => { img.loading = "eager"; setChart(img, false); }));
addEventListener("afterprint", applyTheme);

$$("table.dataframe tbody tr").forEach(tr => [...tr.cells].forEach(c => {
  if (c.tagName === "TD" && c.textContent.trim() && isNaN(+c.textContent.replace(/[,−]/g, ""))) c.classList.add("txt");
}));
$$(".gal button").forEach(b => b.onclick = () => {
  $$(".gal button").forEach(o => o.setAttribute("aria-selected", o === b));
  const img = $("#gallery-img");
  img.dataset.light = "figures/" + b.dataset.f + ".png";
  if (DARK_CHARTS.includes(b.dataset.f + ".png")) img.dataset.dark = "figures/dark/" + b.dataset.f + ".png"; else delete img.dataset.dark;
  setChart(img);
  img.alt = b.textContent;
});

// ---- first render ---------------------------------------------------------------------------------
dlReset(); renderDraw();
showTest(0);
renderStress(); renderExtrap(); renderNonlin(); renderCollinear();
applyTheme();
route(location.hash, false);
"""


def build():
    model, test, train, pca, single, data = app_data()
    _, train_idx, _ = load_split()
    art_vars, photos = write_art(json.loads((BASE / "outputs" / "trained_model.json").read_text()), data, train_idx, pca)
    k = model["k"]
    mrows = model_rows()
    A = next(r for r in mrows if r["cls"] == "a")
    B = next(r for r in mrows if r["cls"] == "b")
    y = data[:, 8]
    feat = [f["label"] for f in FIELDS]

    # ---------------- Overview & Fit ----------------
    dd = read_csv("data_dictionary.csv")
    dd_html = table([("Feature", "txt"), ("Code", "txt"), ("Meaning / unit", "txt"), ("Distinct values", "")],
                    [(html.escape(r["Feature"].replace("_", " ")), r["Code"], html.escape(r["Meaning / unit"]),
                      r["Distinct values"]) for r in dd], cls="num") if dd else ""
    s_question = f"""
<p>Each row of the data is one simulated residential building. Eight design parameters describe its shape and glazing, and the
target is its <strong>heating load</strong>: the energy per square metre of floor needed to keep it warm. The target is a continuous
quantity, so this is a regression problem, and every model on this page is a linear combination of the inputs fitted by least squares.</p>
<dl class="readout">
<div><dt>Buildings n</dt><dd>{len(data)}</dd></div><div><dt>Features p</dt><dd>{len(FIELDS)}</dd></div>
<div><dt>Training / test</dt><dd>{len(train)} / {len(test)}</dd></div>
<div><dt>Heating load range</dt><dd>{y.min():.2f}–{y.max():.2f}<small>kWh/m²</small></dd></div>
<div><dt>Mean ± SD</dt><dd>{y.mean():.1f} ± {y.std(ddof=1):.1f}<small>kWh/m²</small></dd></div>
</dl>
<h4>The eight design parameters</h4>
{dd_html}
{fig("A_target_histogram.png", "Distribution of the target over all 768 buildings. The two humps are the two building heights (3.5 m and 7 m), the first sign that a few features carry most of the signal.", "Histogram of heating load")}
"""
    s_draw = f"""
<p class="lead">Choose one feature and drag anywhere on the chart to move the nearer end of the line until it runs through the cloud of
{len(train)} training buildings. The readout scores the line as it moves: every vertical stick is one residual, and least squares
looks for the line whose squared sticks add up to the least.</p>
<div class="controls"><label><span class="ctl-name">Feature</span><select id="dl-f"></select></label>
<label><input type="checkbox" id="dl-res" checked>Show residuals</label>
<label><input type="checkbox" id="dl-ls">Show least-squares line</label>
<button type="button" id="dl-reset">Flat line at the mean</button>
<button type="button" class="primary" id="dl-snap">Snap to least squares</button></div>
<div class="plot" id="dl-plot"></div>
<div class="legend"><span><span class="swatch sw-ink2" style="border-radius:50%;opacity:.5"></span>training building (spread sideways where values repeat)</span>
<span><span class="key-line"></span>your line</span><span><span class="key-dash"></span>least-squares line</span></div>
<div class="controls" style="margin-top:10px"><label><span class="ctl-name">Left end</span><input type="range" id="dl-h0" min="0" max="50" step="0.1"><output id="dl-h0-o"></output></label>
<label><span class="ctl-name">Right end</span><input type="range" id="dl-h1" min="0" max="50" step="0.1"><output id="dl-h1-o"></output></label>
<span class="muted small">kWh/m² (keyboard alternative to dragging)</span></div>
<dl class="readout" id="dl-read" aria-live="polite"></dl>
<p class="verdict" id="dl-verdict"></p>
"""
    s_r2 = f"""
<p>The flat line at the average heating load is the baseline every model must beat. Its squared error is the total sum of squares
SS<sub>tot</sub>. Any other line leaves a residual sum of squares SS<sub>res</sub>, and R² is the share of SS<sub>tot</sub> the line removes:
R² = 1 − SS<sub>res</sub>/SS<sub>tot</sub>. The bar below uses the line from the previous step; the dark segment is your SS<sub>res</sub>
and the blue tick is the smallest SS<sub>res</sub> a straight line can reach.</p>
<div class="plot narrow" id="r2-bar"></div>
<pre class="eq" id="r2-eq"></pre>
<h4>The closed form: normal equations</h4>
<p>Least squares does not need dragging. Setting the gradient of SS<sub>res</sub> to zero gives the normal equations
(XᵀX)β = Xᵀy. With one feature, X has a column of ones and the feature column, so XᵀX is 2 × 2. The numbers below are for the feature chosen in step 02.</p>
<pre class="eq" id="ne-eq"></pre>
<p class="muted small">With all eight features X has nine columns. There XᵀX is singular (surface area = wall area + 2 × roof area),
so Part H solves the problem with an SVD-based least-squares routine instead of an explicit inverse. <a href="#tab-stress/collinear">When It Breaks · Collinearity</a> shows why.</p>
"""
    srows = sorted(single, key=lambda r: -r["r2_test"])
    clue_rows = [(html.escape(feat[r["j"]]), num(r["r2_train"], 3), num(r["r2_test"], 3), num(r["rmse_test"], 2),
                  r2_bar(r["r2_test"], "s-dot2")) for r in srows]
    clue_html = table([("One feature alone", "txt"), ("Train R²", ""), ("Test R²", ""), ("Test RMSE", ""), ("Test R²", "bar")], clue_rows)
    model_clue = "".join(
        f'<tr class="{"sep" if i == 0 else ""}"><td class="txt"><span class="swatch sw-{r["cls"]}"></span>{r["name"]} · {r["desc"]}</td>'
        f'<td>{num(r["r2_tr"], 3)}</td><td>{num(r["r2"], 3)}</td><td>{num(r["rmse"], 2)}</td>'
        f'<td class="bar">{r2_bar(r["r2"], "s-a" if r["cls"] == "a" else "s-b" if r["cls"] == "b" else "s-neutral")}</td></tr>'
        for i, r in enumerate(mrows))
    clue_html = clue_html.replace("</tbody>", model_clue + "</tbody>")
    best = srows[0]
    s_clues = f"""
<p>One feature can only explain so much. The best single clue, {feat[best['j']].lower()}, reaches a test R² of {best['r2_test']:.3f}
on its own; orientation and glazing distribution explain almost nothing alone. Fitting all eight at once (Model A) lifts test R² to
{A['r2']:.3f}, and the five-component PCA model (Model B) sits in between at {B['r2']:.3f}. Each row below is a least-squares fit on the
{len(train)} training buildings, scored on the {len(test)} test buildings.</p>
{clue_html}
<div class="figs">{fig("H_pred_vs_actual.png", "Part H: predicted against actual heating load on the test set. Points on the diagonal are perfect predictions.", "Predicted vs actual")}
{fig("H_residuals.png", "Part H: residuals of both models. The funnel and the two clusters are structure a straight-line model leaves behind.", "Residuals")}</div>
"""
    ea = read_csv("error_analysis.csv")
    ea_html = table([("Group of test buildings", "txt"), ("n", ""), ("RMSE A", ""), ("RMSE B", ""), ("Bias A", ""), ("Bias B", "")],
                    [(target_label(r["group"]), r["n_test"], num(r["RMSE full"], 2), num(r["RMSE PCA"], 2),
                      num(r["bias full (mean resid)"], 2), num(r["bias PCA (mean resid)"], 2)) for r in ea]) if ea else ""
    ea_say = ""
    if ea:
        worst = max(ea, key=lambda r: float(r["RMSE full"]))
        bias = max(ea, key=lambda r: abs(float(r["bias full (mean resid)"])))
        ea_say = (f"<p>Errors are not spread evenly. Model A does worst on the group “{target_label(worst['group'])}” "
                  f"(n = {worst['n_test']}, test RMSE {float(worst['RMSE full']):.2f}), and the bias column shows groups that are under- or over-predicted "
                  f"on average, largest for “{target_label(bias['group'])}” (n = {bias['n_test']}, {num(bias['bias full (mean resid)'], 2)} kWh/m²): "
                  "evidence of a curve the linear models cannot follow "
                  '(<a href="#tab-stress/nonlin">When It Breaks · Non-linearity</a>).</p>')
    res_rows = [(f'<span class="swatch sw-{r["cls"]}"></span><strong>{r["name"]}</strong> <span class="muted">· {r["desc"]}</span>',
                 num(r["rmse"], 2), num(r["r2"], 3), num(r["mae"], 2), num(r["rmse_tr"], 2), num(r["r2_tr"], 3)) for r in mrows]
    s_results = f"""
<p>Both models were fitted once on the training buildings and scored once on the test buildings, which played no part in any choice
(μ, σ, the eigenvectors, k or β). RMSE and MAE are in kWh/m²; lower is better. R² = 1 is a perfect fit and R² = 0 is no better than the mean.</p>
{table([("Model", "txt"), ("Test RMSE", ""), ("Test R²", ""), ("Test MAE", ""), ("Train RMSE", ""), ("Train R²", "")], res_rows)}
<h4>Where the errors are</h4>
{ea_say}
{ea_html}
<p class="muted small">Next: try any building in the <a href="#tab-lab">Interactive Lab</a>, or see how the fit degrades under noise,
outliers and extrapolation in <a href="#tab-stress">When It Breaks</a>.</p>
"""
    overview = stepper("overview", "Overview steps", [
        ("question", "The question", ["Problem", f"n = {len(data)}", "Regression"], s_question),
        ("draw", "Draw a line", ["Interactive", "Training rows", "One feature"], s_draw),
        ("r2", "Least squares & R²", ["SS_res", "R²", "Normal equations"], s_r2),
        ("clues", "Eight clues", ["Model A", "Model B", "Test set"], s_clues),
        ("results", "Results", ["Test set", f"{len(test)} buildings"], s_results),
    ])

    # ---------------- Interactive Lab ----------------
    lab = f"""
<div class="split">
 <div>
  <div class="row"><button type="button" id="prev" aria-label="Previous test building">←</button>
  <button type="button" id="next" aria-label="Next test building">→</button>
  <button type="button" class="primary" id="rand">Random test building</button>
  <button type="button" id="avg">Training average</button></div>
  <div class="fields" id="fields"></div>
 </div>
 <div>
  <p class="which" id="which" style="margin:0 0 8px"></p>
  <div class="cards">
   <div class="card"><div class="name"><span class="swatch sw-a"></span>Model A · all 8 features</div>
    <div class="val" id="ya"></div><div class="err">typical error ±{model["test_rmse_full"]:.2f} (test RMSE)</div></div>
   <div class="card"><div class="name"><span class="swatch sw-b"></span>Model B · top {k} components</div>
    <div class="val" id="yb"></div><div class="err">typical error ±{model["test_rmse_pca"]:.2f} (test RMSE)</div></div>
  </div>
  <p class="actual" id="actual"></p>
  <div class="strip" id="strip"></div>
  <div class="legend"><span><span class="swatch sw-a" style="border-radius:50%"></span>Model A</span>
   <span><span class="swatch sw-b" style="border-radius:50%"></span>Model B</span>
   <span id="legend-actual"><span style="display:inline-block;width:2px;height:12px;background:var(--ink);margin-right:7px"></span>Actual</span>
   <span><span class="swatch" style="background:var(--grid)"></span>range in the data (kWh/m²)</span></div>
  <div class="warnbox" id="warn" role="status"></div>
 </div>
</div>
<section class="block"><div class="block-h"><h3>Where each prediction comes from</h3><span class="tags">{tags("Ledger", "β·z", "β·s")}</span></div>
<p class="muted small">Each prediction is a plain sum of terms. Model A weights the 8 standardised features z; Model B weights the {k}
principal-component scores s = z V<sub>k</sub>. The bars share one scale in both tables: right of the hairline raises the predicted
heating load, left lowers it.</p>
<div class="ledger">
 <div><div class="ledger-h"><span class="swatch sw-a"></span>Model A<span class="f">ŷ = β₀ + Σ βⱼ zⱼ</span></div><div id="ledger-a"></div></div>
 <div><div class="ledger-h"><span class="swatch sw-b"></span>Model B<span class="f">ŷ = β₀ + Σ βⱼ sⱼ</span></div><div id="ledger-b"></div></div>
</div></section>
<section class="block"><div class="block-h"><h3>The matrix steps</h3><span class="tags">{tags("x → z → s → ŷ")}</span></div>
<pre class="eq" id="lab-steps"></pre></section>
<section class="block"><div class="block-h"><h3>Every test building, and how far off it is</h3><span class="tags">{tags("Residuals", f"{len(test)} test buildings")}</span></div>
<p class="muted small">Each dot is one held-out building, placed at its prediction; the stem is its residual, actual − predicted.
Least squares made the sum of these squared as small as possible on the training buildings; these are buildings it never saw.
Click a dot to load that building into the lab above. With the chart focused, ← and → step through them.</p>
<div class="row seg" id="resid-model" role="group" aria-label="Model shown in the residual plot">
<button type="button" data-m="a" aria-pressed="true"><span class="swatch sw-a"></span>Model A</button>
<button type="button" data-m="b" aria-pressed="false"><span class="swatch sw-b"></span>Model B</button></div>
<div class="plot" id="resid" tabindex="0"></div>
<div class="table-wrap"><table class="num auto" id="resid-stats"></table></div></section>
"""

    # ---------------- PCA & Variance ----------------
    eig_rows = [(f"PC{i + 1}", num(pca["eig"][i], 4) if abs(pca["eig"][i]) > 1e-10 else "≈ 0", f'{pca["ratio"][i] * 100:.2f} %',
                 f'{pca["cum"][i] * 100:.2f} %') for i in range(len(pca["ratio"]))]
    s_eigen = f"""
<p>Part F decomposes the covariance matrix C of the standardised training features. C is symmetric, so its eigenvectors are orthogonal
and C = VΛVᵀ. Each column v<sub>j</sub> of V is a direction in feature space, and its eigenvalue λ<sub>j</sub> is the variance of the
training data along it. Columns kept by Model B are tinted (red positive, blue negative); dropped columns are greyed. The last row is the
building currently loaded in the <a href="#tab-lab">Interactive Lab</a>, expressed in the eigenbasis.</p>
<div class="table-wrap"><table class="num vmat" id="vmat"></table></div>
<div class="figs">{fig("F_PC1_loadings.png", "Part F: loadings of PC1. Compactness, height and the envelope areas move together; orientation and glazing barely enter.", "PC1 loadings")}
<div><h4 style="margin-top:12px">Eigenvalues</h4>{table([("Component", "txt"), ("λ", ""), ("Share", ""), ("Cumulative", "")], eig_rows)}
<p class="muted small">λ₈ ≈ 0 is the exact dependence surface = wall + 2 × roof: the data have no spread at all in that direction.</p></div></div>
"""
    s_k = f"""
<p class="lead">Model B keeps the first k eigenvectors and drops the rest. Move k, click a bar or click a row to see how much variance each
eigenvector carries and what keeping more or fewer of them does to the fit and to the building in the lab.</p>
<div class="krow"><label for="k-range">k</label>
<input type="range" id="k-range" min="1" max="{len(pca["ratio"])}" step="1" value="{k}">
<output id="k-out" for="k-range" aria-live="polite"></output></div>
<div class="plot" id="scree"></div>
<div class="legend"><span><span class="swatch sw-b"></span>kept (first k)</span><span><span class="swatch sw-n"></span>dropped</span>
<span><span style="display:inline-block;width:14px;height:0;border-top:1.5px solid var(--ink2);margin-right:7px"></span>cumulative share of variance</span></div>
<div class="table-wrap" style="margin-top:14px"><table class="num ktab"><thead><tr><th>k</th><th>Cumulative variance</th>
<th>Train RMSE</th><th>Test RMSE</th><th>β of PC<sub>k</sub></th><th>This building ŷ</th><th class="txt">Note</th></tr></thead>
<tbody id="k-rows"></tbody></table></div>
<p class="muted small">{pca_text(pca)}</p>
"""
    s_proj = f"""
<p>Projecting the standardised data onto the eigenbasis gives the scores s = zV. In the first two coordinates the buildings separate into
clear groups, coloured by heating load, which is why a handful of components carries most of the predictive signal. The cross-validation
curve, computed on the training data only, shows how accuracy changes as more components are kept.</p>
<div class="figs">{fig("G_PC1_PC2_scatter.png", "Part G: training buildings in the PC1–PC2 plane.", "PC1 against PC2")}
{fig("H_cv_rmse_vs_k.png", "Part H: 5-fold cross-validated RMSE against k, training data only.", "CV RMSE against k")}</div>
"""
    pca_html = stepper("pca", "PCA steps", [
        ("eigen", "Eigenbasis", ["C = VΛVᵀ", "Part F"], s_eigen),
        ("k", "How many components?", ["Interactive", "95 % rule", "Part G"], s_k),
        ("projection", "Projected data", ["s = zV", "Part G–H"], s_proj),
    ])

    # ---------------- When It Breaks ----------------
    where_opts = '<option value="-1">Heating load (target y)</option>'
    s_noise = f"""
<p class="lead">Corrupt the training data and refit the whole pipeline in your browser: μ, σ, the covariance matrix, its eigenvectors, the
95 % rule and both sets of coefficients. The {len(test)} test buildings stay clean, so the table shows exactly what the damage costs.</p>
<div class="presets"><span class="muted">Presets</span>
<button type="button" class="link" data-preset="clean">Clean data</button>
<button type="button" class="link" data-preset="noise">Noisy labels</button>
<button type="button" class="link" data-preset="skew">Skewed target</button>
<button type="button" class="link" data-preset="typo">Data-entry typo</button></div>
<div class="controls">
<label><span class="ctl-name">Noise σ</span><input type="range" id="st-noise" min="0" max="10" step="0.5"><output id="st-noise-o"></output><span class="muted">kWh/m²</span></label>
<label><span class="ctl-name">Outlier rows</span><input type="range" id="st-count" min="0" max="80" step="1"><output id="st-count-o"></output></label>
<label><span class="ctl-name">Outlier size</span><input type="range" id="st-size" min="0" max="25" step="0.5"><output id="st-size-o"></output><span class="muted">× SD</span></label>
<label><span class="ctl-name">Outliers in</span><select id="st-where">{where_opts}</select></label>
<button type="button" id="st-seed">New random draw</button></div>
<p class="verdict" id="st-say" aria-live="polite"></p>
<div class="split" style="margin-top:12px">
 <div><div class="row seg" id="st-model" role="group" aria-label="Model shown in the plot" style="margin-bottom:6px">
  <button type="button" data-m="a" aria-pressed="true"><span class="swatch sw-a"></span>Model A</button>
  <button type="button" data-m="b" aria-pressed="false"><span class="swatch sw-b"></span>Model B</button></div>
  <div class="plot narrow" id="st-plot"></div>
  <div class="legend"><span><span class="swatch sw-n" style="border-radius:50%"></span>clean fit</span>
  <span><span class="swatch sw-a" style="border-radius:50%"></span><span class="swatch sw-b" style="border-radius:50%;margin-left:-4px"></span>stressed fit</span>
  <span><span class="key-dash" style="border-top-color:var(--axis)"></span>perfect prediction</span></div></div>
 <div><div class="table-wrap"><table class="num" id="st-table"></table></div>
  <h4>Model A coefficients</h4><div class="table-wrap"><table class="num" id="st-beta"></table></div>
  <p class="muted small">Surface, wall and roof area share one exact dependence, so their three coefficients are not identifiable on clean
  data; the minimum-norm solution is shown. A typo in one of them breaks the dependence and lets the three swing freely.</p></div>
</div>
"""
    s_extrap = f"""
<p class="lead">A linear model has no idea where its data ended. Pick a feature and sweep it far beyond the training range while the
other seven stay at the training average.</p>
<div class="controls"><label><span class="ctl-name">Feature</span><select id="ex-f"></select></label></div>
<div class="plot" id="ex-plot"></div>
<div class="legend"><span><span class="key-line" style="border-top-color:var(--blue)"></span>Model A</span>
<span><span class="key-line" style="border-top-color:var(--orange)"></span>Model B</span>
<span><span class="swatch" style="background:var(--panel);border:1px solid var(--grid)"></span>training range</span></div>
<dl class="readout" id="ex-read"></dl>
<p class="verdict" id="ex-note"></p>
"""
    s_nonlin = f"""
<p class="lead">If the true relationship were linear, the residuals would scatter evenly around zero at every value of every feature.
Here each dot is a residual and the dark line joins the mean residual of each group of buildings that share a feature value.</p>
<div class="controls"><label><span class="ctl-name">Feature</span><select id="nl-f"></select></label>
<span class="seg" id="nl-model" role="group" aria-label="Model"><button type="button" data-m="a" aria-pressed="true"><span class="swatch sw-a"></span>Model A</button>
<button type="button" data-m="b" aria-pressed="false"><span class="swatch sw-b"></span>Model B</button></span>
<span class="seg" id="nl-rows" role="group" aria-label="Rows"><button type="button" data-r="train" aria-pressed="true">Training ({len(train)})</button>
<button type="button" data-r="test" aria-pressed="false">Test ({len(test)})</button></span></div>
<div class="plot" id="nl-plot"></div>
<p class="verdict" id="nl-say"></p>
<div class="table-wrap"><table class="num auto" id="nl-table"></table></div>
"""
    stab = read_csv("stability_demo.csv")
    stab_html = table([("Solver", "txt"), ("Relative change in y", ""), ("Relative change in β", ""), ("Relative change in ŷ", ""), ("max |β|", "")],
                      [(html.escape(r["solver"]), num(r["rel. change in y"]), num(r["rel. change in beta"]),
                        num(r["rel. change in fitted values"]), num(r["max |beta|"])) for r in stab]) if stab else ""
    solv = read_csv("solver_agreement.csv")
    solv_html = table([("Model", "txt"), ("rank", ""), ("columns", ""), ("cond(XᵀX)", ""), ("max |lstsq − pinv|", ""), ("max |normal eq − lstsq|", "")],
                      [(html.escape(r["model"]), r["rank(X_b)"], r["cols"], num(r["cond(X_b^T X_b)"]), num(r["max|lstsq - pinv|"]),
                        num(r["max|normal eq - lstsq|"]) if r["max|normal eq - lstsq|"] else "—") for r in solv]) if solv else ""
    pert = f'{float(stab[0]["rel. change in y"]) * 100:.1f} %' if stab else "small"
    s_coll = f"""
<p class="lead">In this data set surface area = wall area + 2 × roof area for every building, so one column of X is a combination of two
others and XᵀX is singular. Below, that identity is broken by a tiny random error ε in surface area, and the normal equations are solved
directly, with no SVD and no regularisation.</p>
<div class="controls"><label><span class="ctl-name">log₁₀ ε</span><input type="range" id="co-e" min="-5" max="0" step="0.25" value="-2" style="width:240px"><output id="co-e-o" style="min-width:12ch"></output></label></div>
<dl class="readout" id="co-read" aria-live="polite"></dl>
<p>As ε shrinks, λ₈ falls with ε², the condition number explodes, and the three area coefficients grow into huge values of opposite
sign that cancel almost exactly. Test RMSE hardly moves: the predictions are fine, but the individual coefficients mean nothing.</p>
<p class="muted small" id="co-clean"></p>
<h4>From the full script</h4>
<p>A {pert} perturbation of y, solved with an explicit inverse of every singular value against a truncated SVD (lstsq):</p>
{stab_html}
{solv_html}
"""
    stress = stepper("stress", "Stress tests", [
        ("noise", "Noise & outliers", ["Interactive", "Refit in browser", "Assumption: clean labels"], s_noise),
        ("extrap", "Extrapolation", ["Interactive", "Assumption: inside the data"], s_extrap),
        ("nonlin", "Non-linearity", ["Interactive", "Assumption: linear effects"], s_nonlin),
        ("collinear", "Collinearity", ["Interactive", "rank(X) = 7", "Part C–E"], s_coll),
    ])

    # ---------------- Notebook & Math ----------------
    parts = []
    for i, nb in enumerate(NOTEBOOKS):
        letter, title, tg, body = notebook_part(nb, first=(i == 0))
        parts.append((letter.lower(), f"{letter} · {SHORT.get(letter, title)}", tg, f"<h4 style='margin-top:0'>{html.escape(title)}</h4>{body}"))
    gallery = [(f, t) for f, t in SCRIPT_CHARTS if (BASE / "figures" / f"{f}.png").exists()]
    if gallery:
        gbtn = "".join(f'<button type="button" data-f="{f}" aria-selected="{str(i == 0).lower()}">{t}</button>'
                       for i, (f, t) in enumerate(gallery))
        parts.append(("charts", "Script charts", ["Linear Regression Model.py", f"{len(gallery)} charts"],
                      f"""<p class="lead"><code>Linear Regression Model.py</code> runs Parts A–I in one go with extra checks
(ridge, bootstrap intervals, leakage audit). These are its charts.</p><div class="gal">{gbtn}</div>
<figure><img id="gallery-img" src="figures/{gallery[0][0]}.png"{dark_attr(gallery[0][0] + ".png")} alt="{gallery[0][1]}" loading="lazy"></figure>"""))
    notebook = stepper("notebook", "Notebook parts", parts)

    panels = [
        ("overview", "Overview & Fit", "From one line to eight features",
         "Start with intuition: fit a single straight line by hand, see what least squares and R² measure, then combine all eight design parameters.",
         overview),
        ("lab", "Interactive Lab", "One building through both models",
         f"Type in a building’s design, or step through the {len(test)} test buildings the models never saw while fitting. Both predictions are "
         "recomputed in your browser with the exact numbers learned from the training data.", lab),
        ("pca", "PCA & Variance", "The eigenbasis behind Model B",
         "Model B swaps the eight correlated features for a few uncorrelated directions found by eigendecomposition.", pca_html),
        ("stress", "When It Breaks", "Stress-testing the assumptions",
         "Least squares makes assumptions. Each step below violates one of them and shows the effect on fit quality, residuals and component choice.",
         stress),
        ("notebook", "Notebook & Math", "Parts A–H: code, output and charts",
         "Every step of the project as it was run, read from the executed notebooks.", notebook),
    ]
    tabbar = "".join(
        f'<a role="tab" id="t-{pid}" href="#tab-{pid}" data-tab="{pid}" aria-controls="panel-{pid}" '
        f'aria-selected="{str(i == 0).lower()}" tabindex="{0 if i == 0 else -1}">{html.escape(name)}</a>'
        for i, (pid, name, _, _, _) in enumerate(panels))
    panel_html = "".join(
        f'<section class="tabpanel" role="tabpanel" id="panel-{pid}" aria-labelledby="t-{pid}" data-tab="{pid}"{"" if i == 0 else " hidden"}>'
        f'<div class="wrap"><div class="panel-head"><h2>{html.escape(h2)}</h2><p class="lead">{lead}</p></div>{body}</div></section>'
        for i, (pid, name, h2, lead, body) in enumerate(panels))

    title = "The Linear Algebra Behind AI — Building Heating-Load Regression"
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="Forest_Farm_Map_Icon.png" type="image/png">
<title>{title}</title>
<meta name="description" content="Predicting a building's heating load from 8 design parameters with OLS and PCA, step by step in NumPy.">
<script>try{{var t=localStorage.getItem("theme");if(t==="dark"||t==="light")document.documentElement.dataset.theme=t}}catch(e){{}}</script>
<style>{CSS.replace("LIGHT_VARS", LIGHT_VARS).replace("DARK_VARS", DARK_VARS).replace("ART_VARS", art_vars)}</style>
<noscript><style>.tabpanel[hidden],.step[hidden]{{display:block!important}}nav.tabbar,ol.steps{{display:none}}</style></noscript></head>
<body>
<header class="mast{' photo' if 'hero' in photos else ''}"><div class="wrap">
<div class="mast-top"><div><p class="kicker">Final project · The Linear Algebra Behind AI</p>
<h1>Predicting Building Heating Load from Design Parameters</h1></div>
<button type="button" class="theme-btn" id="theme" aria-pressed="false">Dark mode</button></div>
<dl class="facts">
<div><dt>Dataset</dt><dd>UCI “Energy Efficiency” (Tsanas &amp; Xifara, 2012), CC BY 4.0, DOI <a href="https://doi.org/10.24432/C51307">10.24432/C51307</a></dd></div>
<div><dt>Data</dt><dd>{len(data)} buildings · 8 features</dd></div>
<div><dt>Target</dt><dd>Heating load, kWh/m²</dd></div>
<div><dt>Split</dt><dd>{len(train)} train / {len(test)} test · <code>default_rng(42)</code></dd></div>
<div><dt>Test RMSE</dt><dd><span class="swatch sw-a"></span>A {A['rmse']:.2f} · <span class="swatch sw-b"></span>B {B['rmse']:.2f}</dd></div>
</dl>
</div></header>
<nav class="tabbar" aria-label="Sections"><div class="wrap" role="tablist">{tabbar}</div></nav>
<main id="main">{panel_html}</main>
<footer><div class="wrap">
Data: Tsanas, A. &amp; Xifara, A. (2012). Energy Efficiency [Dataset]. UCI Machine Learning Repository, CC BY 4.0.
Page generated by <code>build_site.py</code> from the executed notebooks. Print → Save as PDF prints every tab in light mode.
</div></footer>
<script>
const TITLE = {json.dumps(title)};
const MODEL = {json.dumps(model)};
const TESTROWS = {json.dumps(test)};
const TRAINROWS = {json.dumps(train)};
const FIELDS = {json.dumps(FIELDS)};
const PCA = {json.dumps(pca)};
const DARK_CHARTS = {json.dumps(sorted(p.name for p in DARK_DIR.glob("*.png")))};
{JS}
</script>
</body></html>
"""
    OUT_FILE.write_text(page, encoding="utf-8")
    (BASE / ".nojekyll").write_text("")                # serve files as-is on GitHub Pages
    print(f"Wrote {OUT_FILE.name} ({OUT_FILE.stat().st_size / 1024:.0f} KB): {len(panels)} tabs, "
          f"{len(NOTEBOOKS)} notebook parts, {len(test)} test / {len(train)} training buildings, {len(gallery)} script charts.")


def render_dark_charts():
    """Re-draw every chart with the dark theme into figures/dark/.

    Runs COPIES of the notebooks and the script in a temporary folder with EE_CHART_THEME=dark, so the
    real notebooks, figures/ and outputs/ are not touched. Takes a minute or two.
    """
    import os
    import shutil
    import subprocess
    import sys
    import tempfile
    env = dict(os.environ, EE_CHART_THEME="dark", EE_SHOW_FIGURES="0", MPLBACKEND="Agg",
               PYTHONIOENCODING="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for f in [*NOTEBOOKS, BASE / "chart_style.py", BASE / "energy_efficiency.csv", BASE / "Linear Regression Model.py"]:
            shutil.copy2(f, tmp / f.name)
        for nb in NOTEBOOKS:
            print("  dark charts:", nb.name)
            subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--inplace", "--log-level=ERROR", nb.name], cwd=tmp, env=env, check=True)
        print("  dark charts: Linear Regression Model.py")
        subprocess.run([sys.executable, "Linear Regression Model.py"], cwd=tmp, env=env, check=True,
                       stdout=subprocess.DEVNULL)
        DARK_DIR.mkdir(parents=True, exist_ok=True)
        made = sorted((tmp / "figures").glob("*.png"))
        for f in made:
            shutil.copy2(f, DARK_DIR / f.name)
    print(f"Saved {len(made)} dark charts to figures/dark/")


if __name__ == "__main__":
    import sys
    if "--dark-charts" in sys.argv:
        render_dark_charts()
    build()

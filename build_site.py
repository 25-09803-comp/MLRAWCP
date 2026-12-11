"""Build index.html: the project's web page (GitHub Pages).

    python build_site.py                 # rebuild the page
    python build_site.py --dark-charts   # also re-draw the dark-mode copies of the charts (1-2 minutes)

The page has two parts:
  1. "Try the model": type in a building (or step through the 154 test buildings) and see both
     models' predictions with every matrix step, computed in the browser from outputs/trained_model.json.
  2. The report: every Part A-H notebook as code + output + charts, read from the executed notebooks.

Run it again after re-running the notebooks or "Linear Regression Model.py" so the page shows the new results.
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

# Page colours. Dark mode uses its own steps (checked against the dark surface), not an inversion.
LIGHT_VARS = ("color-scheme:light;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;--surface:#ffffff;"
              "--panel:#f6f7f9;--nav:rgba(255,255,255,.94);--blue:#257de0;--orange:#f47230;--aqua:#00b894;"
              "--neutral:#c4c4c4;--tint:#e3eefb;--tint-line:#b7d3f5;--btn:#257de0;--btn-hover:#1f6dc6;"
              "--label-code:#2a6db5;--label-out:#2f7a55;--error:#b3261e;--warn-bg:#fff7e6;--warn-line:#e0b25c;"
              "--tk-key:#8a3ffc;--tk-str:#1a7f37;--tk-com:#7a7a7a;--tk-num:#c24e00;--tk-fn:#0f62a8")
DARK_VARS = ("color-scheme:dark;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--surface:#191919;"
             "--panel:#222324;--nav:rgba(25,25,25,.94);--blue:#338ced;--orange:#e76624;--aqua:#00a888;"
             "--neutral:#5a5a5a;--tint:rgba(51,140,237,.20);--tint-line:#2f5f96;--btn:#2370cd;--btn-hover:#1b64be;"
             "--label-code:#6aabf1;--label-out:#53c556;--error:#ff8a80;--warn-bg:#2e2412;--warn-line:#8a6a26;"
             "--tk-key:#c3a6ff;--tk-str:#7ee08a;--tk-com:#8c8c8c;--tk-num:#ffab70;--tk-fn:#79c0ff")


def dark_attr(png_name):
    """data-dark attribute when a dark-theme copy of this chart exists."""
    return f' data-dark="figures/dark/{png_name}"' if (DARK_DIR / png_name).exists() else ""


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


# ---- notebooks -> report sections -------------------------------------------------------------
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


def notebook_section(path, first):
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    letter = path.name.split("_")[1]
    head = src_of(cells[0]).splitlines()
    title = head[0].lstrip("# ").strip()
    title = title.split("—", 1)[1].strip() if "—" in title else title
    lead = [l for l in head[1:] if l.strip() and not l.startswith(("**Final Project", "---", "**Student"))]
    body = [f'<p class="lead">{html.escape(" ".join(lead))}</p>' if lead else ""]

    for cell in cells[1:]:
        s = src_of(cell).strip()
        if not s:
            continue
        if cell["cell_type"] == "markdown":
            if s.startswith(("### Answer these", "### Save your work")):
                continue
            if s.startswith("**Q") and "Your answer" in s:
                continue
            cls = "task" if s.startswith("**What to do") else "note"
            body.append(f'<div class="{cls}">{md(s)}</div>')
            continue
        if s.startswith("%store"):
            continue
        if not first and s.startswith("import numpy as np"):
            continue                                  # same setup cell in every notebook: shown once (Part A)
        saved = re.findall(r'savefig\(FIG\s*/\s*"([^"]+)"\)', s)
        has_chart = any("image/png" in o.get("data", {}) for o in cell.get("outputs", []))
        code = f'<pre class="code"><code>{code_html(s)}</code></pre>'
        if has_chart:
            code = f'<details class="code-fold"><summary>Show plotting code</summary>{code}</details>'
        else:
            code = f'<div class="label">Python code</div>{code}'
        out = render_outputs(cell, saved)
        out = f'<div class="label out">Output</div><div class="output">{out}</div>' if out and not has_chart else (
            f'<div class="output charts">{out}</div>' if out else "")
        body.append(f'<div class="cell">{code}{out}</div>')

    return (f'<section id="part-{letter.lower()}" class="part"><div class="eyebrow">Part {letter}</div>'
            f'<h2>{html.escape(title)}</h2>{"".join(body)}</section>'), letter, title


# ---- data for the app -------------------------------------------------------------------------
def app_data():
    m = json.loads((BASE / "outputs" / "trained_model.json").read_text())
    rows = list(csv.reader((BASE / "energy_efficiency.csv").read_text().splitlines()))[1:]
    data = np.array([[float(v) for v in r[:9]] for r in rows if r])
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(data))
    n_train = int(round((1 - TEST_FRACTION) * len(data)))
    test_idx = np.sort(perm[n_train:])
    test = [[round(float(v), 4) for v in data[i]] + [int(i)] for i in test_idx]   # x1..x8, y, row number
    keys = ["features", "k", "mu", "sigma", "V_k", "beta_full", "beta_pca", "train_min", "train_max",
            "test_rmse_full", "test_rmse_pca"]
    model = {k: m[k] for k in keys}
    model["y_range"] = [float(data[:, 8].min()), float(data[:, 8].max())]
    return model, test, pca_data(m, data, perm[:n_train], test_idx)


def pca_data(m, data, train_idx, test_idx):
    """Everything the "How many components?" explorer needs: all 8 eigenvectors, their variance share,
    and the PCA regression refitted for every k on the same training rows (lstsq, like Part H)."""
    rows = list(csv.reader((BASE / "outputs" / "loadings.csv").read_text().splitlines()))
    assert [r[0] for r in rows[1:]] == m["features"], "loadings.csv rows are not in feature order"
    V = np.array([[float(v) for v in r[1:]] for r in rows[1:]])
    with open(BASE / "outputs" / "eigen_table.csv", newline="") as f:
        eig = list(csv.DictReader(f))
    ratio = [max(float(r["explained var ratio"]), 0.0) for r in eig]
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
    return {"V": [[round(float(v), 10) for v in r] for r in V], "ratio": ratio,
            "cum": list(np.cumsum(ratio) / sum(ratio)), "betas": betas,
            "rmse_train": rmse_tr, "rmse_test": rmse_te, "k_rule": k_rule, "nested": bool(nested),
            "notes": {str(k): v for k, v in notes.items()}}


def results_rows():
    with open(BASE / "outputs" / "model_comparison.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    names = {"Full standardised OLS": ("Model A", "all 8 standardised features", "a"),
             "PCA-reduced OLS": ("Model B", "top k principal components", "b"),
             "Ridge (optional)": ("Ridge", "optional check, 8 features", "r"),
             "Mean baseline": ("Baseline", "always predicts the training mean", "n")}
    order = ["Full standardised OLS", "PCA-reduced OLS", "Mean baseline"]
    out = []
    for key in order:
        r = next((r for r in rows if r["Model"] == key), None)
        if r:
            n, d, c = names[key]
            rmse = next(v for k, v in r.items() if k.startswith("Test RMSE"))
            if key.startswith("PCA"):
                d = f"top {r['Predictors']} principal components"
            out.append((n, d, c,
                        float(rmse), float(r["Test R2"]), float(r["Test MAE"])))
    return out


SCRIPT_CHARTS = [("fig_correlation_matrix", "Correlations"), ("fig_scree_cumvar_loadings", "Scree & loadings"),
                 ("fig_pc1_pc2_scatter", "PC1–PC2"), ("fig_pred_vs_actual", "Predicted vs actual"),
                 ("fig_residuals", "Residuals"), ("fig_model_comparison", "Model comparison")]


# ---- page -------------------------------------------------------------------------------------
CSS = r"""
:root{LIGHT_VARS}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){DARK_VARS}}
:root[data-theme="dark"]{DARK_VARS}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:64px}
body{margin:0;background:var(--surface);color:var(--ink);font:16px/1.6 "Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif}
a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1040px;margin:0 auto;padding:0 24px}
header.hero{border-bottom:1px solid var(--grid);padding:56px 0 36px}
.kicker{font-size:13px;letter-spacing:.08em;text-transform:uppercase;color:var(--ink2);margin:0 0 10px}
h1{font-size:clamp(28px,4vw,40px);line-height:1.15;margin:0 0 10px;font-weight:650;letter-spacing:-.01em}
.sub{font-size:18px;color:var(--ink2);margin:0 0 26px;font-style:italic}
dl.facts{display:grid;grid-template-columns:max-content 1fr;gap:4px 18px;margin:0;font-size:15px}
dl.facts dt{font-weight:600}dl.facts dd{margin:0;color:var(--ink2)}
nav.top{position:sticky;top:0;z-index:5;background:var(--surface);border-bottom:1px solid var(--grid)}
nav.top .wrap{display:flex;gap:4px;align-items:center;overflow-x:auto;height:52px;white-space:nowrap}
nav.top a{color:var(--ink2);font-size:14px;padding:6px 10px;border-radius:3px}
nav.top a:hover{background:var(--panel);color:var(--ink);text-decoration:none}
nav.top a.on{color:var(--ink);background:var(--tint)}
nav.top .brand{font-weight:650;color:var(--ink);margin-right:8px}
section{padding:48px 0 8px}
h2{font-size:28px;line-height:1.2;margin:2px 0 14px;font-weight:650}
h3{font-size:18px;margin:28px 0 10px;font-weight:600}
.eyebrow{font-size:13px;font-weight:600;color:var(--blue);letter-spacing:.06em;text-transform:uppercase}
.lead{font-size:17px;color:var(--ink2);margin:0 0 18px}
.task{border-left:3px solid var(--blue);background:var(--panel);padding:10px 16px;margin:0 0 18px}
.task p,.note p{margin:6px 0}
.note{margin:22px 0 10px}
.cell{margin:18px 0 26px}
.label{font-size:12px;font-weight:600;letter-spacing:.07em;text-transform:uppercase;color:var(--label-code);margin:0 0 6px}
.label.out{color:var(--label-out);margin-top:12px}
pre{margin:0;overflow-x:auto;font:13.5px/1.55 ui-monospace,"Cascadia Mono",Consolas,"SF Mono",Menlo,monospace}
pre.code{background:var(--panel);border:1px solid var(--grid);border-radius:3px;padding:14px 16px}
.output{border-left:3px solid var(--grid);padding:2px 0 2px 16px}
.output.charts{border:0;padding:0}
pre.out-text{color:var(--ink);padding:4px 0}
pre.error{color:var(--error)}
code{font-family:ui-monospace,"Cascadia Mono",Consolas,monospace;font-size:.9em;background:var(--panel);padding:1px 5px;border-radius:4px}
pre code{background:none;padding:0;font-size:inherit}
details.code-fold summary{cursor:pointer;color:var(--ink2);font-size:14px;margin:0 0 8px;width:max-content}
details.code-fold[open] summary{margin-bottom:8px}
figure{margin:10px 0}figure img{display:block;max-width:100%;height:auto;margin:0 auto}
.table-wrap{overflow-x:auto;margin:6px 0}
table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:6px 12px;text-align:right;border-bottom:1px solid var(--grid)}
thead th{color:var(--ink2);font-weight:600;border-bottom:1px solid var(--axis)}
tbody th{text-align:left;font-weight:600}
table.dataframe{border:0}table.dataframe th,table.dataframe td{border:0;border-bottom:1px solid var(--grid)}
table.dataframe thead th{border-bottom:1px solid var(--axis)}td.txt,th.txt{text-align:left}
/* pygments */
.k,.kn,.kc,.ow,.kd,.nd{color:var(--tk-key);font-weight:500}.s,.s1,.s2,.sa,.sd,.si,.se,.sb{color:var(--tk-str)}
.c,.c1,.cm{color:var(--tk-com);font-style:italic}.mi,.mf,.m{color:var(--tk-num)}.nb,.bp,.nf,.fm{color:var(--tk-fn)}
.o{color:var(--ink2)}
/* results table */
.results td:first-child,.results th:first-child{text-align:left}
.swatch{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:8px;vertical-align:0}
.sw-a{background:var(--blue)}.sw-b{background:var(--orange)}.sw-n{background:var(--neutral)}.sw-r{background:var(--aqua)}
.muted{color:var(--ink2)}
/* app */
.app{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:28px;margin-top:8px}
.panel{border:1px solid var(--grid);border-radius:4px;padding:20px}
.fields{display:grid;grid-template-columns:1fr 1fr;gap:12px 16px}
.field label{display:block;font-size:13.5px;font-weight:600;margin-bottom:4px}
.field .hint{font-weight:400;color:var(--ink2)}
.field input{width:100%;font:inherit;font-size:15px;padding:7px 10px;border:1px solid var(--axis);border-radius:3px;background:var(--surface);color:var(--ink);font-family:ui-monospace,"Cascadia Mono",Consolas,monospace;font-size:14px;font-variant-numeric:tabular-nums}
.field input:focus{outline:2px solid var(--blue);outline-offset:-1px;border-color:transparent}
.field input.warn{border-color:var(--warn-line);background:var(--warn-bg)}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:0 0 16px}
button{font:inherit;font-size:14px;padding:7px 12px;border-radius:3px;border:1px solid var(--axis);background:var(--surface);color:var(--ink);cursor:pointer}
button:hover{background:var(--panel)}button.primary{background:var(--btn);border-color:var(--btn);color:#fff}
button.primary:hover{background:var(--btn-hover);border-color:var(--btn-hover)}
.which{font-size:13.5px;color:var(--ink2);margin-left:auto}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.card{border:1px solid var(--grid);border-radius:4px;padding:14px 16px}
.card .name{font-size:13.5px;color:var(--ink2);display:flex;align-items:center}
.card .val{font-size:34px;font-weight:650;line-height:1.15;margin:6px 0 2px;font-variant-numeric:tabular-nums}
.card .val small{font-size:15px;font-weight:500;color:var(--ink2);margin-left:4px}
.card .err{font-size:13.5px;color:var(--ink2)}
.actual{margin:12px 0 0;font-size:15px}
.strip{margin:18px 0 4px}
.warnbox{margin-top:12px;font-size:14px;background:var(--warn-bg);border:1px solid var(--warn-line);border-radius:3px;padding:8px 12px;display:none}
.math{margin-top:16px}
.math summary{cursor:pointer;font-weight:600}
.math{margin-top:22px}.math pre{background:var(--panel);border:1px solid var(--grid);border-radius:3px;padding:14px 16px;margin-top:10px;font-size:13px;white-space:pre-wrap}
.legend{display:flex;gap:16px;font-size:13px;color:var(--ink2);flex-wrap:wrap}
.legend span{display:inline-flex;align-items:center;gap:6px}
/* gallery */
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin:0 0 16px}
.tabs button[aria-selected=true]{background:var(--tint);border-color:var(--tint-line)}
.theme-btn{margin-left:auto;display:inline-flex;align-items:center;gap:6px;padding:6px 10px;font-size:13.5px;color:var(--ink2);flex:none}
.theme-btn svg{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round}
.s-axis{stroke:var(--axis)}.s-tick{fill:var(--ink2)}.s-range{fill:var(--grid)}.s-ring{stroke:var(--surface)}
.s-a{fill:var(--blue)}.s-b{fill:var(--orange)}.s-actual{stroke:var(--ink)}
/* ledger, residual plot, component explorer */
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.small{font-size:14px}
.ledger{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:28px;margin:8px 0 0}
.ledger-h{font-size:13.5px;font-weight:600;display:flex;align-items:center;margin:0 0 4px}
.ledger-h .f{font-weight:400;color:var(--ink2);margin-left:6px;font-family:ui-monospace,"Cascadia Mono",Consolas,monospace;font-size:12.5px}
table.num{width:100%;font-size:13.5px}
table.num th,table.num td{padding:4px 8px}
table.num td{font-family:ui-monospace,"Cascadia Mono",Consolas,"SF Mono",Menlo,monospace;font-size:13px}
table.num td.txt,table.num th.txt{text-align:left;font-family:inherit;font-size:13.5px}
table.num td.bar{width:30%;padding:0 4px}table.num td.bar svg{display:block;width:100%;height:12px}
table.num tfoot td{border-top:1px solid var(--axis);border-bottom:0;font-weight:600}
table.num td.note{text-align:left;font-family:inherit;font-size:13px;color:var(--ink2)}
.seg{gap:0;margin:0 0 10px}.seg button{border-radius:0;display:inline-flex;align-items:center}
.seg button+button{border-left:0}.seg button[aria-pressed=true]{background:var(--tint);border-color:var(--tint-line)}
.plot{overflow-x:auto;margin:4px 0 6px}.plot svg{display:block;width:100%;min-width:620px;height:auto}
.plot:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
.plot circle[data-i],.plot rect[data-k]{cursor:pointer}
.s-grid{stroke:var(--grid)}.s-stem-a{stroke:var(--blue)}.s-stem-b{stroke:var(--orange)}.s-sel{stroke:var(--ink)}
.s-kept{fill:var(--orange)}.s-drop{fill:var(--neutral)}.s-cum{stroke:var(--ink2);fill:none}.s-dot2{fill:var(--ink2)}.s-ink{fill:var(--ink)}.s-onfill{fill:#ffffff}
.krow{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:0 0 6px}
.krow label{font-weight:600;font-family:ui-monospace,"Cascadia Mono",Consolas,monospace}
.krow input[type=range]{width:220px;accent-color:var(--orange)}
.krow output{font-size:14.5px;font-variant-numeric:tabular-nums}
table.ktab tbody tr{cursor:pointer}table.ktab tbody tr:hover td{background:var(--panel)}
table.ktab tbody tr.on td{background:var(--tint)}
footer{border-top:1px solid var(--grid);margin-top:56px;padding:26px 0 48px;color:var(--ink2);font-size:14px}
@media (max-width:820px){.app,.ledger{grid-template-columns:1fr}.fields{grid-template-columns:1fr}.cards{grid-template-columns:1fr 1fr}}
@media print{:root,:root[data-theme]{LIGHT_VARS}
 nav.top,#app,.tabs,.no-print,details.code-fold summary{display:none!important}
 details.code-fold>pre{display:block}section{padding-top:18px;break-inside:auto}.cell{break-inside:avoid}
 body{font-size:12px}pre{font-size:10.5px;white-space:pre-wrap}header.hero{padding-top:0}}
"""

JS = r"""
const M = MODEL, TEST = TESTROWS, F = FIELDS, P = PCA;
const p = M.mu.length, k = M.k;
const $ = s => document.querySelector(s);
const fmt = (v, d = 3) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace("-", "−");
const vec = (a, d = 3) => "[" + a.map(v => fmt(v, d)).join(", ") + "]";
let current = null;                                   // index into TEST when showing a test building

const grid = $("#fields");
F.forEach((f, i) => {
  const lo = M.train_min[i], hi = M.train_max[i];
  grid.insertAdjacentHTML("beforeend",
    `<div class="field"><label for="f${i}">${f.label} <span class="hint">${f.unit}</span></label>
     <input id="f${i}" type="number" step="${f.step}" inputmode="decimal" title="training range ${lo} to ${hi}">
     <div class="hint" style="font-size:12.5px;color:var(--ink2);margin-top:3px">training range ${lo} – ${hi}</div></div>`);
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
  s += `<rect x="${x(M.y_range[0])}" y="27" width="${x(M.y_range[1]) - x(M.y_range[0])}" height="6" rx="3" class="s-range"><title>range of heating loads in the data: ${fmt(M.y_range[0], 1)} to ${fmt(M.y_range[1], 1)}</title></rect>`;
  vals.forEach(([v, color, name, shape]) => {
    s += shape === "line"
      ? `<line x1="${x(v)}" x2="${x(v)}" y1="16" y2="40" class="s-actual" stroke-width="2" stroke-linecap="round"><title>${name}: ${fmt(v, 2)}</title></line>`
      : `<circle cx="${x(v)}" cy="30" r="7" class="${color} s-ring" stroke-width="2"><title>${name}: ${fmt(v, 2)} kWh/m²</title></circle>`;
  });
  return s + `</svg>`;
}

// one forward pass: standardise, project onto all 8 eigenvectors, both models term by term
const sum = a => a.reduce((s, v) => s + v, 0);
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

  const out = F.filter((f, i) => x[i] < M.train_min[i] - 1e-9 || x[i] > M.train_max[i] + 1e-9).map(f => f.label);
  inputs.forEach((el, i) => el.classList.toggle("warn", x[i] < M.train_min[i] - 1e-9 || x[i] > M.train_max[i] + 1e-9));
  const geom = Math.abs(x[1] - (x[2] + 2 * x[3])) > 0.5;
  const msgs = [];
  if (out.length) msgs.push(`<strong>Outside the training range:</strong> ${out.join(", ")}. The prediction is an extrapolation.`);
  if (geom) msgs.push(`<strong>Not a consistent building:</strong> surface area should equal wall area + 2 × roof area (${fmt(x[2] + 2 * x[3], 2)} m²). This exact dependence is why rank(X) = 7.`);
  $("#warn").innerHTML = msgs.join("<br>");
  $("#warn").style.display = msgs.length ? "block" : "none";

  $("#steps").textContent = [
    ["1. Raw features x", `(1\u00d7${p})`, vec(x, 3)],
    ["2. Subtract the training mean", "x \u2212 \u03bc", vec(xc, 3)],
    ["3. Scale by M = diag(1/\u03c3)", "z = (x \u2212 \u03bc)M", vec(z, 3)],
    ["4. Model A", `\u0177 = [1, z] \u00b7 \u03b2_full   (1\u00d7${p + 1})(${p + 1}\u00d71)`, fmt(yA, 3) + " kWh/m\u00b2"],
    ["5. Project onto the eigenbasis", `z V_k   (1\u00d7${p})(${p}\u00d7${k}) \u2192 (1\u00d7${k})`, vec(zk, 3)],
    ["6. Model B", `\u0177 = [1, z V_k] \u00b7 \u03b2_pca   (1\u00d7${k + 1})(${k + 1}\u00d71)`, fmt(yB, 3) + " kWh/m\u00b2"],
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

// ---- residuals of all 154 test buildings, linked to the building in the app ---------------------
const TP = TEST.map(t => { const r = predict(t.slice(0, p)); return {y: t[p], a: r.yA, b: r.yB}; });
const RES = {a: TP.map(d => d.y - d.a), b: TP.map(d => d.y - d.b)};
const RSTEP = 4, RMAX = Math.ceil(Math.max(...RES.a.map(Math.abs), ...RES.b.map(Math.abs)) / RSTEP) * RSTEP;
const stats = res => { const ssr = sum(res.map(v => v * v));
  return {ssr, rmse: Math.sqrt(ssr / res.length), bias: sum(res) / res.length, max: Math.max(...res.map(Math.abs))}; };
const ST = {a: stats(RES.a), b: stats(RES.b)};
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
      .map(([n, key, d]) => `<tr><td class="txt">${n}</td><td>${fmt(ST.a[key], d)}</td><td>${fmt(ST.b[key], d)}</td></tr>`).join("") +
    `<tr><td class="txt">Residual of ${current === null ? "the selected building" : "building " + (current + 1)}</td><td>${sel("a")}</td><td>${sel("b")}</td></tr></tbody>`;
}
$("#resid").addEventListener("click", e => { const c = e.target.closest("circle[data-i]"); if (c) showTest(+c.dataset.i); });
$("#resid").addEventListener("keydown", e => {
  const step = {ArrowRight: 1, ArrowLeft: -1}[e.key];
  if (step) { e.preventDefault(); showTest(current === null ? 0 : current + step); }
});
document.querySelectorAll("#resid-model button").forEach(b => b.onclick = () => {
  rm = b.dataset.m;
  document.querySelectorAll("#resid-model button").forEach(o => o.setAttribute("aria-pressed", o === b));
  renderResid();
});

// ---- component explorer: scree bars, cumulative variance, and the k table ------------------------
let kSel = P.k_rule;
const pct = (v, d = 1) => (v * 100).toFixed(d) + " %";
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
         (Math.abs(Y(P.cum[j]) - Y(v)) < 18 && h > 26                 // would sit under the cumulative dot: label inside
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
  $("#k-out").innerHTML = `keeps <strong>${pct(P.cum[kSel - 1], 2)}</strong> of the variance · ` +
    `${current === null ? "your building" : "building " + (current + 1)}: <strong>${fmt(yK(last.s, kSel), 2)} kWh/m²</strong> · ` +
    `test RMSE ${fmt(P.rmse_test[kSel - 1], 2)}`;
}
const setK = v => { kSel = Math.min(Math.max(+v, 1), P.betas.length); renderK(); };
$("#k-range").addEventListener("input", e => setK(e.target.value));
$("#k-rows").addEventListener("click", e => { const tr = e.target.closest("tr[data-k]"); if (tr) setK(tr.dataset.k); });
$("#scree").addEventListener("click", e => { const r = e.target.closest("rect[data-k]"); if (r) setK(r.dataset.k); });

showTest(0);

// ---- light / dark ----------------------------------------------------------------------------
const media = matchMedia("(prefers-color-scheme: dark)");
const isDark = () => (document.documentElement.dataset.theme || (media.matches ? "dark" : "light")) === "dark";
function setChart(img, dark = isDark()) {
  if (!img.dataset.light) img.dataset.light = img.getAttribute("src");
  const want = dark && img.dataset.dark ? img.dataset.dark : img.dataset.light;
  if (img.getAttribute("src") !== want) img.setAttribute("src", want);
}
function applyTheme() {
  const dark = isDark();
  document.querySelectorAll("main img").forEach(img => setChart(img, dark));
  const b = $("#theme"); if (!b) return;
  b.setAttribute("aria-pressed", dark);
  b.setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
  b.querySelector(".t-label").textContent = dark ? "Light" : "Dark";
  b.querySelector(".i-moon").style.display = dark ? "none" : "";
  b.querySelector(".i-sun").style.display = dark ? "" : "none";
}
$("#theme").onclick = () => {
  const next = isDark() ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch (e) {}
  applyTheme();
};
media.addEventListener("change", applyTheme);
addEventListener("beforeprint", () => document.querySelectorAll("main img").forEach(img => setChart(img, false)));
addEventListener("afterprint", applyTheme);
applyTheme();

// left-align text columns in the notebook tables
document.querySelectorAll("table.dataframe tbody tr").forEach(tr => [...tr.cells].forEach(c => {
  if (c.tagName === "TD" && c.textContent.trim() && isNaN(+c.textContent.replace(/[,−]/g, ""))) c.classList.add("txt");
}));

// chart tabs
document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => {
  document.querySelectorAll(".tabs button").forEach(o => o.setAttribute("aria-selected", o === b));
  const img = $("#gallery-img");
  img.dataset.light = "figures/" + b.dataset.f + ".png";
  if (DARK_CHARTS.includes(b.dataset.f + ".png")) img.dataset.dark = "figures/dark/" + b.dataset.f + ".png"; else delete img.dataset.dark;
  setChart(img);
  $("#gallery-img").alt = b.textContent;
});

// highlight the section in view
const links = [...document.querySelectorAll("nav.top a[href^='#']")];
const obs = new IntersectionObserver(es => es.forEach(e => {
  if (e.isIntersecting) links.forEach(a => a.classList.toggle("on", a.getAttribute("href") === "#" + e.target.id));
}), {rootMargin: "-40% 0px -55% 0px"});
document.querySelectorAll("section[id]").forEach(s => obs.observe(s));
"""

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


def build():
    model, test, pca = app_data()
    sections, nav = [], []
    for i, nb in enumerate(NOTEBOOKS):
        sec, letter, title = notebook_section(nb, first=(i == 0))
        sections.append(sec)
        nav.append(f'<a href="#part-{letter.lower()}" title="{html.escape(title)}">{letter}</a>')

    res = results_rows()
    res_html = "".join(
        f'<tr><td><span class="swatch sw-{c}"></span><strong>{n}</strong> <span class="muted">· {d}</span></td>'
        f'<td>{rm:.2f}</td><td>{r2:.3f}</td><td>{mae:.2f}</td></tr>' for n, d, c, rm, r2, mae in res)
    k = model["k"]
    pca_note = pca_text(pca)

    gallery = [(f, t) for f, t in SCRIPT_CHARTS if (BASE / "figures" / f"{f}.png").exists()]
    gallery_html = ""
    if gallery:
        tabs = "".join(f'<button type="button" data-f="{f}" aria-selected="{str(i == 0).lower()}">{t}</button>'
                       for i, (f, t) in enumerate(gallery))
        gallery_html = f"""
<section id="charts"><div class="eyebrow">Extra</div><h2>All charts from the full script</h2>
<p class="lead"><code>Linear Regression Model.py</code> runs Parts A–I in one go with extra checks
(ridge, bootstrap intervals, leakage audit). These are its charts.</p>
<div class="tabs" role="tablist">{tabs}</div>
<figure><img id="gallery-img" src="figures/{gallery[0][0]}.png"{dark_attr(gallery[0][0] + ".png")} alt="{gallery[0][1]}"></figure></section>"""

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="Forest_Farm_Map_Icon.png" type="image/png">
<title>The Linear Algebra Behind AI — Building Heating-Load Regression</title>
<meta name="description" content="Predicting a building's heating load from 8 design parameters with OLS and PCA, step by step in NumPy.">
<script>try{{var t=localStorage.getItem("theme");if(t==="dark"||t==="light")document.documentElement.dataset.theme=t}}catch(e){{}}</script>
<style>{CSS.replace("LIGHT_VARS", LIGHT_VARS).replace("DARK_VARS", DARK_VARS)}</style></head>
<body>
<header class="hero"><div class="wrap">
<p class="kicker">Final project · The Linear Algebra Behind AI</p>
<h1>Predicting Building Heating Load from Design Parameters</h1>
<p class="sub">A linear algebra and PCA approach to energy-efficient building design</p>
<dl class="facts">
<dt>Dataset</dt><dd>UCI Machine Learning Repository, “Energy Efficiency” (Tsanas &amp; Xifara, 2012), 768 simulated buildings. CC BY 4.0, DOI <a href="https://doi.org/10.24432/C51307">10.24432/C51307</a></dd>
<dt>Target</dt><dd>Heating load (kWh/m²)</dd>
<dt>Predictors</dt><dd>8 design parameters: compactness, surface, wall and roof area, height, orientation, glazing area and its distribution</dd>
<dt>Split</dt><dd>80:20 (614 training / 154 test buildings), <code>numpy.random.default_rng(42)</code>, fixed before any fitting</dd>
<dt>Models</dt><dd>Model A: least squares on all 8 standardised features · Model B: least squares on the top {k} principal components</dd>
</dl>
</div></header>

<nav class="top"><div class="wrap"><a class="brand" href="#top">Heating-load regression</a>
<a href="#app">Try the model</a><a href="#residuals">Residuals</a><a href="#components">Components</a><a href="#results">Results</a>{"".join(nav)}{'<a href="#charts">Charts</a>' if gallery else ''}
<button type="button" class="theme-btn" id="theme" aria-pressed="false" aria-label="Switch to dark mode">
<svg class="i-moon" viewBox="0 0 24 24"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>
<svg class="i-sun" viewBox="0 0 24 24" style="display:none"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
<span class="t-label">Dark</span></button></div></nav>

<main class="wrap" id="top">
<section id="app"><div class="eyebrow">Interactive</div><h2>Try the model</h2>
<p class="lead">Type in a building’s design, or step through the 154 test buildings the models never saw while fitting.
Both predictions are recomputed in your browser with the exact numbers learned from the training data.</p>
<div class="app">
 <div class="panel">
  <div class="row"><button type="button" id="prev" aria-label="Previous test building">‹</button>
  <button type="button" id="next" aria-label="Next test building">›</button>
  <button type="button" class="primary" id="rand">Random test building</button>
  <button type="button" id="avg">Training average</button></div>
  <div class="fields" id="fields"></div>
 </div>
 <div>
  <div class="row" style="margin-bottom:10px"><span class="which" id="which" style="margin-left:0"></span></div>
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
   <span id="legend-actual"><span style="display:inline-block;width:2px;height:12px;background:var(--ink)"></span>Actual</span>
   <span><span class="swatch" style="background:var(--grid)"></span>range in the data (kWh/m²)</span></div>
  <div class="warnbox" id="warn" role="status"></div>
 </div>
</div>
<h3>Where each prediction comes from</h3>
<p class="muted small" style="margin-top:-4px">Each model’s prediction is a plain sum of terms. Model A weights the 8 standardised
features z; Model B weights the {k} principal-component scores s = z V<sub>k</sub>. The bars use one scale in both tables:
right of the hairline raises the predicted heating load, left lowers it.</p>
<div class="ledger">
 <div><div class="ledger-h"><span class="swatch sw-a"></span>Model A<span class="f">ŷ = β₀ + Σ βⱼ zⱼ</span></div><div id="ledger-a"></div></div>
 <div><div class="ledger-h"><span class="swatch sw-b"></span>Model B<span class="f">ŷ = β₀ + Σ βⱼ sⱼ</span></div><div id="ledger-b"></div></div>
</div>
<details class="math" open><summary>The math, step by step</summary><pre id="steps"></pre></details>
</section>

<section id="residuals"><div class="eyebrow">Diagnostics</div><h2>Every test building, and how far off it is</h2>
<p class="lead">Each dot is one of the {len(test)} held-out buildings, placed at its prediction; the stem is its residual,
actual − predicted. Least squares chose β to make the sum of these squared as small as possible on the training
buildings; these are buildings it never saw. Click a dot to load that building into the model above.
With the chart focused, ← and → step through them.</p>
<div class="row seg no-print" id="resid-model" role="group" aria-label="Model shown in the residual plot">
<button type="button" data-m="a" aria-pressed="true"><span class="swatch sw-a"></span>Model A</button>
<button type="button" data-m="b" aria-pressed="false"><span class="swatch sw-b"></span>Model B</button></div>
<div class="plot" id="resid" tabindex="0"></div>
<div class="table-wrap"><table class="num" id="resid-stats" style="width:auto;min-width:min(100%,560px)"></table></div>
</section>

<section id="components"><div class="eyebrow">PCA</div><h2>How many principal components?</h2>
<p class="lead">Model B keeps the first k eigenvectors of the training covariance matrix and drops the rest.
Move k to see how much variance each eigenvector carries, and what keeping more or fewer of them does to the fit
and to the building in the model above.</p>
<div class="krow"><label for="k-range">k</label>
<input type="range" id="k-range" class="no-print" min="1" max="{len(pca["ratio"])}" step="1" value="{k}">
<output id="k-out" for="k-range" aria-live="polite"></output></div>
<div class="plot" id="scree"></div>
<div class="legend"><span><span class="swatch sw-b"></span>kept (first k)</span><span><span class="swatch sw-n"></span>dropped</span>
<span><span style="display:inline-block;width:14px;height:0;border-top:1.5px solid var(--ink2)"></span>cumulative share of variance</span></div>
<div class="table-wrap" style="margin-top:14px"><table class="num ktab"><thead><tr><th>k</th><th>Cumulative variance</th>
<th>Train RMSE</th><th>Test RMSE</th><th>β of PC<sub>k</sub></th><th>This building ŷ</th><th class="txt">Note</th></tr></thead>
<tbody id="k-rows"></tbody></table></div>
<p class="muted small">{pca_note}</p>
</section>

<section id="results"><div class="eyebrow">Summary</div><h2>Results on the held-out test set</h2>
<div class="table-wrap"><table class="results"><thead><tr><th>Model</th><th>RMSE (kWh/m²)</th><th>R²</th><th>MAE (kWh/m²)</th></tr></thead>
<tbody>{res_html}</tbody></table></div>
<p class="muted" style="font-size:14px">Lower RMSE and MAE are better; R² = 1 is a perfect fit. The parts below show each step’s code with its saved output.</p>
</section>

{"".join(sections)}
{gallery_html}
</main>
<footer><div class="wrap">
Data: Tsanas, A. &amp; Xifara, A. (2012). Energy Efficiency [Dataset]. UCI Machine Learning Repository, CC BY 4.0.
Page generated by <code>build_site.py</code> from the executed notebooks. To save it as a PDF, use your browser’s Print → Save as PDF.
</div></footer>
<script>
const MODEL = {json.dumps(model)};
const TESTROWS = {json.dumps(test)};
const FIELDS = {json.dumps(FIELDS)};
const PCA = {json.dumps(pca)};
const DARK_CHARTS = {json.dumps(sorted(p.name for p in DARK_DIR.glob("*.png")))};
{JS}
</script>
</body></html>
"""
    OUT_FILE.write_text(page, encoding="utf-8")
    (BASE / ".nojekyll").write_text("")                # serve files as-is on GitHub Pages
    print(f"Wrote {OUT_FILE.name} ({OUT_FILE.stat().st_size / 1024:.0f} KB) with {len(sections)} parts, "
          f"{len(test)} test buildings and {len(gallery)} extra charts.")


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

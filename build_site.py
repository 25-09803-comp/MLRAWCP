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
    return model, test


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
nav.top{position:sticky;top:0;z-index:5;background:var(--nav);backdrop-filter:blur(6px);border-bottom:1px solid var(--grid)}
nav.top .wrap{display:flex;gap:4px;align-items:center;overflow-x:auto;height:52px;white-space:nowrap}
nav.top a{color:var(--ink2);font-size:14px;padding:6px 10px;border-radius:6px}
nav.top a:hover{background:var(--panel);color:var(--ink);text-decoration:none}
nav.top a.on{color:var(--ink);background:var(--tint)}
nav.top .brand{font-weight:650;color:var(--ink);margin-right:8px}
section{padding:48px 0 8px}
h2{font-size:28px;line-height:1.2;margin:2px 0 14px;font-weight:650}
h3{font-size:18px;margin:28px 0 10px;font-weight:600}
.eyebrow{font-size:13px;font-weight:600;color:var(--blue);letter-spacing:.06em;text-transform:uppercase}
.lead{font-size:17px;color:var(--ink2);margin:0 0 18px}
.task{border-left:3px solid var(--blue);background:var(--panel);padding:10px 16px;border-radius:0 8px 8px 0;margin:0 0 18px}
.task p,.note p{margin:6px 0}
.note{margin:22px 0 10px}
.cell{margin:18px 0 26px}
.label{font-size:12px;font-weight:600;letter-spacing:.07em;text-transform:uppercase;color:var(--label-code);margin:0 0 6px}
.label.out{color:var(--label-out);margin-top:12px}
pre{margin:0;overflow-x:auto;font:13.5px/1.55 ui-monospace,"Cascadia Mono",Consolas,"SF Mono",Menlo,monospace}
pre.code{background:var(--panel);border:1px solid var(--grid);border-radius:10px;padding:14px 16px}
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
.swatch{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:8px;vertical-align:0}
.sw-a{background:var(--blue)}.sw-b{background:var(--orange)}.sw-n{background:var(--neutral)}.sw-r{background:var(--aqua)}
.muted{color:var(--ink2)}
/* app */
.app{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:28px;margin-top:8px}
.panel{border:1px solid var(--grid);border-radius:14px;padding:20px}
.fields{display:grid;grid-template-columns:1fr 1fr;gap:12px 16px}
.field label{display:block;font-size:13.5px;font-weight:600;margin-bottom:4px}
.field .hint{font-weight:400;color:var(--ink2)}
.field input{width:100%;font:inherit;font-size:15px;padding:7px 10px;border:1px solid var(--axis);border-radius:8px;background:var(--surface);color:var(--ink);font-variant-numeric:tabular-nums}
.field input:focus{outline:2px solid var(--blue);outline-offset:-1px;border-color:transparent}
.field input.warn{border-color:var(--warn-line);background:var(--warn-bg)}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:0 0 16px}
button{font:inherit;font-size:14px;padding:7px 12px;border-radius:8px;border:1px solid var(--axis);background:var(--surface);color:var(--ink);cursor:pointer}
button:hover{background:var(--panel)}button.primary{background:var(--btn);border-color:var(--btn);color:#fff}
button.primary:hover{background:var(--btn-hover);border-color:var(--btn-hover)}
.which{font-size:13.5px;color:var(--ink2);margin-left:auto}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.card{border:1px solid var(--grid);border-radius:12px;padding:14px 16px}
.card .name{font-size:13.5px;color:var(--ink2);display:flex;align-items:center}
.card .val{font-size:34px;font-weight:650;line-height:1.15;margin:6px 0 2px;font-variant-numeric:tabular-nums}
.card .val small{font-size:15px;font-weight:500;color:var(--ink2);margin-left:4px}
.card .err{font-size:13.5px;color:var(--ink2)}
.actual{margin:12px 0 0;font-size:15px}
.strip{margin:18px 0 4px}
.warnbox{margin-top:12px;font-size:14px;background:var(--warn-bg);border:1px solid var(--warn-line);border-radius:10px;padding:8px 12px;display:none}
.math{margin-top:16px}
.math summary{cursor:pointer;font-weight:600}
.math{margin-top:22px}.math pre{background:var(--panel);border:1px solid var(--grid);border-radius:10px;padding:14px 16px;margin-top:10px;font-size:13px;white-space:pre-wrap}
.legend{display:flex;gap:16px;font-size:13px;color:var(--ink2);flex-wrap:wrap}
.legend span{display:inline-flex;align-items:center;gap:6px}
/* gallery */
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin:0 0 16px}
.tabs button[aria-selected=true]{background:var(--tint);border-color:var(--tint-line)}
.theme-btn{margin-left:auto;display:inline-flex;align-items:center;gap:6px;padding:6px 10px;font-size:13.5px;color:var(--ink2);flex:none}
.theme-btn svg{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round}
.s-axis{stroke:var(--axis)}.s-tick{fill:var(--ink2)}.s-range{fill:var(--grid)}.s-ring{stroke:var(--surface)}
.s-a{fill:var(--blue)}.s-b{fill:var(--orange)}.s-actual{stroke:var(--ink)}
footer{border-top:1px solid var(--grid);margin-top:56px;padding:26px 0 48px;color:var(--ink2);font-size:14px}
@media (max-width:820px){.app{grid-template-columns:1fr}.fields{grid-template-columns:1fr}.cards{grid-template-columns:1fr 1fr}}
@media print{:root,:root[data-theme]{LIGHT_VARS}
 nav.top,#app,.tabs,details.code-fold summary{display:none!important}
 details.code-fold>pre{display:block}section{padding-top:18px;break-inside:auto}.cell{break-inside:avoid}
 body{font-size:12px}pre{font-size:10.5px;white-space:pre-wrap}header.hero{padding-top:0}}
"""

JS = r"""
const M = MODEL, TEST = TESTROWS, F = FIELDS;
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

function update() {
  const x = inputs.map((el, i) => el.value === "" ? M.mu[i] : parseFloat(el.value));
  if (x.some(v => !isFinite(v))) return;
  const xc = x.map((v, i) => v - M.mu[i]);
  const z = xc.map((v, i) => v / M.sigma[i]);
  const yA = M.beta_full[0] + z.reduce((s, v, i) => s + v * M.beta_full[i + 1], 0);
  const zk = Array.from({length: k}, (_, j) => z.reduce((s, v, i) => s + v * M.V_k[i][j], 0));
  const yB = M.beta_pca[0] + zk.reduce((s, v, j) => s + v * M.beta_pca[j + 1], 0);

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
}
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


def build():
    model, test = app_data()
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
<a href="#app">Try the model</a><a href="#results">Results</a>{"".join(nav)}{'<a href="#charts">Charts</a>' if gallery else ''}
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
<details class="math" open><summary>The math, step by step</summary><pre id="steps"></pre></details>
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

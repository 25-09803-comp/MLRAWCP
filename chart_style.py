"""Shared chart style for the Part A-H notebooks and Linear Regression Model.py.

Every figure gets the same look: white surface, hairline grid, thin marks, and one fixed
colour per model (Model A = blue, Model B = orange) so a reader learns it once.

Set EE_CHART_THEME=dark before importing to get the dark theme (used for the web page's dark mode).

Colours were checked with a colour-vision-deficiency validator, not by eye:
  * categorical  BLUE / ORANGE / AQUA  pass every pair check (deutan/protan/tritan and normal vision)
  * sequential   one blue hue, light -> dark (lightest step still visible on white)
  * diverging    blue <-> red with a neutral gray midpoint; both arms matched in lightness
"""
import os
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch, Rectangle

# ---- theme ----------------------------------------------------------------------------------
# Light by default. EE_CHART_THEME=dark gives the dark versions used by the web page's dark mode
# (build_site.py --dark-charts). Dark is its own set of steps checked against the dark surface,
# not an inverted light theme.
THEME = os.environ.get("EE_CHART_THEME", "light").strip().lower()
DARK = THEME == "dark"

# ---- colour tokens -------------------------------------------------------------------------
if not DARK:
    SURFACE = "#ffffff"
    INK = "#191919"          # titles and values
    INK_2 = "#666666"        # axis labels, ticks, legends, subtitles
    GRID = "#e7e7e7"         # hairline gridlines
    AXIS = "#c2c2c2"         # baseline / zero lines
    NEUTRAL = "#c4c4c4"      # "not the story": mean baseline, discarded components
    BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
    SEQ = ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]          # light -> dark = low -> high
    DIV = ["#1757ac", "#6aabf1", "#efefef", "#ea8780", "#9d2b2c"]
else:
    SURFACE = "#191919"
    INK = "#efefef"
    INK_2 = "#9c9c9c"
    GRID = "#303030"
    AXIS = "#474747"
    NEUTRAL = "#5a5a5a"
    BLUE, ORANGE, AQUA = "#338ced", "#e76624", "#00a888"
    SEQ = ["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7"]          # dark -> light = low -> high
    DIV = ["#84b9f3", "#2370cd", "#383838", "#c23d3e", "#f19595"]          # poles brightest on dark

MODEL_A, MODEL_B, RIDGE, BASELINE = BLUE, ORANGE, AQUA, NEUTRAL
TEXT_ON_DARK, TEXT_ON_LIGHT = "#ffffff", "#191919"   # labels inside filled cells, either theme
SEQ_HIGH = "lighter" if DARK else "darker"           # how high values look on CMAP_SEQ, for captions

CMAP_SEQ = LinearSegmentedColormap.from_list("seq_blue", SEQ)
CMAP_DIV = LinearSegmentedColormap.from_list("div_blue_red", DIV)

FONT = ["Segoe UI", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]


def use_style():
    """Apply the shared rcParams. Call once, after importing matplotlib."""
    import logging
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # quiet on machines without Segoe UI
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT, "font.size": 10,
        "text.color": INK, "axes.unicode_minus": True,
        "figure.facecolor": SURFACE, "figure.dpi": 110,
        "savefig.facecolor": SURFACE, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.15,
        "axes.facecolor": SURFACE, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.titlecolor": INK, "axes.titlepad": 10,
        "axes.labelsize": 9.5, "axes.labelcolor": INK_2, "axes.labelpad": 6,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6,
        "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": INK_2,
        "legend.handlelength": 1.2, "legend.handleheight": 0.9,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "lines.markersize": 6,
        "scatter.edgecolors": SURFACE,
        "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, AQUA]),
        "image.cmap": "seq_blue",
    })
    for cmap in (CMAP_SEQ, CMAP_DIV):
        try:
            plt.colormaps.register(cmap)
        except ValueError:
            pass                                   # already registered (re-run of a cell)


def title(ax, text, subtitle=None):
    """Left-aligned title, with an optional one-line subtitle in secondary ink underneath."""
    ax.set_title(text, pad=26 if subtitle else 10)
    if subtitle:
        ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 8),
                    textcoords="offset points", ha="left", va="bottom", fontsize=9, color=INK_2)


def suptitle(fig, text, subtitle=None):
    """Figure-level title (+ optional subtitle) for multi-panel figures, left-aligned.

    Reserves a band at the top so the panels are laid out underneath it.
    """
    H = fig.get_figheight()
    band = (0.70 if subtitle else 0.45) / H
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set") and "rect" in engine.get():
        engine.set(rect=(0, 0, 1, 1 - band))
    else:
        fig.subplots_adjust(top=1 - band)
    fig.text(0.006, 1 - 0.08 / H, text, ha="left", va="top", fontsize=13.5,
             fontweight="semibold", color=INK)
    if subtitle:
        fig.text(0.006, 1 - 0.38 / H, subtitle, ha="left", va="top", fontsize=9.5, color=INK_2)


def colorbar(fig, mappable, ax, label, **kw):
    """A quiet colour bar: no outline, label in secondary ink."""
    cb = fig.colorbar(mappable, ax=ax, pad=0.02, aspect=28, **kw)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8.5, labelcolor=INK_2)
    cb.set_label(label, color=INK_2, fontsize=9)
    return cb


def text_on(value_rgb_or_hex):
    """White or near-black text, whichever reads on the given fill."""
    r, g, b = to_rgb(value_rgb_or_hex)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return TEXT_ON_DARK if lum < 0.5 else TEXT_ON_LIGHT


def heatmap_cells(ax, values, cmap, vmin=-1, vmax=1, mask=None):
    """Square cells separated by a 2px surface gap; returns the mappable for a colour bar."""
    import numpy as np
    data = np.ma.masked_array(values, mask=mask) if mask is not None else values
    pm = ax.pcolormesh(data, cmap=cmap, vmin=vmin, vmax=vmax, edgecolors=SURFACE, linewidth=2)
    n_r, n_c = np.shape(values)
    ax.set_xlim(0, n_c); ax.set_ylim(n_r, 0); ax.grid(False)
    ax.set_xticks(np.arange(n_c) + 0.5); ax.set_yticks(np.arange(n_r) + 0.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return pm


def round_bars(ax, bars, radius_pt=3.0, horizontal=False, gap_pt=0.0):
    """Give each bar a rounded data-end and a square base.

    Call AFTER the axis limits are final: the corner radius is set in points, so the data-unit
    radius depends on the axes' size. Works for negative bars (the base stays at zero).
    gap_pt > 0 trims each bar's thickness so touching bars (histograms) keep a surface-coloured gap.
    """
    fig = ax.figure
    fig.canvas.draw()                                   # settle the layout first
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform([(0, 0), (1, 1)])
    ux, uy = abs(x1 - x0) * fig.dpi / 72.0, abs(y1 - y0) * fig.dpi / 72.0   # data units per point
    dx, dy = radius_pt * ux, radius_pt * uy             # radius in x- and y-data units
    for rect in bars:
        x, y, w, h = rect.get_x(), rect.get_y(), rect.get_width(), rect.get_height()
        if w == 0 or h == 0:
            continue
        xl, yl, W, H = min(x, x + w), min(y, y + h), abs(w), abs(h)
        if gap_pt:
            if horizontal:
                g = min(gap_pt * uy, H / 2); yl, H = yl + g / 2, H - g
            else:
                g = min(gap_pt * ux, W / 2); xl, W = xl + g / 2, W - g
        s = min(1.0, (W / 2) / dx, (H / 2) / dy)
        style = dict(facecolor=rect.get_facecolor(), edgecolor="none", linewidth=0,
                     zorder=rect.get_zorder(), clip_on=True)
        ax.add_patch(FancyBboxPatch((xl, yl), W, H, boxstyle=f"round,pad=0,rounding_size={s * dx}",
                                    mutation_aspect=dy / dx, **style))
        if horizontal:                                  # square off the end at the baseline
            base = xl if w > 0 else xl + W - s * dx
            ax.add_patch(Rectangle((base, yl), s * dx, H, **style))
        else:
            base = yl if h > 0 else yl + H - s * dy
            ax.add_patch(Rectangle((xl, base), W, s * dy, **style))
        rect.set_visible(False)


def dots(ax, x, y, color, size=30, **kw):
    """Scatter dots with a thin surface-coloured ring so overlapping points stay readable."""
    kw.setdefault("alpha", 0.9)
    kw.setdefault("zorder", 3)
    return ax.scatter(x, y, s=size, color=color, edgecolor=SURFACE, linewidth=0.8, **kw)

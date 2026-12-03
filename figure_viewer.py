"""All charts in ONE window: a list of charts on the left, the selected chart on the right.

    python figure_viewer.py        # browse every chart in figures/ (notebooks + script)

"Linear Regression Model.py" calls show_figures() at the end, so its charts open here too
instead of in six separate windows.

Controls: click a name, or use the arrow keys / Page Up / Page Down to move between charts.
Double-click a chart (or its name) to open the full-size PNG. Each chart is scaled to fit the window
(sharply, from the 200-dpi PNG in figures/) and keeps its own proportions.
"""
import os
import sys
import subprocess
from pathlib import Path

try:
    from chart_style import SURFACE, INK, INK_2, GRID
except ImportError:                                   # viewer copied somewhere on its own
    SURFACE, INK, INK_2, GRID = "#ffffff", "#191919", "#666666", "#e7e7e7"

SIDEBAR = "#f6f6f6"
SELECTED = "#e3eefb"                                  # light tint of the Model A blue

# Display names, in the order the charts are made (notebooks first, then the script).
LABELS = {
    "A_target_histogram": "Heating-load distribution",
    "F_scree_cumulative": "Scree & cumulative variance",
    "F_PC1_loadings": "PC1 loadings",
    "G_PC1_PC2_scatter": "PC1–PC2 scatter",
    "H_pred_vs_actual": "Predicted vs actual",
    "H_residuals": "Residuals",
    "H_cv_rmse_vs_k": "CV error vs k",
    "fig_correlation_matrix": "Correlation matrix",
    "fig_scree_cumvar_loadings": "Scree, variance & loadings",
    "fig_pc1_pc2_scatter": "PC1–PC2 scatter",
    "fig_pred_vs_actual": "Predicted vs actual",
    "fig_residuals": "Residuals",
    "fig_model_comparison": "Model comparison",
}
_ORDER = list(LABELS)


def _label(stem):
    if stem in LABELS:
        return LABELS[stem]
    text = stem[4:] if stem.startswith("fig_") else stem
    text = text[2:] if len(text) > 2 and text[1] == "_" else text
    return text.replace("_", " ").strip().capitalize()


def _group(stem):
    if stem.startswith("fig_"):
        return "Linear Regression Model.py"
    if len(stem) > 2 and stem[1] == "_" and stem[0].isalpha():
        return f"Part {stem[0].upper()} notebook"
    return "Other"


def sort_charts(paths):
    """Known charts in the order they are made; anything else after, alphabetically."""
    return sorted(paths, key=lambda p: (_ORDER.index(p.stem) if p.stem in _ORDER else len(_ORDER), p.stem))


def _make_dpi_aware():
    """Sharp text on Windows screens set to 125 % / 150 % (otherwise Windows blurs the window)."""
    if sys.platform != "win32":
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _open_path(path):
    if hasattr(os, "startfile"):
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


class FigureViewer:
    def __init__(self, paths, title="Charts"):
        import tkinter as tk
        from tkinter import ttk, font as tkfont
        from PIL import Image, ImageTk
        self._Image, self._ImageTk = Image, ImageTk
        self._lanczos = getattr(Image, "Resampling", Image).LANCZOS

        self.paths = [Path(p) for p in paths if Path(p).exists()]
        if not self.paths:
            raise FileNotFoundError("no chart files to show")
        self._images, self._photo, self._key, self._pending, self.cur = {}, None, None, None, 0

        _make_dpi_aware()
        root = self.root = tk.Tk()
        root.title(title)
        root.configure(bg=SURFACE)
        ui = max(1.0, float(root.tk.call("tk", "scaling")) / (96 / 72))   # 1.0 at 100 % screen scaling
        self._pad = int(18 * ui)

        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = int(sw * 0.86), int(sh * 0.82)
        root.geometry(f"{w}x{h}+{(sw - w) // 2}+{max(0, (sh - h) // 3)}")
        root.minsize(int(760 * ui), int(460 * ui))
        if sys.platform == "win32":
            root.state("zoomed")                      # start maximised: the 3-panel charts need the width

        base = tkfont.nametofont("TkDefaultFont")
        size = base.actual("size")
        f_item = base.copy()
        f_item.configure(size=size + 1)
        f_group = base.copy()
        f_group.configure(size=size, weight="bold")
        f_small = base.copy()
        f_small.configure(size=size)

        style = ttk.Style(root)
        style.configure("Charts.Treeview", background=SIDEBAR, fieldbackground=SIDEBAR, foreground=INK,
                        borderwidth=0, relief="flat", font=f_item,
                        rowheight=f_item.metrics("linespace") + int(12 * ui))
        style.map("Charts.Treeview", background=[("selected", SELECTED)], foreground=[("selected", INK)])
        style.layout("Charts.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])   # no border

        # ---- left: chart list ------------------------------------------------------------
        side = tk.Frame(root, bg=SIDEBAR, width=int(250 * ui))
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        tk.Label(side, text="Charts", bg=SIDEBAR, fg=INK, font=f_group, anchor="w",
                 padx=self._pad, pady=int(12 * ui)).pack(fill="x")
        tree = self.tree = ttk.Treeview(side, style="Charts.Treeview", show="tree", selectmode="browse")
        tree.pack(fill="both", expand=True, padx=(int(6 * ui), 0))
        tree.tag_configure("group", foreground=INK_2, font=f_group)
        tk.Frame(root, bg=GRID, width=1).pack(side="left", fill="y")

        groups = {}
        for p in self.paths:
            groups.setdefault(_group(p.stem), []).append(p)
        self.items, self._first_child = [], {}
        for g, members in groups.items():
            parent = ""
            if len(groups) > 1:                       # only show group headings when there is more than one
                parent = tree.insert("", "end", text=g, open=True, tags=("group",))
            for p in members:
                iid = tree.insert(parent, "end", text=_label(p.stem))
                self._first_child.setdefault(parent, iid)
                self.items.append((iid, p))
        self._index = {iid: i for i, (iid, _) in enumerate(self.items)}

        # ---- right: chart + footer -------------------------------------------------------
        main = tk.Frame(root, bg=SURFACE)
        main.pack(side="left", fill="both", expand=True)
        foot = tk.Frame(main, bg=SURFACE)
        foot.pack(side="bottom", fill="x", padx=self._pad, pady=(0, int(10 * ui)))
        self.status = tk.Label(foot, bg=SURFACE, fg=INK_2, font=f_small, anchor="w")
        self.status.pack(side="left")
        ttk.Button(foot, text="Open figures folder",
                   command=lambda: _open_path(self.paths[0].parent)).pack(side="right")
        tk.Label(foot, text="← → to switch  ·  double-click a chart for full size",
                 bg=SURFACE, fg=INK_2, font=f_small).pack(side="right", padx=self._pad)
        self.canvas = tk.Canvas(main, bg=SURFACE, highlightthickness=0, borderwidth=0)
        self.canvas.pack(fill="both", expand=True)

        # ---- events ----------------------------------------------------------------------
        tree.bind("<<TreeviewSelect>>", self._on_select)
        tree.bind("<Double-1>", lambda e: _open_path(self._path_of(tree.identify_row(e.y))))
        for key, step in (("<Up>", -1), ("<Left>", -1), ("<Prior>", -1),
                          ("<Down>", 1), ("<Right>", 1), ("<Next>", 1)):
            handler = (lambda s: lambda e: self.go(s))(step)
            tree.bind(key, handler)                    # the list's own bindings would fold groups
            root.bind(key, handler)
        tree.bind("<Home>", lambda e: self.select(0))
        tree.bind("<End>", lambda e: self.select(len(self.items) - 1))
        self.canvas.bind("<Double-1>", lambda e: _open_path(self.items[self.cur][1]))
        self.canvas.bind("<Configure>", lambda e: self._schedule())

        self.select(0)
        tree.focus_set()

    # ---- navigation ------------------------------------------------------------------------
    def _path_of(self, iid):
        """The chart under a list row (a group heading gives the folder)."""
        return self.items[self._index[iid]][1] if iid in self._index else self.paths[0].parent

    def select(self, i):
        iid = self.items[i][0]
        self.tree.selection_set(iid)
        self.tree.focus(iid)
        self.tree.see(iid)

    def go(self, step):
        self.select(min(max(self.cur + step, 0), len(self.items) - 1))
        return "break"

    def _on_select(self, _event=None):
        sel = self.tree.selection()
        if not sel:
            return
        if sel[0] not in self._index:                 # a group heading: jump to its first chart
            self.tree.selection_set(self._first_child.get(sel[0], self.items[0][0]))
            return
        self.cur = self._index[sel[0]]
        path = self.items[self.cur][1]
        self.status.configure(text=f"{self.cur + 1} of {len(self.items)}   ·   {path.name}")
        self._schedule(0)

    # ---- drawing ---------------------------------------------------------------------------
    def _schedule(self, delay=60):
        if self._pending is not None:
            self.root.after_cancel(self._pending)
        self._pending = self.root.after(delay, self._render)   # wait until resizing pauses

    def _image(self, i):
        if i not in self._images:
            with self._Image.open(self.items[i][1]) as im:
                self._images[i] = im.convert("RGB")
        return self._images[i]

    def _render(self):
        self._pending = None
        W, H = self.canvas.winfo_width(), self.canvas.winfo_height()
        if W < 20 or H < 20:
            return
        im = self._image(self.cur)
        s = min((W - 2 * self._pad) / im.width, (H - 2 * self._pad) / im.height, 1.0)   # fit, never enlarge
        size = (max(1, round(im.width * s)), max(1, round(im.height * s)))
        if self._key != (self.cur, size):
            self._photo = self._ImageTk.PhotoImage(im.resize(size, self._lanczos), master=self.root)
            self._key = (self.cur, size)
        self.canvas.delete("all")
        self.canvas.create_image(W // 2, H // 2, image=self._photo, anchor="center")

    def run(self):
        self.root.lift()
        self.root.mainloop()


def show_figures(paths, title="Charts"):
    """Open one window listing the given chart PNGs. Blocks until the window is closed."""
    try:
        FigureViewer(sort_charts(Path(p) for p in paths), title).run()
    except Exception as exc:                          # no screen, no Tk, or no Pillow: the PNGs are still saved
        print(f"(Could not open the chart window: {exc}. The charts are saved in figures/.)")


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "figures"
    charts = sort_charts(folder.glob("*.png"))
    if not charts:
        sys.exit("No charts in figures/ yet. Run the notebooks or \"Linear Regression Model.py\" first.")
    show_figures(charts, title="Heating-load project — all charts")

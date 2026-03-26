"""gui.py — tkinter application for stock trend analysis.

Layout
------
  ┌──────────────────────────────────────────────────────┐
  │ Menu bar: File  View  Help                           │
  ├──────────┬───────────────────────────────────────────┤
  │ Controls │  Notebook: Price Chart | Residuals        │
  │  panel   │                                           │
  │  (left)  │                                           │
  └──────────┴───────────────────────────────────────────┘
  │ Status bar                                           │
  └──────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from .data_io import load_file, get_supported_extensions
from .filters import FILTERS
from .analysis import fit_exponential, compute_residuals, summary_stats


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
RAW_COLOR    = "#4a90d9"
FILTER_COLOR = "#e07b39"
TREND_COLOR  = "#2ecc71"
RESID_COLOR  = "#9b59b6"
BG           = "#1e1e2e"
PANEL_BG     = "#2a2a3e"
FG           = "#cdd6f4"
ACCENT       = "#89b4fa"


class App(tk.Tk):
    """Main application window."""

    # ------------------------------------------------------------------
    def __init__(self):
        super().__init__()
        self.title("Stock Trend Analyzer")
        self.geometry("1280x780")
        self.minsize(900, 600)
        self.configure(bg=BG)

        # ---- State ----
        self._df: pd.DataFrame | None = None          # loaded data
        self._filtered: np.ndarray | None = None      # filter output
        self._fit = None                              # ExpFitResult
        self._current_file: Path | None = None

        # ---- Build UI ----
        self._build_menu()
        self._build_main_frame()
        self._build_status_bar()

        self._set_status("Ready — load a file to begin.")

    # ==================================================================
    # Menu
    # ==================================================================

    def _build_menu(self):
        menubar = tk.Menu(self, bg=PANEL_BG, fg=FG, activebackground=ACCENT,
                          activeforeground=BG, relief="flat", bd=0)
        self.config(menu=menubar)

        # File menu
        file_menu = tk.Menu(menubar, tearoff=False, bg=PANEL_BG, fg=FG,
                            activebackground=ACCENT, activeforeground=BG)
        file_menu.add_command(label="Open…",        accelerator="Ctrl+O",
                              command=self._open_file)
        file_menu.add_command(label="Save Chart…",  accelerator="Ctrl+S",
                              command=self._save_chart)
        file_menu.add_separator()
        file_menu.add_command(label="Exit",          command=self.quit)
        menubar.add_cascade(label="File", menu=file_menu)

        # View menu
        view_menu = tk.Menu(menubar, tearoff=False, bg=PANEL_BG, fg=FG,
                            activebackground=ACCENT, activeforeground=BG)
        self._dark_var = tk.BooleanVar(value=True)
        view_menu.add_checkbutton(label="Dark theme", variable=self._dark_var,
                                  command=self._apply_theme)
        menubar.add_cascade(label="View", menu=view_menu)

        # Help menu
        help_menu = tk.Menu(menubar, tearoff=False, bg=PANEL_BG, fg=FG,
                            activebackground=ACCENT, activeforeground=BG)
        help_menu.add_command(label="About…", command=self._show_about)
        menubar.add_cascade(label="Help", menu=help_menu)

        # Keyboard shortcuts
        self.bind_all("<Control-o>", lambda _e: self._open_file())
        self.bind_all("<Control-s>", lambda _e: self._save_chart())

    # ==================================================================
    # Main frame
    # ==================================================================

    def _build_main_frame(self):
        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # ---- Left controls panel ----
        ctrl_frame = tk.Frame(paned, bg=PANEL_BG, width=260)
        ctrl_frame.pack_propagate(False)
        paned.add(ctrl_frame, weight=0)
        self._build_controls(ctrl_frame)

        # ---- Right chart notebook ----
        right = tk.Frame(paned, bg=BG)
        paned.add(right, weight=1)
        self._build_charts(right)

    # ==================================================================
    # Controls panel
    # ==================================================================

    def _build_controls(self, parent: tk.Frame):
        style = {"bg": PANEL_BG, "fg": FG, "font": ("Segoe UI", 9)}
        label_style = {**style, "anchor": "w"}
        entry_style = {"bg": "#313244", "fg": FG, "insertbackground": FG,
                       "relief": "flat", "bd": 4}

        def section(text):
            tk.Label(parent, text=f"  {text}", bg=ACCENT, fg=BG,
                     font=("Segoe UI", 9, "bold"), anchor="w",
                     width=30).pack(fill=tk.X, pady=(10, 2))

        # ── File info ──────────────────────────────────────────────
        section("File")
        self._file_label = tk.Label(parent, text="(no file loaded)",
                                    wraplength=230, justify="left",
                                    **label_style)
        self._file_label.pack(fill=tk.X, padx=8, pady=2)
        self._rows_label = tk.Label(parent, text="", **label_style)
        self._rows_label.pack(fill=tk.X, padx=8)

        btn = tk.Button(parent, text="Open File…", command=self._open_file,
                        bg=ACCENT, fg=BG, font=("Segoe UI", 9, "bold"),
                        relief="flat", bd=0, padx=8, pady=4)
        btn.pack(fill=tk.X, padx=8, pady=6)

        # ── Date range ────────────────────────────────────────────
        section("Date Range")
        row = tk.Frame(parent, bg=PANEL_BG)
        row.pack(fill=tk.X, padx=8, pady=2)
        tk.Label(row, text="From:", **label_style, width=6).pack(side=tk.LEFT)
        self._date_from = tk.Entry(row, width=12, **entry_style)
        self._date_from.pack(side=tk.LEFT, padx=2)

        row2 = tk.Frame(parent, bg=PANEL_BG)
        row2.pack(fill=tk.X, padx=8, pady=2)
        tk.Label(row2, text="To:", **label_style, width=6).pack(side=tk.LEFT)
        self._date_to = tk.Entry(row2, width=12, **entry_style)
        self._date_to.pack(side=tk.LEFT, padx=2)

        # ── Filter ────────────────────────────────────────────────
        section("Filter")
        self._filter_var = tk.StringVar(value="Savitzky-Golay")
        filter_names = list(FILTERS.keys())
        cb = ttk.Combobox(parent, textvariable=self._filter_var,
                          values=filter_names, state="readonly",
                          font=("Segoe UI", 9))
        cb.pack(fill=tk.X, padx=8, pady=4)
        self._filter_var.trace_add("write", lambda *_: self._refresh_param_ui())

        # Dynamic parameter frame
        self._param_frame = tk.Frame(parent, bg=PANEL_BG)
        self._param_frame.pack(fill=tk.X, padx=8)
        self._param_widgets: dict[str, tk.Entry] = {}
        self._refresh_param_ui()

        # ── Exponential Trend ─────────────────────────────────────
        section("Exponential Trend")
        self._show_trend_var = tk.BooleanVar(value=True)
        tk.Checkbutton(parent, text="Fit & show exp. trend",
                       variable=self._show_trend_var,
                       bg=PANEL_BG, fg=FG, selectcolor=BG,
                       activebackground=PANEL_BG, activeforeground=FG,
                       font=("Segoe UI", 9)).pack(anchor="w", padx=8, pady=2)

        self._log_scale_var = tk.BooleanVar(value=False)
        tk.Checkbutton(parent, text="Log-scale Y axis",
                       variable=self._log_scale_var,
                       bg=PANEL_BG, fg=FG, selectcolor=BG,
                       activebackground=PANEL_BG, activeforeground=FG,
                       font=("Segoe UI", 9)).pack(anchor="w", padx=8, pady=2)

        # ── Stats readout ─────────────────────────────────────────
        section("Statistics")
        self._stats_text = tk.Text(parent, height=7, width=28,
                                   bg="#313244", fg=FG, font=("Consolas", 8),
                                   relief="flat", bd=4, state="disabled")
        self._stats_text.pack(fill=tk.X, padx=8, pady=4)

        # ── Run button ────────────────────────────────────────────
        tk.Button(parent, text="▶  Apply & Plot",
                  command=self._run_analysis,
                  bg="#a6e3a1", fg="#1e1e2e",
                  font=("Segoe UI", 10, "bold"),
                  relief="flat", bd=0, padx=8, pady=6,
                  ).pack(fill=tk.X, padx=8, pady=(12, 4))

    # ------------------------------------------------------------------
    def _refresh_param_ui(self):
        for w in self._param_frame.winfo_children():
            w.destroy()
        self._param_widgets.clear()

        fname  = self._filter_var.get()
        fentry = FILTERS.get(fname, {})
        params = fentry.get("params", {})

        entry_style = {"bg": "#313244", "fg": FG, "insertbackground": FG,
                       "relief": "flat", "bd": 4}

        for key, meta in params.items():
            row = tk.Frame(self._param_frame, bg=PANEL_BG)
            row.pack(fill=tk.X, pady=1)
            tk.Label(row, text=meta["label"] + ":",
                     bg=PANEL_BG, fg=FG, font=("Segoe UI", 8),
                     width=20, anchor="w").pack(side=tk.LEFT)
            entry = tk.Entry(row, width=8, **entry_style)
            entry.insert(0, str(meta["default"]))
            entry.pack(side=tk.LEFT, padx=2)
            self._param_widgets[key] = entry

    # ==================================================================
    # Chart area
    # ==================================================================

    def _build_charts(self, parent: tk.Frame):
        notebook = ttk.Notebook(parent)
        notebook.pack(fill=tk.BOTH, expand=True)

        # Tab 1 — Price chart
        tab1 = tk.Frame(notebook, bg=BG)
        notebook.add(tab1, text="  Price Chart  ")
        self._fig1 = Figure(figsize=(9, 5), dpi=100, facecolor=BG)
        self._ax1  = self._fig1.add_subplot(111)
        self._canvas1 = FigureCanvasTkAgg(self._fig1, master=tab1)
        self._canvas1.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        tb1 = NavigationToolbar2Tk(self._canvas1, tab1)
        tb1.config(background=PANEL_BG)
        tb1.update()

        # Tab 2 — Residuals
        tab2 = tk.Frame(notebook, bg=BG)
        notebook.add(tab2, text="  Residuals  ")
        self._fig2 = Figure(figsize=(9, 5), dpi=100, facecolor=BG)
        self._ax2  = self._fig2.add_subplot(111)
        self._canvas2 = FigureCanvasTkAgg(self._fig2, master=tab2)
        self._canvas2.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        tb2 = NavigationToolbar2Tk(self._canvas2, tab2)
        tb2.config(background=PANEL_BG)
        tb2.update()

        self._notebook = notebook
        self._price_tab_index = 0
        self._resid_tab_index = 1

        self._init_axes(self._ax1, "Load a file and click ▶ Apply & Plot")
        self._init_axes(self._ax2, "")
        self._canvas1.draw()
        self._canvas2.draw()

    # ==================================================================
    # Status bar
    # ==================================================================

    def _build_status_bar(self):
        frame = tk.Frame(self, bg=PANEL_BG, height=22)
        frame.pack(fill=tk.X, side=tk.BOTTOM)
        self._status_var = tk.StringVar()
        tk.Label(frame, textvariable=self._status_var,
                 bg=PANEL_BG, fg=ACCENT,
                 font=("Segoe UI", 8), anchor="w",
                 padx=8).pack(fill=tk.X)

    def _set_status(self, msg: str):
        self._status_var.set(msg)
        self.update_idletasks()

    # ==================================================================
    # File I/O
    # ==================================================================

    def _open_file(self):
        exts = get_supported_extensions()
        filetypes = [("Price data files", " ".join(exts)),
                     ("All files", "*.*")]
        path = filedialog.askopenfilename(title="Open price data file",
                                          filetypes=filetypes)
        if not path:
            return
        try:
            self._set_status(f"Loading {Path(path).name}…")
            df = load_file(path)
            self._df = df
            self._current_file = Path(path)
            self._file_label.config(text=self._current_file.name)
            n = len(df)
            span = f"{df.index[0].date()} → {df.index[-1].date()}"
            self._rows_label.config(text=f"{n} rows  |  {span}")

            # Pre-fill date range boxes
            self._date_from.delete(0, tk.END)
            self._date_from.insert(0, str(df.index[0].date()))
            self._date_to.delete(0, tk.END)
            self._date_to.insert(0, str(df.index[-1].date()))

            self._set_status(f"Loaded: {self._current_file.name}  ({n} rows)")
        except Exception as exc:
            messagebox.showerror("Load error", str(exc))
            self._set_status("Load failed.")

    def _save_chart(self):
        if self._df is None:
            messagebox.showinfo("Nothing to save", "Load a file first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("PDF", "*.pdf"),
                       ("SVG", "*.svg"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            tab = self._notebook.index(self._notebook.select())
            fig = self._fig1 if tab == self._price_tab_index else self._fig2
            fig.savefig(path, dpi=150, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            self._set_status(f"Chart saved: {Path(path).name}")
        except Exception as exc:
            messagebox.showerror("Save error", str(exc))

    # ==================================================================
    # Analysis
    # ==================================================================

    def _get_date_range(self) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
        def _parse(s: str):
            try:
                return pd.Timestamp(s.strip()) if s.strip() else None
            except Exception:
                return None
        return (
            _parse(self._date_from.get()),
            _parse(self._date_to.get()),
        )

    def _get_filter_params(self) -> dict:
        fname  = self._filter_var.get()
        fentry = FILTERS[fname]
        params = {}
        for key, meta in fentry["params"].items():
            raw = self._param_widgets[key].get()
            try:
                params[key] = meta["type"](raw)
            except ValueError:
                params[key] = meta["default"]
        return params

    def _run_analysis(self):
        if self._df is None:
            messagebox.showinfo("No data", "Load a file first.")
            return

        try:
            self._set_status("Running analysis…")

            # ── Slice by date range ──────────────────────────────
            df = self._df.copy()
            d_from, d_to = self._get_date_range()
            if d_from:
                df = df[df.index >= d_from]
            if d_to:
                df = df[df.index <= d_to]
            if df.empty:
                messagebox.showwarning("Empty range", "No data in selected date range.")
                return

            prices = df["Close"].to_numpy(dtype=float)
            dates  = df.index

            # ── Apply filter ─────────────────────────────────────
            fname  = self._filter_var.get()
            fn     = FILTERS[fname]["fn"]
            params = self._get_filter_params()
            filtered = fn(prices, **params)

            # ── Exponential fit ───────────────────────────────────
            fit = None
            if self._show_trend_var.get():
                fit = fit_exponential(dates, prices)
                self._fit = fit

            # ── Plots ─────────────────────────────────────────────
            self._plot_price(dates, prices, filtered, fit, fname)
            self._plot_residuals(dates, prices, filtered, fit)

            # ── Stats ─────────────────────────────────────────────
            self._update_stats(prices, filtered, fit)

            self._set_status(
                f"Done — {len(prices)} bars  |  filter: {fname}"
                + (f"  |  R²={fit.r_squared:.5f}" if fit else "")
            )

        except Exception as exc:
            messagebox.showerror("Analysis error", str(exc))
            self._set_status("Error during analysis.")
            raise

    # ==================================================================
    # Plotting helpers
    # ==================================================================

    @staticmethod
    def _style_ax(ax, title=""):
        ax.set_facecolor("#181825")
        ax.tick_params(colors=FG, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#45475a")
        ax.xaxis.label.set_color(FG)
        ax.yaxis.label.set_color(FG)
        if title:
            ax.set_title(title, color=FG, fontsize=9, pad=6)

    def _init_axes(self, ax, msg=""):
        ax.clear()
        self._style_ax(ax)
        ax.set_facecolor("#181825")
        if msg:
            ax.text(0.5, 0.5, msg, transform=ax.transAxes,
                    ha="center", va="center", color="#585b70",
                    fontsize=12)

    def _plot_price(self, dates, prices, filtered, fit, fname):
        ax = self._ax1
        ax.clear()
        self._style_ax(ax, "Price  •  Filtered trend  •  Exponential fit")

        ax.plot(dates, prices, color=RAW_COLOR, linewidth=0.8,
                alpha=0.65, label="Raw price")
        ax.plot(dates, filtered, color=FILTER_COLOR, linewidth=1.8,
                label=f"{fname} (filtered)")

        if fit is not None:
            ax.plot(dates, fit.trend, color=TREND_COLOR, linewidth=1.5,
                    linestyle="--", label=f"Exp. trend  (R²={fit.r_squared:.4f})")

        if self._log_scale_var.get():
            ax.set_yscale("log")
        else:
            ax.set_yscale("linear")

        ax.set_ylabel("Price", color=FG)
        ax.legend(fontsize=8, facecolor="#313244", edgecolor="#45475a",
                  labelcolor=FG, loc="upper left")
        ax.grid(alpha=0.15, color="#45475a")
        self._fig1.tight_layout()
        self._canvas1.draw()

    def _plot_residuals(self, dates, prices, filtered, fit):
        ax = self._ax2
        ax.clear()
        self._style_ax(ax, "Residuals  (price − filtered)  %")

        base = fit.trend if fit is not None else filtered
        label = "vs exp. trend" if fit is not None else "vs filter"

        residuals_pct = (prices - base) / np.where(base != 0, base, np.nan) * 100
        colors = np.where(residuals_pct >= 0, "#a6e3a1", "#f38ba8")

        ax.bar(dates, residuals_pct, color=colors, width=1.5, alpha=0.7,
               label=f"Residual % {label}")
        ax.axhline(0, color="#45475a", linewidth=0.8)

        std = float(np.nanstd(residuals_pct))
        ax.axhline(+2 * std, color="#fab387", linewidth=0.8, linestyle=":",
                   label=f"+2σ = {+2*std:.1f}%")
        ax.axhline(-2 * std, color="#fab387", linewidth=0.8, linestyle=":",
                   label=f"−2σ = {-2*std:.1f}%")

        ax.set_ylabel("Residual %", color=FG)
        ax.legend(fontsize=8, facecolor="#313244", edgecolor="#45475a",
                  labelcolor=FG)
        ax.grid(alpha=0.15, color="#45475a")
        self._fig2.tight_layout()
        self._canvas2.draw()

    def _update_stats(self, prices, filtered, fit):
        lines = []
        if fit:
            lines += [
                f"Exp fit  a={fit.a:.3f}",
                f"         b={fit.b:.6f}/d",
                f"Ann. growth : {fit.annual_growth:+.2%}",
                f"Doubling    : {fit.doubling_days:.0f} d" if fit.doubling_days else "Doubling: N/A",
                f"R²          : {fit.r_squared:.6f}",
            ]
        stats = summary_stats(prices, filtered)
        lines += [
            f"Price min   : {stats['price_min']:.2f}",
            f"Price max   : {stats['price_max']:.2f}",
            f"Resid mean  : {stats['residual_mean_pct']:+.2f}%",
            f"Resid std   : {stats['residual_std_pct']:.2f}%",
        ]
        self._stats_text.config(state="normal")
        self._stats_text.delete("1.0", tk.END)
        self._stats_text.insert(tk.END, "\n".join(lines))
        self._stats_text.config(state="disabled")

    # ==================================================================
    # Misc
    # ==================================================================

    def _apply_theme(self):
        # Placeholder — full theme switching can be added later
        pass

    def _show_about(self):
        messagebox.showinfo(
            "About",
            "Stock Trend Analyzer\n\n"
            "Noise-elimination filters + exponential trend fitting\n"
            "for long-term price series (VOO/SP500 etc.)\n\n"
            "Filters: SMA · EMA · Savitzky-Golay · Butterworth · LOWESS",
        )

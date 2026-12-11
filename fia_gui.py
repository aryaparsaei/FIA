"""
fia_gui.py
Simple desktop GUI for the Transferable, Uncertainty-Aware HVAC Fault Impact
Analysis (FIA) surrogate framework.

Loads the trained XGBoost point predictors and Error-Dispersion Adaptive ICP
models from `output_surrogates/` and enforces the training-regime
constraints:
  - Maximum 2 concurrent active faults (System + Zone combined)
  - Category-safe exclusivity within each of the 6 central AHU categories
  - At most 1 fault per representative zone (CORE, SOUTH, NORTH, EAST)
  - Bounded continuous severity sliders matching the training ranges

Run:
    python fia_gui.py
"""

import json
import os
import time
import tkinter as tk
from tkinter import ttk, messagebox

import joblib
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT_DIR, "output_surrogates")

TARGET_SPECS = [
    ("pct_delta_cooling", "Cooling Energy", "#c53030"),
    ("pct_delta_heating", "Heating Energy", "#dd6b20"),
    ("pct_delta_fan", "Fan Electricity", "#2b6cb0"),
    ("pct_delta_unmet_hours", "Occupied Unmet Hours", "#805ad5"),
]

CITY_PRESETS = {
    "Ottawa, ON (HDD18=4664, CDD10=1119)": (4664.37, 1119.29),
    "Toronto, ON (HDD18=3900, CDD10=1247)": (3900.00, 1247.00),
    "Calgary, AB (HDD18=5026, CDD10=666)": (5026.00, 666.00),
    "Vancouver, BC (HDD18=3020, CDD10=845)": (3020.00, 845.00),
    "Custom (Enter HDD18 / CDD10)": None,
}

ASPECT_PRESETS = {
    "0.67 (12m W-E x 18m N-S)": 0.6667,
    "0.76 (13m W-E x 17m N-S)": 0.7647,
    "0.87 (14m W-E x 16m N-S)": 0.8750,
    "1.00 (15m W-E x 15m N-S)": 1.0000,
    "1.14 (16m W-E x 14m N-S)": 1.1429,
    "1.31 (17m W-E x 13m N-S)": 1.3077,
    "1.50 (18m W-E x 12m N-S)": 1.5000,
}

VINTAGE_PRESETS = {
    "Tier 1: Legacy (Pre-1990)": 1.0,
    "Tier 2: Standard Code (1990-2015)": 2.0,
    "Tier 3: High Performance (Post-2015)": 3.0,
}

# (key, label, category, is_continuous, min_sev, max_sev, default_sev, unit_formatter)
SYSTEM_FAULT_SPECS = [
    ("leaky_damper", "Leaky OA Damper", "Mixing Box", True, 0.10, 0.95, 0.30,
     lambda s: f"{s*100:.0f}% min OA"),
    ("stuck_damper", "Stuck OA Damper", "Mixing Box", True, 0.10, 0.95, 0.50,
     lambda s: f"{s*100:.0f}% fixed OA"),
    ("clg_valve_stuck_open", "Cooling Valve Stuck Open", "Cooling Coil", False, 1.0, 1.0, 1.0,
     lambda s: "100% open"),
    ("clg_valve_stuck_closed", "Cooling Valve Stuck Closed", "Cooling Coil", False, 1.0, 1.0, 1.0,
     lambda s: "0% (disabled)"),
    ("htg_valve_stuck_open", "Heating Valve Stuck Open", "Heating Coil", False, 1.0, 1.0, 1.0,
     lambda s: "100% open"),
    ("htg_valve_stuck_closed", "Heating Valve Stuck Closed", "Heating Coil", False, 1.0, 1.0, 1.0,
     lambda s: "0% (disabled)"),
    ("no_eco_clg", "Economizer Lockout (No Free Clg)", "State of Operation", False, 1.0, 1.0, 1.0,
     lambda s: "Disabled"),
    ("high_htg_limit_tmp", "High Heating Lockout OAT Limit", "State of Operation", True, 0.10, 0.95, 0.50,
     lambda s: f"{-25.0 + s * 30.0:+.1f} °C"),
    ("manual_sat_reset", "Manual / Inverted SAT Reset", "SAT Reset", False, 1.0, 1.0, 1.0,
     lambda s: "Seasonal fixed"),
    ("fixed_sat", "Fixed SAT (No Reset)", "SAT Reset", True, 0.10, 0.95, 0.50,
     lambda s: f"{18.0 - s * 6.0:.1f} °C"),
    ("always_on", "AHU Fan Always ON (24/7)", "Operating Mode", False, 1.0, 1.0, 1.0,
     lambda s: "24/7 ON"),
    ("no_setup", "Unoccupied Setup Disabled", "Operating Mode", False, 1.0, 1.0, 1.0,
     lambda s: "Disabled"),
    ("unocc_clg_sp_too_low", "Unoccupied CSP Too Low", "Operating Mode", True, 0.10, 0.95, 0.50,
     lambda s: f"{27.0 - s * 5.0:.1f} °C"),
    ("unocc_clg_sp_too_high", "Unoccupied CSP Too High", "Operating Mode", True, 0.10, 0.95, 0.50,
     lambda s: f"{27.0 + s * 5.0:.1f} °C"),
]

ZONE_FAULT_TYPES = {
    "stuck_vav_damper": ("Zone VAV Damper Stuck", True, 0.10, 0.95, 0.50,
                         lambda s: f"{s*100:.0f}% fixed flow"),
    "leaky_vav_damper": ("Zone VAV Damper Leaky", True, 0.10, 0.60, 0.35,
                         lambda s: f"{s*100:.0f}% min flow"),
    "stuck_closed_radiant": ("Zone Radiant Valve Stuck Closed", False, 1.0, 1.0, 1.0,
                             lambda s: "0% (disabled)"),
    "stuck_open_radiant": ("Zone Radiant Valve Stuck Open", True, 0.20, 1.00, 0.60,
                           lambda s: f"{s*100:.0f}% capacity"),
}

ZONE_ORIENTATIONS = ["CORE", "SOUTH", "NORTH", "EAST"]
TRAINED_ZONE_PAIRS = {("CORE", "SOUTH"), ("SOUTH", "CORE"),
                      ("SOUTH", "NORTH"), ("NORTH", "SOUTH"),
                      ("SOUTH", "EAST"), ("EAST", "SOUTH")}


class SurrogateEngine:
    """Loads XGBoost point + dispersion models and computes 90% Adaptive ICP bounds."""

    def __init__(self, model_dir: str = MODEL_DIR):
        self.models = {}
        self.feature_names = None
        for target_key, _, _ in TARGET_SPECS:
            meta_path = os.path.join(model_dir, f"conformal_metadata_{target_key}.json")
            base_path = os.path.join(model_dir, f"base_model_{target_key}.joblib")
            disp_path = os.path.join(model_dir, f"dispersion_model_{target_key}.joblib")
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if self.feature_names is None:
                self.feature_names = meta["feature_names"]
            self.models[target_key] = {
                "base": joblib.load(base_path),
                "disp": joblib.load(disp_path),
                "q90": float(meta["q_hat_dispersion_90"]),
                "eps": float(meta.get("epsilon", 1.0)),
            }

    def predict(self, feature_dict: dict) -> tuple[dict, float]:
        row = {f: float(feature_dict.get(f, 0.0)) for f in self.feature_names}
        X = pd.DataFrame([row])[self.feature_names]
        t0 = time.perf_counter()
        out = {}
        for target_key, label, color in TARGET_SPECS:
            bundle = self.models[target_key]
            y_hat = float(bundle["base"].predict(X)[0])
            sigma = float(bundle["disp"].predict(X)[0])
            half_w = bundle["q90"] * max(sigma, bundle["eps"])
            out[target_key] = {
                "label": label,
                "color": color,
                "point": y_hat,
                "low": y_hat - half_w,
                "high": y_hat + half_w,
                "half_width": half_w,
            }
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out, elapsed_ms


class FIAApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("HVAC Fault Impact Analysis (FIA) — Surrogate & 90% Conformal Predictor")
        self.geometry("1280x800")
        self.minsize(1120, 720)

        try:
            self.engine = SurrogateEngine()
        except Exception as exc:
            messagebox.showerror("Model Load Error", f"Failed to load models from:\n{MODEL_DIR}\n\n{exc}")
            self.destroy()
            return

        self.sys_vars = {}
        self.sys_sev_vars = {}
        self.sys_sev_labels = {}
        self.sys_checks = {}
        self.sys_scales = {}

        self._build_ui()
        self._run_prediction()

    def _build_ui(self):
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")

        main = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # --- LEFT PANEL: Inputs (Scrollable) ---
        left_container = ttk.Frame(main, width=540)
        main.add(left_container, weight=1)

        canvas = tk.Canvas(left_container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(left_container, orient=tk.VERTICAL, command=canvas.yview)
        self.left_frame = ttk.Frame(canvas)
        self.left_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas_window = canvas.create_window((0, 0), window=self.left_frame, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(canvas_window, width=e.width))
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Mousewheel scrolling on left panel
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        self._build_baseline_section()
        self._build_system_faults_section()
        self._build_zone_faults_section()
        self._build_action_bar()

        # --- RIGHT PANEL: Results & Plots ---
        right_frame = ttk.Frame(main)
        main.add(right_frame, weight=2)
        self._build_results_section(right_frame)

    def _build_baseline_section(self):
        lf = ttk.LabelFrame(self.left_frame, text="1. Building & Climate Context (Observable Inputs)", padding=8)
        lf.pack(fill=tk.X, padx=6, pady=(4, 6))

        # City preset
        ttk.Label(lf, text="Climate Preset:").grid(row=0, column=0, sticky="w", pady=2)
        self.city_var = tk.StringVar(value=list(CITY_PRESETS.keys())[0])
        city_cb = ttk.Combobox(lf, textvariable=self.city_var, values=list(CITY_PRESETS.keys()),
                               state="readonly", width=36)
        city_cb.grid(row=0, column=1, columnspan=3, sticky="ew", padx=(6, 0), pady=2)
        city_cb.bind("<<ComboboxSelected>>", self._on_city_change)

        # HDD18 & CDD10
        ttk.Label(lf, text="HDD18 [°C·d]:").grid(row=1, column=0, sticky="w", pady=2)
        self.hdd_var = tk.DoubleVar(value=4664.37)
        self.hdd_entry = ttk.Entry(lf, textvariable=self.hdd_var, width=11, state="readonly")
        self.hdd_entry.grid(row=1, column=1, sticky="w", padx=(6, 12), pady=2)

        ttk.Label(lf, text="CDD10 [°C·d]:").grid(row=1, column=2, sticky="w", pady=2)
        self.cdd_var = tk.DoubleVar(value=1119.29)
        self.cdd_entry = ttk.Entry(lf, textvariable=self.cdd_var, width=11, state="readonly")
        self.cdd_entry.grid(row=1, column=3, sticky="w", padx=(6, 0), pady=2)

        # Aspect ratio
        ttk.Label(lf, text="Aspect Ratio:").grid(row=2, column=0, sticky="w", pady=2)
        self.aspect_var = tk.StringVar(value=list(ASPECT_PRESETS.keys())[6])  # 1.50
        aspect_cb = ttk.Combobox(lf, textvariable=self.aspect_var, values=list(ASPECT_PRESETS.keys()),
                                 state="readonly", width=36)
        aspect_cb.grid(row=2, column=1, columnspan=3, sticky="ew", padx=(6, 0), pady=2)

        # Vintage tier
        ttk.Label(lf, text="Envelope Vintage:").grid(row=3, column=0, sticky="w", pady=2)
        self.vintage_var = tk.StringVar(value=list(VINTAGE_PRESETS.keys())[2])  # Tier 3
        vintage_cb = ttk.Combobox(lf, textvariable=self.vintage_var, values=list(VINTAGE_PRESETS.keys()),
                                  state="readonly", width=36)
        vintage_cb.grid(row=3, column=1, columnspan=3, sticky="ew", padx=(6, 0), pady=2)

        # WWR
        ttk.Label(lf, text="WWR [0.20–0.60]:").grid(row=4, column=0, sticky="w", pady=2)
        self.wwr_var = tk.DoubleVar(value=0.40)
        self.wwr_lbl = ttk.Label(lf, text="0.40", width=6)
        wwr_scale = ttk.Scale(lf, from_=0.20, to=0.60, variable=self.wwr_var,
                              command=lambda v: self.wwr_lbl.config(text=f"{float(v):.2f}"))
        wwr_scale.grid(row=4, column=1, columnspan=2, sticky="ew", padx=(6, 6), pady=2)
        self.wwr_lbl.grid(row=4, column=3, sticky="w")

        # Occupancy hours
        ttk.Label(lf, text="Occ. Hours [8–16 h/d]:").grid(row=5, column=0, sticky="w", pady=2)
        self.occ_var = tk.DoubleVar(value=12.0)
        self.occ_lbl = ttk.Label(lf, text="12.0 h", width=6)
        occ_scale = ttk.Scale(lf, from_=8.0, to=16.0, variable=self.occ_var,
                              command=lambda v: self.occ_lbl.config(text=f"{float(v):.1f} h"))
        occ_scale.grid(row=5, column=1, columnspan=2, sticky="ew", padx=(6, 6), pady=2)
        self.occ_lbl.grid(row=5, column=3, sticky="w")

        lf.columnconfigure(1, weight=1)
        lf.columnconfigure(2, weight=1)

    def _build_system_faults_section(self):
        lf = ttk.LabelFrame(
            self.left_frame,
            text="2. Central AHU Faults (Category-Safe; Max 2 Total Faults)",
            padding=8
        )
        lf.pack(fill=tk.X, padx=6, pady=4)

        current_cat = None
        row_idx = 0
        for key, label, cat, is_cont, smin, smax, sdef, fmt in SYSTEM_FAULT_SPECS:
            if cat != current_cat:
                current_cat = cat
                hdr = ttk.Label(lf, text=f"[{cat}]", font=("Segoe UI", 8, "bold"), foreground="#2b6cb0")
                hdr.grid(row=row_idx, column=0, columnspan=3, sticky="w", pady=(4, 1))
                row_idx += 1

            var = tk.BooleanVar(value=False)
            self.sys_vars[key] = var
            cb = ttk.Checkbutton(lf, text=label, variable=var,
                                 command=lambda k=key: self._on_system_toggle(k))
            cb.grid(row=row_idx, column=0, sticky="w", padx=(6, 4), pady=1)
            self.sys_checks[key] = cb

            if is_cont:
                svar = tk.DoubleVar(value=sdef)
                self.sys_sev_vars[key] = svar
                lbl = ttk.Label(lf, text=fmt(sdef), width=14, foreground="#4a5568")
                lbl.grid(row=row_idx, column=2, sticky="w", padx=(4, 0))
                self.sys_sev_labels[key] = lbl

                scale = ttk.Scale(
                    lf, from_=smin, to=smax, variable=svar, length=120,
                    command=lambda v, k=key, f=fmt: self._on_sys_slider(k, float(v), f)
                )
                scale.grid(row=row_idx, column=1, sticky="ew", padx=4)
                scale.state(["disabled"])
                self.sys_scales[key] = scale
            else:
                ttk.Label(lf, text=fmt(1.0), foreground="#718096").grid(row=row_idx, column=2, sticky="w", padx=(4, 0))

            row_idx += 1

        lf.columnconfigure(1, weight=1)

    def _build_zone_faults_section(self):
        lf = ttk.LabelFrame(
            self.left_frame,
            text="3. Zone Terminal Faults (Representative Zones; Max 2 Total Faults)",
            padding=8
        )
        lf.pack(fill=tk.X, padx=6, pady=4)

        self.zone_slots = []
        zone_type_labels = [v[0] for v in ZONE_FAULT_TYPES.values()]
        self.zone_label_to_key = {v[0]: k for k, v in ZONE_FAULT_TYPES.items()}

        for slot_idx in range(2):
            row_f = ttk.Frame(lf)
            row_f.pack(fill=tk.X, pady=3)

            en_var = tk.BooleanVar(value=False)
            cb = ttk.Checkbutton(row_f, text=f"Zone Fault {slot_idx + 1}:", variable=en_var,
                                 command=lambda idx=slot_idx: self._on_zone_toggle(idx))
            cb.grid(row=0, column=0, sticky="w")

            orient_var = tk.StringVar(value=ZONE_ORIENTATIONS[slot_idx])
            orient_cb = ttk.Combobox(row_f, textvariable=orient_var, values=ZONE_ORIENTATIONS,
                                     state="readonly", width=7)
            orient_cb.grid(row=0, column=1, padx=4)
            orient_cb.bind("<<ComboboxSelected>>", lambda e, idx=slot_idx: self._on_zone_change(idx))

            ftype_var = tk.StringVar(value=zone_type_labels[0])
            ftype_cb = ttk.Combobox(row_f, textvariable=ftype_var, values=zone_type_labels,
                                    state="readonly", width=28)
            ftype_cb.grid(row=0, column=2, padx=4, sticky="ew")
            ftype_cb.bind("<<ComboboxSelected>>", lambda e, idx=slot_idx: self._on_zone_type_change(idx))

            sev_var = tk.DoubleVar(value=0.50)
            sev_lbl = ttk.Label(row_f, text="50% fixed flow", width=15, foreground="#4a5568")
            sev_lbl.grid(row=1, column=2, sticky="e", padx=4)

            sev_scale = ttk.Scale(row_f, from_=0.10, to=0.95, variable=sev_var,
                                  command=lambda v, idx=slot_idx: self._on_zone_slider(idx, float(v)))
            sev_scale.grid(row=1, column=0, columnspan=2, sticky="ew", padx=(18, 4), pady=(2, 0))
            sev_scale.state(["disabled"])

            row_f.columnconfigure(2, weight=1)
            self.zone_slots.append({
                "enabled": en_var,
                "orient": orient_var,
                "ftype": ftype_var,
                "sev": sev_var,
                "sev_lbl": sev_lbl,
                "sev_scale": sev_scale,
            })

    def _build_action_bar(self):
        frame = ttk.Frame(self.left_frame, padding=(6, 6))
        frame.pack(fill=tk.X, padx=6, pady=4)

        self.status_var = tk.StringVar(value="Active faults: 0 / 2 (Fault-free baseline)")
        ttk.Label(frame, textvariable=self.status_var, foreground="#2b6cb0",
                  wraplength=480, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 6))

        btns = ttk.Frame(frame)
        btns.pack(fill=tk.X)
        ttk.Button(btns, text="Predict Impacts", command=self._run_prediction).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btns, text="Reset All Faults", command=self._reset_faults).pack(side=tk.LEFT)

    def _build_results_section(self, parent):
        # Top: Numerical Table
        tbl_frame = ttk.LabelFrame(parent, text="Predicted Annual Fault Impacts & 90% Conformal Intervals", padding=8)
        tbl_frame.pack(fill=tk.X, padx=6, pady=(4, 6))

        cols = ("metric", "point", "low", "high", "half_w")
        self.tree = ttk.Treeview(tbl_frame, columns=cols, show="headings", height=4)
        self.tree.heading("metric", text="Target Metric")
        self.tree.heading("point", text="Point Pred. [%]")
        self.tree.heading("low", text="Lower 90% [%]")
        self.tree.heading("high", text="Upper 90% [%]")
        self.tree.heading("half_w", text="90% Half-Width [±%]")
        self.tree.column("metric", width=190, anchor="w")
        for c in ("point", "low", "high", "half_w"):
            self.tree.column(c, width=115, anchor="center")
        self.tree.pack(fill=tk.X)

        self.runtime_var = tk.StringVar(value="")
        ttk.Label(tbl_frame, textvariable=self.runtime_var, foreground="#4a5568").pack(anchor="e", pady=(4, 0))

        # Bottom: Matplotlib Plots
        plot_frame = ttk.LabelFrame(parent, text="Impact Range Visualization (Point Estimate & 90% Prediction Interval)", padding=6)
        plot_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 4))

        self.fig = Figure(figsize=(7.2, 5.2), dpi=100)
        self.ax_energy = self.fig.add_subplot(2, 1, 1)
        self.ax_unmet = self.fig.add_subplot(2, 1, 2)
        self.fig.subplots_adjust(left=0.25, right=0.95, top=0.92, bottom=0.12, hspace=0.48)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # --- Event & Constraint Handlers ---

    def _active_fault_count(self) -> int:
        n_sys = sum(1 for v in self.sys_vars.values() if v.get())
        n_zone = sum(1 for s in self.zone_slots if s["enabled"].get())
        return n_sys + n_zone

    def _on_city_change(self, _event=None):
        vals = CITY_PRESETS[self.city_var.get()]
        if vals is None:
            self.hdd_entry.config(state="normal")
            self.cdd_entry.config(state="normal")
        else:
            self.hdd_var.set(vals[0])
            self.cdd_var.set(vals[1])
            self.hdd_entry.config(state="readonly")
            self.cdd_entry.config(state="readonly")

    def _on_sys_slider(self, key: str, val: float, fmt):
        self.sys_sev_labels[key].config(text=fmt(val))

    def _on_system_toggle(self, key: str):
        if self.sys_vars[key].get():
            if self._active_fault_count() > 2:
                self.sys_vars[key].set(False)
                messagebox.showwarning("Max Concurrent Faults", "Training regime supports at most 2 concurrent active faults.")
                return
            # Enforce category-safe exclusivity within the same central AHU category
            cat = next(c for k, _, c, *_ in SYSTEM_FAULT_SPECS if k == key)
            for other_k, _, other_c, *_ in SYSTEM_FAULT_SPECS:
                if other_k != key and other_c == cat and self.sys_vars[other_k].get():
                    self.sys_vars[other_k].set(False)
                    if other_k in self.sys_scales:
                        self.sys_scales[other_k].state(["disabled"])
            if key in self.sys_scales:
                self.sys_scales[key].state(["!disabled"])
        else:
            if key in self.sys_scales:
                self.sys_scales[key].state(["disabled"])
        self._update_status()

    def _on_zone_toggle(self, idx: int):
        slot = self.zone_slots[idx]
        if slot["enabled"].get():
            if self._active_fault_count() > 2:
                slot["enabled"].set(False)
                messagebox.showwarning("Max Concurrent Faults", "Training regime supports at most 2 concurrent active faults.")
                return
            other = self.zone_slots[1 - idx]
            if other["enabled"].get() and slot["orient"].get() == other["orient"].get():
                # Automatically pick a different zone orientation to preserve 1 fault/zone
                for z in ZONE_ORIENTATIONS:
                    if z != other["orient"].get():
                        slot["orient"].set(z)
                        break
            self._sync_zone_slider(idx)
        else:
            slot["sev_scale"].state(["disabled"])
        self._update_status()

    def _on_zone_change(self, idx: int):
        slot = self.zone_slots[idx]
        other = self.zone_slots[1 - idx]
        if slot["enabled"].get() and other["enabled"].get() and slot["orient"].get() == other["orient"].get():
            messagebox.showwarning("Zone Conflict", "Select two distinct representative zones for dual zone faults.")
            for z in ZONE_ORIENTATIONS:
                if z != other["orient"].get():
                    slot["orient"].set(z)
                    break
        self._update_status()

    def _on_zone_type_change(self, idx: int):
        self._sync_zone_slider(idx)

    def _sync_zone_slider(self, idx: int):
        slot = self.zone_slots[idx]
        fkey = self.zone_label_to_key[slot["ftype"].get()]
        _, is_cont, smin, smax, sdef, fmt = ZONE_FAULT_TYPES[fkey]
        if is_cont:
            slot["sev_scale"].configure(from_=smin, to=smax)
            val = max(smin, min(smax, slot["sev"].get()))
            slot["sev"].set(val)
            slot["sev_lbl"].config(text=fmt(val))
            if slot["enabled"].get():
                slot["sev_scale"].state(["!disabled"])
            else:
                slot["sev_scale"].state(["disabled"])
        else:
            slot["sev"].set(1.0)
            slot["sev_lbl"].config(text=fmt(1.0))
            slot["sev_scale"].state(["disabled"])

    def _on_zone_slider(self, idx: int, val: float):
        slot = self.zone_slots[idx]
        fkey = self.zone_label_to_key[slot["ftype"].get()]
        fmt = ZONE_FAULT_TYPES[fkey][5]
        slot["sev_lbl"].config(text=fmt(val))

    def _update_status(self):
        n = self._active_fault_count()
        note = ""
        if self.zone_slots[0]["enabled"].get() and self.zone_slots[1]["enabled"].get():
            pair = (self.zone_slots[0]["orient"].get(), self.zone_slots[1]["orient"].get())
            if pair not in TRAINED_ZONE_PAIRS:
                note = " | Note: Preset Tier-4 pairs were CORE+SOUTH, SOUTH+NORTH, SOUTH+EAST."
        self.status_var.set(f"Active faults: {n} / 2{note}")

    def _reset_faults(self):
        for k, var in self.sys_vars.items():
            var.set(False)
            if k in self.sys_scales:
                self.sys_scales[k].state(["disabled"])
        for slot in self.zone_slots:
            slot["enabled"].set(False)
            slot["sev_scale"].state(["disabled"])
        self._update_status()
        self._run_prediction()

    def _collect_features(self) -> dict:
        feats = {
            "hdd18": float(self.hdd_var.get()),
            "cdd10": float(self.cdd_var.get()),
            "aspect_ratio": ASPECT_PRESETS[self.aspect_var.get()],
            "wwr": float(self.wwr_var.get()),
            "occ_hours": float(self.occ_var.get()),
            "vintage_tier": VINTAGE_PRESETS[self.vintage_var.get()],
        }
        for key, _, _, is_cont, *_ in SYSTEM_FAULT_SPECS:
            if self.sys_vars[key].get():
                feats[key] = float(self.sys_sev_vars[key].get()) if is_cont else 1.0
        for slot in self.zone_slots:
            if slot["enabled"].get():
                fkey = self.zone_label_to_key[slot["ftype"].get()]
                zone = slot["orient"].get().lower()
                is_cont = ZONE_FAULT_TYPES[fkey][1]
                feats[f"{fkey}_{zone}"] = float(slot["sev"].get()) if is_cont else 1.0
        return feats

    def _run_prediction(self):
        try:
            feats = self._collect_features()
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter valid numeric values for HDD18 and CDD10.")
            return

        preds, elapsed_ms = self.engine.predict(feats)

        # Update table
        for item in self.tree.get_children():
            self.tree.delete(item)
        for tkey, _, _ in TARGET_SPECS:
            r = preds[tkey]
            self.tree.insert("", tk.END, values=(
                r["label"],
                f"{r['point']:+.2f}",
                f"{r['low']:+.2f}",
                f"{r['high']:+.2f}",
                f"±{r['half_width']:.2f}",
            ))
        self.runtime_var.set(f"Inference time: {elapsed_ms:.1f} ms across all 4 XGBoost + Adaptive ICP surrogates")

        # Update Energy plot
        self.ax_energy.clear()
        e_keys = ["pct_delta_fan", "pct_delta_heating", "pct_delta_cooling"]
        y_pos = np.arange(len(e_keys))
        all_vals = [0.0]
        for i, k in enumerate(e_keys):
            r = preds[k]
            all_vals.extend([r["low"], r["high"]])
            self.ax_energy.plot([r["low"], r["high"]], [i, i], color=r["color"], lw=4.5, solid_capstyle="round", alpha=0.85)
            self.ax_energy.plot([r["low"], r["low"]], [i - 0.14, i + 0.14], color=r["color"], lw=1.8)
            self.ax_energy.plot([r["high"], r["high"]], [i - 0.14, i + 0.14], color=r["color"], lw=1.8)
            self.ax_energy.scatter(r["point"], i, color="white", edgecolor=r["color"], s=65, linewidth=2.2, zorder=4)
            self.ax_energy.text(r["high"], i + 0.24, f"{r['point']:+.1f}% [{r['low']:+.1f}%, {r['high']:+.1f}%]",
                                ha="right", va="bottom", fontsize=8.5, fontweight="bold", color=r["color"])

        span = max(max(all_vals) - min(all_vals), 20.0)
        self.ax_energy.set_xlim(min(all_vals) - 0.12 * span, max(all_vals) + 0.18 * span)
        self.ax_energy.set_ylim(-0.55, 2.75)
        self.ax_energy.axvline(0, color="#4a5568", linestyle="--", linewidth=1.1)
        self.ax_energy.set_yticks(y_pos)
        self.ax_energy.set_yticklabels([preds[k]["label"] for k in e_keys], fontsize=9.5, fontweight="bold")
        self.ax_energy.set_xlabel("Annual Energy Change vs. G36 Baseline [%]", fontsize=9.5, fontweight="bold")
        self.ax_energy.grid(axis="x", linestyle=":", alpha=0.55)
        self.ax_energy.spines["top"].set_visible(False)
        self.ax_energy.spines["right"].set_visible(False)

        legend_handles = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#2d3748",
                   markeredgewidth=2.0, markersize=6.5, label="Point Prediction"),
            Line2D([0], [0], color="#2d3748", lw=3.8, alpha=0.85, label="90% Conformal PI"),
        ]
        self.ax_energy.legend(handles=legend_handles, loc="upper left", fontsize=8.2, frameon=True)

        # Update Unmet Hours plot
        self.ax_unmet.clear()
        ru = preds["pct_delta_unmet_hours"]
        self.ax_unmet.axvline(0, color="#4a5568", linestyle="--", linewidth=1.1)
        self.ax_unmet.plot([ru["low"], ru["high"]], [0, 0], color=ru["color"], lw=4.5, solid_capstyle="round", alpha=0.85)
        self.ax_unmet.plot([ru["low"], ru["low"]], [-0.14, 0.14], color=ru["color"], lw=1.8)
        self.ax_unmet.plot([ru["high"], ru["high"]], [-0.14, 0.14], color=ru["color"], lw=1.8)
        self.ax_unmet.scatter(ru["point"], 0, color="white", edgecolor=ru["color"], s=65, linewidth=2.2, zorder=4)
        self.ax_unmet.text(ru["point"], 0.24, f"{ru['point']:+.1f}%  [90% PI: {ru['low']:+.1f}% to {ru['high']:+.1f}%]",
                           ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=ru["color"])
        u_vals = [0.0, ru["low"], ru["high"]]
        u_span = max(max(u_vals) - min(u_vals), 20.0)
        self.ax_unmet.set_xlim(min(u_vals) - 0.12 * u_span, max(u_vals) + 0.12 * u_span)
        self.ax_unmet.set_ylim(-0.55, 0.72)
        self.ax_unmet.set_yticks([0])
        self.ax_unmet.set_yticklabels(["Occupied Unmet\nHours"], fontsize=9.5, fontweight="bold")
        self.ax_unmet.set_xlabel("Annual Occupied Unmet Hours Change vs. G36 Baseline [%]", fontsize=9.5, fontweight="bold")
        self.ax_unmet.grid(axis="x", linestyle=":", alpha=0.55)
        self.ax_unmet.spines["top"].set_visible(False)
        self.ax_unmet.spines["right"].set_visible(False)

        self.canvas.draw()


if __name__ == "__main__":
    app = FIAApp()
    app.mainloop()

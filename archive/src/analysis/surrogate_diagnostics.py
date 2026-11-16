"""
surrogate_diagnostics.py
Diagnostic visualizations and evaluation figures for multi-archetype surrogate models.

Generates:
1. Parity plots (Actual vs Predicted with R2, RMSE, CVRMSE metrics)
2. Combined 2x2 diagnostic & publication grids (PNG and SVG)
3. SHAP feature importance beeswarm plots for relative energy and comfort targets (% delta)
"""

import os
import argparse
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
try:
    import shap
    SHAP_AVAILABLE = True
except (ImportError, Exception):
    shap = None  # type: ignore
    SHAP_AVAILABLE = False

# -----------------------------------------------------------------------------
# Configuration & Constants
# -----------------------------------------------------------------------------
DEFAULT_DATA_PATH = os.path.join('data', 'multi_architype_outputs_context_feat.csv')
FALLBACK_DATA_PATH = os.path.join('data', 'multi_archetype_outputs.csv')
DEFAULT_MODEL_DIR = os.path.join('models', 'surrogates', 'multi_archetype_context_feat')
DEFAULT_SAVE_DIR = os.path.join('visualizations', 'multi_archetype_context_feat', 'surrogate_diagnostics')

BASE_FEATURE_COLS = [
    'hdd18', 'cdd10',
    'wwr', 'occ_hours', 'aspect_ratio', 'floor_area_m2', 'aspect_ratio_h', 'aspect_ratio_v',
    'r_val_wall', 'r_val_roof', 'u_val_win', 'shgc_win',
    'leaky_damper', 'stuck_damper', 'clg_valve_stuck_open', 'clg_valve_stuck_closed',
    'htg_valve_stuck_open', 'htg_valve_stuck_closed', 'no_eco_clg', 'high_htg_limit_tmp',
    'manual_sat_reset', 'fixed_sat', 'always_on', 'no_setup',
    'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high'
]

TARGET_COLS = [
    'pct_delta_cooling',
    'pct_delta_heating',
    'pct_delta_fan',
    'pct_delta_unmet_hours'
]

TARGET_LABELS = {
    'pct_delta_cooling': 'Cooling Energy Change [%]',
    'pct_delta_heating': 'Heating Energy Change [%]',
    'pct_delta_fan': 'Fan Energy Use Change [%]',
    'pct_delta_unmet_hours': 'Unmet Occupied Hours Change [%]',
    'delta_unmet_hours': 'Unmet Occupied Hours Change [hrs]'
}


# -----------------------------------------------------------------------------
# Data Loading & Preparation
# -----------------------------------------------------------------------------
def load_and_prepare_test_data(data_path=DEFAULT_DATA_PATH, test_size=0.20, random_state=42):
    """Loads dataset and reproduces the stratified test holdout split."""
    if not os.path.exists(data_path):
        if os.path.exists(FALLBACK_DATA_PATH):
            data_path = FALLBACK_DATA_PATH
        else:
            raise FileNotFoundError(f"Could not locate dataset at: {data_path}")
        
    print(f"Loading surrogate test dataset: {data_path}")
    df = pd.read_csv(data_path)
    df.columns = [c.strip() for c in df.columns]

    # Calculate pct_delta_unmet_hours relative to baseline if missing
    if 'pct_delta_unmet_hours' not in df.columns:
        if 'unmet_occupied_hours' in df.columns and 'scenario_type' in df.columns and 'archetype_id' in df.columns:
            baseline_df = df[df['scenario_type'] == 'baseline'].set_index('archetype_id')['unmet_occupied_hours']
            df['baseline_unmet_hours'] = df['archetype_id'].map(baseline_df)
            safe_baseline = df['baseline_unmet_hours'].replace(0, np.nan)
            if 'delta_unmet_hours' in df.columns:
                df['pct_delta_unmet_hours'] = ((df['delta_unmet_hours'] / safe_baseline) * 100.0).fillna(0.0)
            else:
                df['pct_delta_unmet_hours'] = (((df['unmet_occupied_hours'] - df['baseline_unmet_hours']) / safe_baseline) * 100.0).fillna(0.0)
        elif 'delta_unmet_hours' in df.columns:
            df['pct_delta_unmet_hours'] = df['delta_unmet_hours']

    active_targets = [t for t in TARGET_COLS if t in df.columns]
    df = df.dropna(subset=active_targets).reset_index(drop=True)

    # Stratified Split (isolate single instances to prevent split errors)
    strata = df['scenario_type']
    strata_counts = strata.value_counts()
    single_instance_strata = strata_counts.index[strata_counts < 2]
    mask_train_force = strata.isin(single_instance_strata) | strata.str.startswith('single_')

    df_splittable = df[~mask_train_force]
    _, df_test = train_test_split(
        df_splittable, test_size=test_size, stratify=df_splittable['scenario_type'], random_state=random_state
    )

    feature_cols = [c for c in BASE_FEATURE_COLS if c in df.columns]

    return df_test, feature_cols, active_targets


def load_surrogate_models(model_dir=DEFAULT_MODEL_DIR, active_targets=TARGET_COLS):
    """Loads all trained XGBoost model binaries."""
    models = {}
    for target in active_targets:
        model_file = os.path.join(model_dir, f"xgb_{target}.joblib")
        if not os.path.exists(model_file):
            # Try delta_unmet_hours if pct_delta_unmet_hours not found
            if target == 'pct_delta_unmet_hours':
                alt_file = os.path.join(model_dir, "xgb_delta_unmet_hours.joblib")
                if os.path.exists(alt_file):
                    models[target] = joblib.load(alt_file)
                    continue
            raise FileNotFoundError(f"Trained model not found at: {model_file}")
        models[target] = joblib.load(model_file)
    return models


# -----------------------------------------------------------------------------
# Diagnostic Plotting Functions
# -----------------------------------------------------------------------------
def plot_parity(ax, y_true, y_pred, label_text):
    """Renders a single parity subplot (actual vs predicted)."""
    ax.scatter(y_true, y_pred, alpha=0.65, color='#2B5C8F', edgecolors='k', linewidth=0.6, s=45)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    
    # 1:1 Reference Line
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2.0, label='Ideal 1:1 Line')
    
    # Metrics
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mean_val = np.mean(np.abs(y_true))
    cvrmse = (rmse / mean_val * 100.0) if mean_val != 0 else 0.0

    stats_text = f"$R^2 = {r2:.3f}$\nRMSE $= {rmse:.2f}$\nMAE $= {mae:.2f}$\nCV(RMSE) $= {cvrmse:.1f}\\%$"
    ax.text(
        0.05, 0.95, stats_text, transform=ax.transAxes,
        verticalalignment='top', fontsize=10,
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='#ccc')
    )
    
    ax.set_xlabel(f"Actual {label_text}", fontsize=11, fontweight='bold')
    ax.set_ylabel(f"Predicted {label_text}", fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='lower right')


def generate_parity_grid(models, df_test, feature_cols, active_targets, save_dir):
    """Generates 2x2 parity subplot grid for paper and diagnostic use."""
    os.makedirs(save_dir, exist_ok=True)
    X_test = df_test[feature_cols]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=300)
    
    for ax, target in zip(axes.flat, active_targets):
        y_true = df_test[target].values
        y_pred = models[target].predict(X_test)
        label_text = TARGET_LABELS.get(target, target)
        plot_parity(ax, y_true, y_pred, label_text)
        ax.set_title(label_text, fontsize=12, fontweight='bold')

    plt.tight_layout()
    
    # Save standard diagnostic grid
    diag_path_png = os.path.join(save_dir, "surrogate_diag_combined_all_metrics.png")
    diag_path_svg = os.path.join(save_dir, "surrogate_diag_combined_all_metrics.svg")
    paper_path_png = os.path.join(save_dir, "paper_2x2_parity_grid.png")
    paper_path_svg = os.path.join(save_dir, "paper_2x2_parity_grid.svg")

    fig.savefig(diag_path_png, bbox_inches='tight')
    fig.savefig(diag_path_svg, bbox_inches='tight')
    fig.savefig(paper_path_png, bbox_inches='tight')
    fig.savefig(paper_path_svg, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved 2x2 parity grids to: {save_dir}")


def generate_individual_diagnostics(models, df_test, feature_cols, active_targets, save_dir):
    """Generates individual parity plots per metric."""
    os.makedirs(save_dir, exist_ok=True)
    X_test = df_test[feature_cols]

    for target in active_targets:
        y_true = df_test[target].values
        y_pred = models[target].predict(X_test)
        label_text = TARGET_LABELS.get(target, target)

        fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
        plot_parity(ax, y_true, y_pred, label_text)
        ax.set_title(f"Surrogate Model Parity: {label_text}", fontsize=12, fontweight='bold')
        plt.tight_layout()

        out_png = os.path.join(save_dir, f"surrogate_diag_{target}.png")
        out_svg = os.path.join(save_dir, f"surrogate_diag_{target}.svg")
        fig.savefig(out_png, bbox_inches='tight')
        fig.savefig(out_svg, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved individual diagnostic: {out_png}")


def generate_shap_plots(models, df_test, feature_cols, active_targets, save_dir):
    """Computes SHAP explanations and generates beeswarm summary plots."""
    if not SHAP_AVAILABLE or shap is None:
        print("  • Warning: shap is not available on this system. Skipping SHAP plots.")
        return

    os.makedirs(save_dir, exist_ok=True)
    X_test = df_test[feature_cols]

    for target in active_targets:
        print(f"Computing SHAP values for: {target}...")
        model = models[target]
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_test)

        fig = plt.figure(figsize=(10, 8), dpi=300)
        shap.plots.beeswarm(shap_values, max_display=15, show=False)
        plt.title(f"SHAP Feature Attribution: {TARGET_LABELS.get(target, target)}", fontsize=12, fontweight='bold', pad=12)
        plt.tight_layout()

        out_path = os.path.join(save_dir, f"shap_beeswarm_{target}.png")
        plt.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved SHAP beeswarm to: {out_path}")


def run_surrogate_diagnostics(
    data_path=DEFAULT_DATA_PATH,
    model_dir=DEFAULT_MODEL_DIR,
    save_dir=DEFAULT_SAVE_DIR,
    combined_only=False
):
    """Complete diagnostic pipeline execution."""
    os.makedirs(save_dir, exist_ok=True)
    df_test, feature_cols, active_targets = load_and_prepare_test_data(data_path)
    models = load_surrogate_models(model_dir, active_targets)

    print("Generating 2x2 combined parity grid...")
    generate_parity_grid(models, df_test, feature_cols, active_targets, save_dir)

    if not combined_only:
        print("Generating individual diagnostic parity figures...")
        generate_individual_diagnostics(models, df_test, feature_cols, active_targets, save_dir)

        print("Generating SHAP beeswarm plots...")
        generate_shap_plots(models, df_test, feature_cols, active_targets, save_dir)

    print("Surrogate diagnostics completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate surrogate model diagnostic figures.")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to simulation dataset CSV")
    parser.add_argument("--models", default=DEFAULT_MODEL_DIR, help="Directory containing trained .joblib models")
    parser.add_argument("--output", default=DEFAULT_SAVE_DIR, help="Directory to save output figures")
    parser.add_argument(
        "--combined-only", "-c", action="store_true",
        help="Only generate the combined 2x2 SVG/PNG diagnostic figure for fast iteration."
    )
    args = parser.parse_args()

    run_surrogate_diagnostics(
        data_path=args.data,
        model_dir=args.models,
        save_dir=args.output,
        combined_only=args.combined_only
    )

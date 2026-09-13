"""
surrogate_trainer_multi_archetype.py
Automated training, cross-validation, evaluation, SHAP interpretation, and 
artifact saving pipeline for multi-archetype HVAC fault surrogate models.

Predicts relative percentage changes to baseline (% delta) for:
  1. Cooling energy transfer [%]
  2. Heating energy transfer [%]
  3. Fan energy use [%]
  4. Unmet occupied hours [%]
across continuous building and climate archetypes (aspect ratio, envelope thermal properties,
WWR, schedule, degree days, and HVAC fault intensities).
"""

from datetime import datetime
import os
import argparse
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import shap

# -----------------------------------------------------------------------------
# 1. Configuration & Constants
# -----------------------------------------------------------------------------
TODAY_STR = datetime.now().strftime("%Y%m%d")
DEFAULT_DATA_PATH = os.path.join('data', 'multi_archetype_outputs_3tier.csv')
FALLBACK_DATA_PATH = os.path.join('data', 'multi_archetype_outputs.csv')
DEFAULT_MODEL_DIR = os.path.join('models', f"{TODAY_STR}_detr_srgts")
DEFAULT_PLOTS_DIR = os.path.join('visualizations', f"{TODAY_STR}_detr_srgts")

# Transferable feature matrix X (3-tier vintage approach under Information Gap)
# Dimensionless and macro-scale features that transfer across diverse buildings
FEATURE_COLS = [
    # Macro Vintage Archetype (categorical / ordinal integer: 1, 2, 3)
    'vintage_tier',
    # Macro geometry & operational context (strictly dimensionless / normalized)
    'aspect_ratio', 'wwr', 'occ_hours',
    # Climate metrics
    'hdd18', 'cdd10',
    # 14 HVAC fault intensity variables
    'leaky_damper', 'stuck_damper', 'clg_valve_stuck_open', 'clg_valve_stuck_closed',
    'htg_valve_stuck_open', 'htg_valve_stuck_closed', 'no_eco_clg', 'high_htg_limit_tmp',
    'manual_sat_reset', 'fixed_sat', 'always_on', 'no_setup',
    'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high'
]

# Physical envelope properties (withheld from X, captured via 3-tier vintage)
OMITTED_FEATURE_COLS = [
    'r_val_wall', 'r_val_roof', 'u_val_win', 'shgc_win',
    'r_wall', 'r_roof', 'u_win',
    'floor_area_m2', 'aspect_ratio_h', 'aspect_ratio_v'
]

# All four targets are strictly % change to baseline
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

# Hyperparameters tuned per relative percentage target metric
XGB_PARAMS = {
    'pct_delta_cooling': {'n_estimators': 450, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.85},
    'pct_delta_heating': {'n_estimators': 450, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.85},
    'pct_delta_fan':     {'n_estimators': 400, 'max_depth': 5, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.85},
    'pct_delta_unmet_hours': {'n_estimators': 500, 'max_depth': 6, 'learning_rate': 0.04, 'subsample': 0.8, 'colsample_bytree': 0.85},
    'delta_unmet_hours': {'n_estimators': 500, 'max_depth': 6, 'learning_rate': 0.03, 'subsample': 0.8, 'colsample_bytree': 0.85}
}


# -----------------------------------------------------------------------------
# 2. Dataset Loading & Stratified Splitting
# -----------------------------------------------------------------------------
def load_and_split_dataset(csv_path=DEFAULT_DATA_PATH, test_size=0.20, random_state=42):
    """
    Loads multi-archetype simulation dataset and performs scenario-stratified 
    train/test split (20% holdout test) guaranteeing representation of baseline, 
    single, and dual fault scenarios across all archetypes.
    Enforces unmet hours denominator clamping (>= 10.0 hrs) and utilizes the 3-tier
    vintage representation while omitting continuous envelope parameters from X.
    """
    if not os.path.exists(csv_path):
        if os.path.exists(FALLBACK_DATA_PATH):
            print(f"Primary data path '{csv_path}' not found, falling back to '{FALLBACK_DATA_PATH}'")
            csv_path = FALLBACK_DATA_PATH
        else:
            raise FileNotFoundError(f"Dataset file not found at: {csv_path}")

    print(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    # Ensure vintage_tier is present; synthesize if missing from legacy CSVs
    if 'vintage_tier' not in df.columns:
        if 'vintage' in df.columns:
            df['vintage_tier'] = df['vintage']
        elif 'r_val_wall' in df.columns and 'u_val_win' in df.columns:
            r_roof = df['r_val_roof'] if 'r_val_roof' in df.columns else 4.0
            shgc = df['shgc_win'] if 'shgc_win' in df.columns else 0.40
            scores = df['r_val_wall'] + r_roof - 2.0 * df['u_val_win'] - 5.0 * shgc
            arch_scores = df.groupby('archetype_id').apply(lambda g: scores.loc[g.index].iloc[0])
            tier_map = pd.qcut(arch_scores, 3, labels=[1, 2, 3]).astype(int).to_dict()
            df['vintage_tier'] = df['archetype_id'].map(tier_map)
        else:
            df['vintage_tier'] = 2

    df['vintage_tier'] = df['vintage_tier'].astype(int)

    # Clamp baseline unmet hours denominator to >= 10.0 to avoid division-by-zero explosions
    if 'unmet_occupied_hours' in df.columns and 'scenario_type' in df.columns:
        base_df = df[df['scenario_type'] == 'baseline'].set_index('archetype_id')
        if not base_df.empty:
            base_unmet_dict = base_df['unmet_occupied_hours'].to_dict()
            def safe_pct_unmet(row):
                base_val = base_unmet_dict.get(row['archetype_id'], 0.0)
                safe_base = max(base_val, 10.0)
                diff = row['unmet_occupied_hours'] - base_val
                return round((diff / safe_base) * 100.0, 4)
            df['pct_delta_unmet_hours'] = df.apply(safe_pct_unmet, axis=1)

    # Drop records with missing target values if any simulation failed
    active_targets = [t for t in TARGET_COLS if t in df.columns]
    df = df.dropna(subset=active_targets).reset_index(drop=True)
    
    # 1. Isolate strictly transferable features for X (3-tier vintage approach)
    active_features = [f for f in FEATURE_COLS if f in df.columns]
    active_features = [f for f in active_features if f not in OMITTED_FEATURE_COLS]

    strata = df['scenario_type']
    
    # Handle rare strata with fewer than 2 instances by placing them directly in training
    strata_counts = strata.value_counts()
    single_instance_strata = strata_counts.index[strata_counts < 2]
    
    mask_train_force = strata.isin(single_instance_strata)
    
    df_forced_train = df[mask_train_force]
    df_splittable = df[~mask_train_force]

    X_split = df_splittable[active_features]
    Y_split = df_splittable[active_targets]
    strata_split = df_splittable['scenario_type']
    
    X_train_sub, X_test, Y_train_sub, Y_test = train_test_split(
        X_split, Y_split, test_size=test_size, stratify=strata_split, random_state=random_state
    )
    
    # Recombine forced instances into training set
    X_train = pd.concat([df_forced_train[active_features], X_train_sub]).reset_index(drop=True)
    Y_train = pd.concat([df_forced_train[active_targets], Y_train_sub]).reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    Y_test = Y_test.reset_index(drop=True)
    
    print(f"Multi-Archetype Dataset Loaded Successfully (3-Tier Vintage Approach)!")
    print(f"  • Total Valid Simulation Runs: {len(df)}")
    print(f"  • Feature Columns ({len(active_features)}): {active_features}")
    print(f"  • Target Metrics ({len(active_targets)}): {active_targets}")
    print(f"  • Training Samples: {len(X_train)} ({len(X_train)/len(df)*100:.1f}%)")
    print(f"  • Testing Samples:  {len(X_test)} ({len(X_test)/len(df)*100:.1f}%)\n")
    
    return X_train, X_test, Y_train, Y_test, df, active_features, active_targets


# -----------------------------------------------------------------------------
# 3. Performance Metrics Calculation
# -----------------------------------------------------------------------------
def calculate_metrics(y_true, y_pred):
    """
    Calculates standard ML metrics (R2, MAE, RMSE) alongside ASHRAE G14 
    calibration metrics (CV_RMSE, NMBE, MAPE).
    Includes zero-division safeguards for zero-mean or zero-inflated targets.
    """
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    y_mean = np.mean(y_true)
    
    # Safeguard against zero-division
    if y_mean == 0 or np.isnan(y_mean):
        cv_rmse = 0.0
        nmbe = 0.0
    else:
        # CV(RMSE): Normalized root mean square error (%)
        cv_rmse = (rmse / abs(y_mean)) * 100
        
        # NMBE: Normalized mean bias error (%)
        nmbe = (np.sum(y_true - y_pred) / (len(y_true) * y_mean)) * 100
    
    # MAPE calculation with zero-masking
    non_zero = y_true != 0
    if np.any(non_zero):
        mape = np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100
    else:
        mape = 0.0
        
    return {
        'R2': r2, 
        'MAE': mae, 
        'RMSE': rmse, 
        'CV_RMSE_%': cv_rmse,
        'NMBE_%': nmbe,
        'MAPE_%': mape
    }


# -----------------------------------------------------------------------------
# 4. Diagnostic Visualizations (Parity Plots, SHAP Importance, Beeswarm, 2x2 Grid)
# -----------------------------------------------------------------------------
def generate_diagnostic_plots(target, y_true, y_pred, model, X_test, plots_dir):
    """
    Generates:
      1. Dual Subplot Figure (surrogate_diag_{target}.png and .svg):
         - Parity Plot (Actual EnergyPlus output vs Predicted surrogate output)
         - Global SHAP Feature Importance (Bar Chart across all active features)
      2. Standalone Beeswarm Figure (shap_beeswarm_{target}.png):
         - SHAP Summary Beeswarm Plot showing directional feature impact
    """
    os.makedirs(plots_dir, exist_ok=True)
    label_text = TARGET_LABELS.get(target, target)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # ---------------------------------------------------------
    # Plot A: Parity Plot (Actual vs Predicted)
    # ---------------------------------------------------------
    ax1.scatter(y_true, y_pred, alpha=0.65, color='#2B5C8F', edgecolors='k', linewidth=0.5, s=40)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1.5, label='Ideal 1:1 Line')
    
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    
    ax1.set_title(f"Parity Plot: {label_text}\n(Test R² = {r2:.4f}, RMSE = {rmse:.2f}, MAE = {mae:.2f})", fontweight='bold')
    ax1.set_xlabel(f"Actual {label_text} (EnergyPlus Simulation)", fontweight='bold')
    ax1.set_ylabel(f"Predicted {label_text} (XGBoost Surrogate)", fontweight='bold')
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax1.legend()
    
    # ---------------------------------------------------------
    # Calculate SHAP Values
    # ---------------------------------------------------------
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # Calculate mean absolute SHAP values for global importance
    shap_abs_mean = np.abs(shap_values).mean(axis=0)
    feature_names = X_test.columns
    
    # Sort features by SHAP importance
    indices = np.argsort(shap_abs_mean)
    
    # ---------------------------------------------------------
    # Plot B: Global SHAP Feature Importance (Bar Chart)
    # ---------------------------------------------------------
    ax2.barh(range(len(feature_names)), shap_abs_mean[indices], color='#1E8449', align='center')
    ax2.set_yticks(range(len(feature_names)))
    ax2.set_yticklabels([feature_names[i] for i in indices], fontsize=9)
    ax2.set_title(f"Global SHAP Feature Importance\nTarget: {label_text}", fontweight='bold')
    ax2.set_xlabel("mean(|SHAP value|) - Average Impact Magnitude", fontweight='bold')
    ax2.grid(True, linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    diag_plot_path_png = os.path.join(plots_dir, f"surrogate_diag_{target}.png")
    diag_plot_path_svg = os.path.join(plots_dir, f"surrogate_diag_{target}.svg")
    plt.savefig(diag_plot_path_png, dpi=300)
    plt.savefig(diag_plot_path_svg, dpi=300)
    plt.close()
    print(f"    - Diagnostic dual plot saved to: {diag_plot_path_png}")

    # ---------------------------------------------------------
    # Plot C: Standalone SHAP Summary (Beeswarm Plot)
    # ---------------------------------------------------------
    fig_bee = plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, max_display=15, show=False)
    plt.title(f"SHAP Summary (Directional Impact): {label_text}", fontweight='bold', pad=12)
    
    beeswarm_path = os.path.join(plots_dir, f"shap_beeswarm_{target}.png")
    plt.savefig(beeswarm_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    - SHAP beeswarm plot saved to:   {beeswarm_path}")


def generate_parity_grid(models, X_test, Y_test, active_targets, plots_dir):
    """Generates publication-quality 2x2 parity subplot grid for paper and reporting."""
    os.makedirs(plots_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=300)
    
    for ax, target in zip(axes.flat, active_targets):
        y_true = Y_test[target].values
        y_pred = models[target].predict(X_test)
        label_text = TARGET_LABELS.get(target, target)
        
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
        
        ax.set_title(label_text, fontsize=12, fontweight='bold')
        ax.set_xlabel(f"Actual {label_text}", fontsize=11, fontweight='bold')
        ax.set_ylabel(f"Predicted {label_text}", fontsize=11, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(loc='lower right')

    plt.tight_layout()
    
    paper_path_png = os.path.join(plots_dir, "paper_2x2_parity_grid.png")
    paper_path_svg = os.path.join(plots_dir, "paper_2x2_parity_grid.svg")
    diag_path_png = os.path.join(plots_dir, "surrogate_diag_combined_all_metrics.png")
    diag_path_svg = os.path.join(plots_dir, "surrogate_diag_combined_all_metrics.svg")

    fig.savefig(paper_path_png, bbox_inches='tight')
    fig.savefig(paper_path_svg, bbox_inches='tight')
    fig.savefig(diag_path_png, bbox_inches='tight')
    fig.savefig(diag_path_svg, bbox_inches='tight')
    plt.close(fig)
    print(f"  • Publication 2x2 parity grids saved to: {paper_path_png}")


# -----------------------------------------------------------------------------
# 5. Model Training & 5-Fold Cross-Validation Pipeline
# -----------------------------------------------------------------------------
def train_surrogate_models(X_train, Y_train, X_test, Y_test, active_targets, model_save_dir=DEFAULT_MODEL_DIR, plots_save_dir=DEFAULT_PLOTS_DIR):
    """
    Trains XGBoost Regressors for each relative target metric, performs 
    5-Fold Cross Validation, evaluates performance on holdout test set,
    saves model binaries, and generates diagnostic plots.
    """
    trained_models = {}
    metrics_summary = []
    
    os.makedirs(model_save_dir, exist_ok=True)
    os.makedirs(plots_save_dir, exist_ok=True)

    print("=" * 70)
    print("MULTI-ARCHETYPE SURROGATE MODEL TRAINING & VALIDATION PROGRESS")
    print(f"Destination Model Directory: {model_save_dir}")
    print(f"Destination Plots Directory: {plots_save_dir}")
    print("=" * 70)

    for target in active_targets:
        print(f"\n--- Training Model for Target: [{target}] ({TARGET_LABELS.get(target, target)}) ---")
        y_tr = Y_train[target].values
        y_te = Y_test[target].values
        
        params = XGB_PARAMS.get(target, {'n_estimators': 450, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.8})
        model = xgb.XGBRegressor(**params, random_state=42, n_jobs=-1)
        
        # 5-Fold Cross-Validation on Training Set
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_r2_scores = []
        
        # Use binned strata for continuous targets during CV
        y_binned = pd.qcut(y_tr, q=5, labels=False, duplicates='drop')
        
        for train_idx, val_idx in kf.split(X_train, y_binned):
            X_cv_tr, X_cv_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_cv_tr, y_cv_val = y_tr[train_idx], y_tr[val_idx]
            
            fold_model = xgb.XGBRegressor(**params, random_state=42, n_jobs=-1)
            fold_model.fit(X_cv_tr, y_cv_tr)
            preds_val = fold_model.predict(X_cv_val)
            cv_r2_scores.append(r2_score(y_cv_val, preds_val))
            
        print(f"  • 5-Fold CV Mean R² Score: {np.mean(cv_r2_scores):.4f} (±{np.std(cv_r2_scores):.4f})")
        
        # Train on Full Training Set
        model.fit(X_train, y_tr)
        
        # Evaluate on Untouched 20% Holdout Test Set
        y_pred = model.predict(X_test)
        test_metrics = calculate_metrics(y_te, y_pred)
        
        print(f"  • Holdout Test Set Results:")
        print(f"    - R² Score:   {test_metrics['R2']:.4f}")
        print(f"    - MAE:        {test_metrics['MAE']:.3f}%")
        print(f"    - RMSE:       {test_metrics['RMSE']:.3f}%")
        print(f"    - CV(RMSE):   {test_metrics['CV_RMSE_%']:.2f}%")
        print(f"    - NMBE:       {test_metrics['NMBE_%']:.2f}%")
        print(f"    - MAPE:       {test_metrics['MAPE_%']:.2f}%")
        
        # Save Model Artifact in new model folder
        model_filename = os.path.join(model_save_dir, f"xgb_{target}.joblib")
        joblib.dump(model, model_filename)
        print(f"  • Model artifact saved to: {model_filename}")
        
        trained_models[target] = model
        metrics_summary.append({
            'Target Metric': target,
            'Label': TARGET_LABELS.get(target, target),
            'CV_R2_Mean': np.mean(cv_r2_scores),
            'Test_R2': test_metrics['R2'],
            'Test_MAE': test_metrics['MAE'],
            'Test_RMSE': test_metrics['RMSE'],
            'Test_CV_RMSE_%': test_metrics['CV_RMSE_%'],
            'Test_NMBE_%': test_metrics['NMBE_%'],
            'Test_MAPE_%': test_metrics['MAPE_%']
        })
        
        # Generate Diagnostic Visualizations (Parity Plot, Global SHAP Bar, Standalone SHAP Beeswarm)
        generate_diagnostic_plots(target, y_te, y_pred, model, X_test, plots_save_dir)

    # Generate Combined 2x2 Publication Parity Grid
    print("\nGenerating 2x2 combined publication parity grid...")
    generate_parity_grid(trained_models, X_test, Y_test, active_targets, plots_save_dir)

    summary_df = pd.DataFrame(metrics_summary)
    summary_path = os.path.join(model_save_dir, 'surrogate_performance_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"\n  • Performance summary CSV saved to: {summary_path}")

    return trained_models, summary_df


# -----------------------------------------------------------------------------
# 6. Main Execution Entry Point
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Multi-Archetype Parametric HVAC Fault Surrogate Trainer")
    parser.add_argument("-d", "--data-path", type=str, default=DEFAULT_DATA_PATH,
                        help=f"Path to input CSV dataset (default: {DEFAULT_DATA_PATH})")
    parser.add_argument("-m", "--model-dir", type=str, default=DEFAULT_MODEL_DIR,
                        help=f"Directory to save trained model binaries (default: {DEFAULT_MODEL_DIR})")
    parser.add_argument("-p", "--plots-dir", type=str, default=DEFAULT_PLOTS_DIR,
                        help=f"Directory to save diagnostic plots (default: {DEFAULT_PLOTS_DIR})")
    parser.add_argument("-s", "--test-size", type=float, default=0.20,
                        help="Holdout test set fraction (default: 0.20)")
    parser.add_argument("-r", "--random-state", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")

    args = parser.parse_args()

    print("=" * 70)
    print("MULTI-ARCHETYPE SURROGATE MODEL TRAINING PIPELINE")
    print("=" * 70)
    print(f"Data Path       : {args.data_path}")
    print(f"Model Save Dir  : {args.model_dir}")
    print(f"Plots Save Dir  : {args.plots_dir}")
    print(f"Test Split Size : {args.test_size * 100:.1f}%")
    print("=" * 70)
    
    # 1. Load Data & Perform Stratified Train/Test Split
    X_train, X_test, Y_train, Y_test, raw_df, feat_cols, active_targets = load_and_split_dataset(
        csv_path=args.data_path,
        test_size=args.test_size,
        random_state=args.random_state
    )
    
    # 2. Train Models & Evaluate Folds + Holdout Test Set
    models, summary_df = train_surrogate_models(
        X_train, Y_train, X_test, Y_test,
        active_targets=active_targets,
        model_save_dir=args.model_dir,
        plots_save_dir=args.plots_dir
    )
    
    # 3. Print Final Performance Summary Table
    print("\n" + "=" * 70)
    print("FINAL MULTI-ARCHETYPE SURROGATE MODEL PERFORMANCE SUMMARY")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print(f"\n[SUCCESS] Multi-Archetype Surrogate Pipeline execution complete.")

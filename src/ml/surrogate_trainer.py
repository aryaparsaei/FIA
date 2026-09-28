"""
surrogate_trainer.py
Automated training, cross-validation, evaluation, and artifact saving pipeline
for building HVAC fault surrogate models.
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import shap

# -----------------------------------------------------------------------------
# 1. Configuration & Constants
# -----------------------------------------------------------------------------
DATA_PATH = os.path.join('data', 'test_batch_outputs.csv')
MODEL_SAVE_DIR = os.path.join('models', 'surrogates')
PLOTS_SAVE_DIR = os.path.join('visualizations', 'single_archetype', 'surrogate_diagnostics')

FEATURE_COLS = [
    'leaky_damper', 'stuck_damper', 'clg_valve_stuck_open', 'clg_valve_stuck_closed',
    'htg_valve_stuck_open', 'htg_valve_stuck_closed', 'no_eco_clg', 'high_htg_limit_tmp',
    'manual_sat_reset', 'fixed_sat', 'always_on', 'no_setup',
    'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high'
]

TARGET_COLS = [
    'total_cooling_energy_transfer',
    'total_heating_energy_transfer',
    'total_fan_energy_use',
    'unmet_occupied_hours'
]

TARGET_LABELS = {
    'total_cooling_energy_transfer': 'Cooling Energy [GJ]',
    'total_heating_energy_transfer': 'Heating Energy [GJ]',
    'total_fan_energy_use': 'Fan Energy [GJ]',
    'unmet_occupied_hours': 'Unmet Occupied [hrs]'
}

# Hyperparameters per target metric
XGB_PARAMS = {
    'total_cooling_energy_transfer': {'n_estimators': 300, 'max_depth': 5, 'learning_rate': 0.05, 'subsample': 0.8},
    'total_heating_energy_transfer': {'n_estimators': 300, 'max_depth': 5, 'learning_rate': 0.05, 'subsample': 0.8},
    'total_fan_energy_use':          {'n_estimators': 300, 'max_depth': 4, 'learning_rate': 0.05, 'subsample': 0.8},
    'unmet_occupied_hours':          {'n_estimators': 500, 'max_depth': 6, 'learning_rate': 0.03, 'subsample': 0.8}
}


# -----------------------------------------------------------------------------
# 2. Dataset Loading & Stratified Splitting
# -----------------------------------------------------------------------------
def load_and_split_dataset(csv_path, test_size=0.20, random_state=42):
    """
    Loads simulation dataset and performs scenario-stratified train/test split
    to guarantee representation of all single and dual fault combinations.
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    
    # Fill missing target values if any simulation failed
    df = df.dropna(subset=TARGET_COLS).reset_index(drop=True)
    
    X = df[FEATURE_COLS]
    Y = df[TARGET_COLS]
    strata = df['scenario_type']
    
    # Handle rare strata with only 1 instance by placing them directly in training
    strata_counts = strata.value_counts()
    single_instance_strata = strata_counts.index[strata_counts < 2]
    
    mask_train_force = strata.isin(single_instance_strata) | strata.str.startswith('single_')
    
    df_forced_train = df[mask_train_force]
    df_splittable = df[~mask_train_force]
    
    X_split = df_splittable[FEATURE_COLS]
    Y_split = df_splittable[TARGET_COLS]
    strata_split = df_splittable['scenario_type']
    
    X_train_sub, X_test, Y_train_sub, Y_test = train_test_split(
        X_split, Y_split, test_size=test_size, stratify=strata_split, random_state=random_state
    )
    
    # Recombine forced single-fault instances into training set
    X_train = pd.concat([df_forced_train[FEATURE_COLS], X_train_sub]).reset_index(drop=True)
    Y_train = pd.concat([df_forced_train[TARGET_COLS], Y_train_sub]).reset_index(drop=True)
    
    print(f"Dataset Loaded Successfully!")
    print(f"  • Total Valid Runs: {len(df)}")
    print(f"  • Training Samples: {len(X_train)} ({len(X_train)/len(df)*100:.1f}%)")
    print(f"  • Testing Samples:  {len(X_test)} ({len(X_test)/len(df)*100:.1f}%)\n")
    
    return X_train, X_test, Y_train, Y_test, df


# -----------------------------------------------------------------------------
# 3. Model Training & Cross-Validation Pipeline
# -----------------------------------------------------------------------------
def calculate_metrics(y_true, y_pred):
    """
    Calculates standard ML metrics alongside ASHRAE G14 calibration metrics.
    Includes zero-division safeguards for zero-inflated targets (unmet hours).
    """
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    y_mean = np.mean(y_true)
    
    # Safeguard against zero-division (crucial for baseline unmet_occupied_hours)
    if y_mean == 0:
        cv_rmse = 0.0
        nmbe = 0.0
    else:
        # CV(RMSE): Normalized standard deviation of the error (%)
        cv_rmse = (rmse / y_mean) * 100
        
        # NMBE: Global bias (Positive = Model under-predicts, Negative = Model over-predicts)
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
    

def train_surrogate_models(X_train, Y_train, X_test, Y_test):
    """
    Trains individual XGBoost Regressors for each target metric, performs 
    5-Fold Cross Validation, and evaluates final performance on test set.
    """
    trained_models = {}
    metrics_summary = []
    
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    os.makedirs(PLOTS_SAVE_DIR, exist_ok=True)

    print("=" * 70)
    print("SURROGATE MODEL TRAINING & VALIDATION PROGRESS")
    print("=" * 70)

    for target in TARGET_COLS:
        print(f"\n--- Training Model for Target: [{target}] ---")
        y_tr = Y_train[target].values
        y_te = Y_test[target].values
        
        params = XGB_PARAMS.get(target, {'n_estimators': 300, 'max_depth': 5, 'learning_rate': 0.05})
        model = xgb.XGBRegressor(**params, random_state=42, n_jobs=-1)
        
        # 5-Fold Cross-Validation on Training Set
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_r2_scores = []
        
        # Use simple binned strata for continuous targets during CV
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
        
        # Evaluate on Untouched Test Set
        y_pred = model.predict(X_test)
        test_metrics = calculate_metrics(y_te, y_pred)
        
        print(f"  • Holdout Test Set Results:")
        print(f"    - R² Score: {test_metrics['R2']:.4f}")
        print(f"    - MAE:      {test_metrics['MAE']:.3f}")
        print(f"    - RMSE:     {test_metrics['RMSE']:.3f}")
        print(f"    - MAPE:     {test_metrics['MAPE_%']:.2f}%")
        
        # Save Model Artifact
        model_filename = os.path.join(MODEL_SAVE_DIR, f"xgb_{target}.joblib")
        joblib.dump(model, model_filename)
        print(f"  • Model artifact saved to: {model_filename}")
        
        trained_models[target] = model
        metrics_summary.append({
            'Target Metric': target,
            'CV_R2_Mean': np.mean(cv_r2_scores),
            'Test_R2': test_metrics['R2'],
            'Test_MAE': test_metrics['MAE'],
            'Test_RMSE': test_metrics['RMSE'],
            'Test_CV_RMSE_%': test_metrics['CV_RMSE_%'],
            'Test_NMBE_%': test_metrics['NMBE_%'],
            'Test_MAPE_%': test_metrics['MAPE_%']
        })
        
        # Diagnostic Visualizations
        generate_diagnostic_plots(target, y_te, y_pred, model, X_test)

    return trained_models, pd.DataFrame(metrics_summary)


# -----------------------------------------------------------------------------
# 4. Diagnostic Visualization Generator (Parity Plots, SHAP Importance, Beeswarm)
# -----------------------------------------------------------------------------
def generate_diagnostic_plots(target, y_true, y_pred, model, X_test):
    """
    Generates Parity Plots (Actual vs Predicted), a Global SHAP Feature 
    Importance bar chart, and saves a standalone SHAP beeswarm plot.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # ---------------------------------------------------------
    # Plot A: Parity Plot (Actual vs Predicted)
    # ---------------------------------------------------------
    ax1.scatter(y_true, y_pred, alpha=0.7, color='#2B5C8F', edgecolors='k', linewidth=0.5)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1.5, label='Ideal 1:1 Line')
    
    r2 = r2_score(y_true, y_pred)
    ax1.set_title(f"Parity Plot: {TARGET_LABELS.get(target, target)}\n(Test R² = {r2:.4f})", fontweight='bold')
    ax1.set_xlabel("EnergyPlus Simulation Output")
    ax1.set_ylabel("Surrogate Model Prediction")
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
    ax2.set_title(f"Global SHAP Feature Importance\nTarget: {TARGET_LABELS.get(target, target)}", fontweight='bold')
    ax2.set_xlabel("mean(|SHAP value|) - Average Impact Magnitude")
    ax2.grid(True, linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    plot_path = os.path.join(PLOTS_SAVE_DIR, f"surrogate_diag_{target}.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # Plot C: Standalone SHAP Summary (Beeswarm Plot)
    # ---------------------------------------------------------
    # We save this separately because SHAP's internal formatting conflicts with subplots
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.title(f"SHAP Summary (Directional Impact): {TARGET_LABELS.get(target, target)}", fontweight='bold')
    
    beeswarm_path = os.path.join(PLOTS_SAVE_DIR, f"shap_beeswarm_{target}.png")
    plt.savefig(beeswarm_path, dpi=300, bbox_inches='tight')
    plt.close()


# -----------------------------------------------------------------------------
# 5. Main Execution Entry Point
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    print("=" * 70)
    print("BUILDING DIAGNOSTICS: SURROGATE MODEL TRAINING PIPELINE")
    print("=" * 70)
    
    if not os.path.exists(DATA_PATH):
        print(f"[ERROR] Dataset file not found at: {DATA_PATH}")
        print("Please run 'test_batch_parallel.py' first to generate simulation outputs.")
    else:
        # 1. Load Data
        X_train, X_test, Y_train, Y_test, raw_df = load_and_split_dataset(DATA_PATH)
        
        # 2. Train Models & Evaluate
        models, summary_df = train_surrogate_models(X_train, Y_train, X_test, Y_test)
        
        # 3. Print Final Performance Summary Table
        print("\n" + "=" * 70)
        print("FINAL SURROGATE MODEL PERFORMANCE SUMMARY")
        print("=" * 70)
        print(summary_df.to_string(index=False))
        
        # Save Summary CSV
        summary_df.to_csv(os.path.join('models', 'surrogate_performance_summary.csv'), index=False)
        print(f"\n[SUCCESS] Pipeline execution complete.")
        print(f"  • Model binaries saved in: {MODEL_SAVE_DIR}")
        print(f"  • Diagnostic plots saved in: {PLOTS_SAVE_DIR}")
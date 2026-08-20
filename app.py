import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go


# ==============================================================================
# 1. Configuration & Fault Manifest
# ==============================================================================
st.set_page_config(page_title="HVAC Fault Diagnostics", layout="wide")

MODEL_DIR = os.path.join('models', 'surrogates')
FEATURE_COLS = [
    'leaky_damper', 'stuck_damper', 'clg_valve_stuck_open', 'clg_valve_stuck_closed',
    'htg_valve_stuck_open', 'htg_valve_stuck_closed', 'no_eco_clg', 'high_htg_limit_tmp',
    'manual_sat_reset', 'fixed_sat', 'always_on', 'no_setup',
    'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high'
]

# Grouped definitions for UI rendering and logic constraints
FAULTS = {
    # --- HARD FAULTS ---
    'mixing_box': {
        'type': 'Hard', 'label': 'Mixing Box',
        'faults': {
            'leaky_damper': {'name': 'Leaky OA Damper', 'continuous': True},
            'stuck_damper': {'name': 'Stuck OA Damper', 'continuous': True}
        }
    },
    'cooling_coil': {
        'type': 'Hard', 'label': 'Cooling Coil',
        'faults': {
            'clg_valve_stuck_open': {'name': 'Cooling Valve Stuck Open', 'continuous': False},
            'clg_valve_stuck_closed': {'name': 'Cooling Valve Stuck Closed', 'continuous': False}
        }
    },
    'heating_coil': {
        'type': 'Hard', 'label': 'Heating Coil',
        'faults': {
            'htg_valve_stuck_open': {'name': 'Heating Valve Stuck Open', 'continuous': False},
            'htg_valve_stuck_closed': {'name': 'Heating Valve Stuck Closed', 'continuous': False}
        }
    },
    # --- SOFT FAULTS ---
    'state_of_operation': {
        'type': 'Soft', 'label': 'State of Operation',
        'faults': {
            'no_eco_clg': {'name': 'No Economizer (Cooling)', 'continuous': False},
            'high_htg_limit_tmp': {'name': 'High Heating Limit Temp', 'continuous': True}
        }
    },
    'sat_reset': {
        'type': 'Soft', 'label': 'SAT Reset',
        'faults': {
            'manual_sat_reset': {'name': 'Manual SAT Seasonal Reset', 'continuous': False},
            'fixed_sat': {'name': 'Fixed SAT', 'continuous': True}
        }
    },
    'mode_of_operation': {
        'type': 'Soft', 'label': 'Mode of Operation',
        'faults': {
            'always_on': {'name': 'Always On AHU', 'continuous': False},
            'no_setup': {'name': 'No Setup Mode', 'continuous': False},
            'unocc_clg_sp_too_low': {'name': 'Unocc Cooling SP Too Low', 'continuous': True},
            'unocc_clg_sp_too_high': {'name': 'Unocc Cooling SP Too High', 'continuous': True}
        }
    }
}

TARGET_LABELS = {
    'total_cooling_energy_transfer': 'Cooling Energy [GJ]',
    'total_heating_energy_transfer': 'Heating Energy [GJ]',
    'total_fan_energy_use': 'Fan Energy [GJ]',
    'unmet_occupied_hours': 'Unmet Occupied [hrs]'
}


# ==============================================================================
# 2. Initialization & Caching
# ==============================================================================
@st.cache_resource
def load_models():
    """Loads models once and caches them to keep the app lightning fast."""
    models = {}
    try:
        models['total_cooling_energy_transfer'] = joblib.load(os.path.join(MODEL_DIR, 'xgb_total_cooling_energy_transfer.joblib'))
        models['total_heating_energy_transfer'] = joblib.load(os.path.join(MODEL_DIR, 'xgb_total_heating_energy_transfer.joblib'))
        models['total_fan_energy_use'] = joblib.load(os.path.join(MODEL_DIR, 'xgb_total_fan_energy_use.joblib'))
        models['unmet_occupied_hours'] = joblib.load(os.path.join(MODEL_DIR, 'xgb_unmet_occupied_hours.joblib'))
        return models
    except FileNotFoundError:
        st.error("Model files not found. Please ensure they are in 'models/surrogates/'.")
        return None

models = load_models()

# Initialize session state for active faults
if 'active_faults' not in st.session_state:
    st.session_state.active_faults = {}


# ==============================================================================
# 3. Sidebar UI: Fault Selection & Validation Logic
# ==============================================================================
st.sidebar.title("Fault Injection Settings")
st.sidebar.markdown("Select up to **2 concurrent faults**.")

def handle_fault_toggle(fault_id, category):
    """Callback to enforce max 2 faults and 1 per category."""
    is_active = st.session_state[f"chk_{fault_id}"]
    
    if is_active:
        # Check Max 2 Limit
        if len(st.session_state.active_faults) >= 2:
            st.sidebar.error("Maximum of 2 faults can be selected.")
            st.session_state[f"chk_{fault_id}"] = False
            return
            
        # Check Category Exclusivity
        for active_f, data in st.session_state.active_faults.items():
            if data['category'] == category:
                st.sidebar.error(f"Cannot select multiple faults from '{FAULTS[category]['label']}'.")
                st.session_state[f"chk_{fault_id}"] = False
                return
                
        # Register Fault
        st.session_state.active_faults[fault_id] = {'category': category, 'severity': 1.0}
    else:
        # Remove Fault
        if fault_id in st.session_state.active_faults:
            del st.session_state.active_faults[fault_id]

# Render UI toggles grouped by Hard/Soft
for f_type in ['Hard', 'Soft']:
    st.sidebar.subheader(f"{f_type} Faults")
    for cat_id, cat_data in FAULTS.items():
        if cat_data['type'] == f_type:
            with st.sidebar.expander(cat_data['label'], expanded=False):
                for f_id, f_data in cat_data['faults'].items():
                    # Default state initialization
                    if f"chk_{f_id}" not in st.session_state:
                        st.session_state[f"chk_{f_id}"] = False
                    
                    # Render Checkbox Button
                    st.checkbox(
                        f_data['name'], 
                        key=f"chk_{f_id}", 
                        on_change=handle_fault_toggle, 
                        args=(f_id, cat_id)
                    )
                    
                    # Render Slider if Continuous and Active
                    if st.session_state[f"chk_{f_id}"] and f_data['continuous']:
                        st.session_state.active_faults[f_id]['severity'] = st.slider(
                            f"Severity ({f_data['name']})", 
                            min_value=0.01, max_value=1.00, value=0.50, step=0.01,
                            key=f"sld_{f_id}"
                        )


# ==============================================================================
# 4. Main Dashboard & Inference Engine
# ==============================================================================
st.title("FM Surrogate Diagnostics Dashboard")

if not models:
    st.stop()

def create_feature_vector(fault_dict):
    """Converts the active fault dictionary into a 14-column pandas dataframe."""
    row = {col: 0.0 for col in FEATURE_COLS}
    for f_id, data in fault_dict.items():
        row[f_id] = data['severity']
    return pd.DataFrame([row])

def predict_all(vector):
    """Runs inference across all 4 models."""
    return {
        'total_cooling_energy_transfer': models['total_cooling_energy_transfer'].predict(vector)[0],
        'total_heating_energy_transfer': models['total_heating_energy_transfer'].predict(vector)[0],
        'total_fan_energy_use': models['total_fan_energy_use'].predict(vector)[0],
        'unmet_occupied_hours': max(0, models['unmet_occupied_hours'].predict(vector)[0]) # Prevent negative hours
    }

# Calculate Scenarios
base_vector = create_feature_vector({})
base_preds = predict_all(base_vector)

if len(st.session_state.active_faults) == 0:
    st.info("👈 Select a fault from the sidebar to view impact analysis.")
else:
    active_keys = list(st.session_state.active_faults.keys())
    active_vector = create_feature_vector(st.session_state.active_faults)
    current_preds = predict_all(active_vector)
    
    # --------------------------------------------------------------------------
    # Generate Plotly Visualizations
    # --------------------------------------------------------------------------
    col1, col2 = st.columns(2)
    plot_cols = [col1, col2, col1, col2]
    
    for idx, (target, label) in enumerate(TARGET_LABELS.items()):
        with plot_cols[idx]:
            fig = go.Figure()
            
            # 1. Baseline Bar
            fig.add_trace(go.Bar(
                name='Baseline', x=['Scenario'], y=[base_preds[target]],
                marker_color='#95A5A6', text=f"{base_preds[target]:.1f}", textposition='auto'
            ))
            
            # 2. Dual-Fault Correction Scenarios (If applicable)
            if len(active_keys) == 2:
                f1_id, f2_id = active_keys[0], active_keys[1]
                
                # Predict if ONLY Fault 1 is fixed (so Fault 2 remains active)
                f2_only_dict = {f2_id: st.session_state.active_faults[f2_id]}
                f2_only_preds = predict_all(create_feature_vector(f2_only_dict))
                
                # Predict if ONLY Fault 2 is fixed (so Fault 1 remains active)
                f1_only_dict = {f1_id: st.session_state.active_faults[f1_id]}
                f1_only_preds = predict_all(create_feature_vector(f1_only_dict))
                
                fig.add_trace(go.Bar(
                    name=f'If {f1_id} Fixed', x=['Scenario'], y=[f2_only_preds[target]],
                    marker_color='#F39C12', text=f"{f2_only_preds[target]:.1f}", textposition='auto'
                ))
                
                fig.add_trace(go.Bar(
                    name=f'If {f2_id} Fixed', x=['Scenario'], y=[f1_only_preds[target]],
                    marker_color='#F39C12', text=f"{f1_only_preds[target]:.1f}", textposition='auto'
                ))

            # 3. Current Faulty Bar
            fig.add_trace(go.Bar(
                name='Active Fault(s)', x=['Scenario'], y=[current_preds[target]],
                marker_color='#E74C3C', text=f"{current_preds[target]:.1f}", textposition='auto'
            ))
            
            # Formatting
            fig.update_layout(
                title=label, barmode='group',
                margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # ------------------------------------------------------------------
            # Delta / Percent Change Callouts
            # ------------------------------------------------------------------
            base_val = base_preds[target]
            curr_val = current_preds[target]
            
            # Safe percentage calculation
            if base_val > 0:
                pct_change = ((curr_val - base_val) / base_val) * 100
            else:
                pct_change = float('inf') if curr_val > 0 else 0.0
                
            st.metric(
                label=f"Total Penalty: {label}", 
                value=f"{curr_val:.1f}", 
                delta=f"{pct_change:+.1f}% vs Baseline",
                delta_color="inverse" # Red for positive increases (bad in HVAC)
            )
            
            if len(active_keys) == 2:
                # Calculate what happens if we fix ONE fault
                st.caption("Correction Impact (If only one is repaired):")
                
                # Impact if F1 is fixed (difference between current state and F2-only state)
                saving_if_f1_fixed = curr_val - f2_only_preds[target]
                st.write(f"🔧 Fixing **{f1_id}** recovers **{saving_if_f1_fixed:.1f}** unit(s).")
                
                # Impact if F2 is fixed
                saving_if_f2_fixed = curr_val - f1_only_preds[target]
                st.write(f"🔧 Fixing **{f2_id}** recovers **{saving_if_f2_fixed:.1f}** unit(s).")
                
            st.divider()
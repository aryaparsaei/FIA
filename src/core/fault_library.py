"""
fault_library.py
Contains all system-level fault logic functions designed to override baseline G36 sequences 
for the Fault Impact Analysis (FIA) training dataset generation.
"""

def leaky_damper_fault(target_oa, sa_flow, leak_ratio):
    """
    Simulates a leaky mixing box damper fault.
    
    The damper is stuck partially open, allowing uncontrolled outdoor air to bypass
    the intended economizer control. The leak_ratio represents how much of the
    maximum OA flow is always drawn in, regardless of control logic.
    """
    # Calculate leakage flow
    leak_flow = (leak_ratio) * sa_flow
    
    # The actual OA is the maximum of the control target and the leak flow
    # This ensures the leak is always present
    faulty_oa = max(target_oa, leak_flow)
    
    # Clamp to supply air flow (physical limit)
    faulty_oa = min(faulty_oa, sa_flow)
    
    return faulty_oa

def stuck_damper_fault(sa_flow, stuck_ratio):
    """
    Simulates a stuck mixing box damper fault.
    
    The damper is stuck at a fixed position, allowing a constant percentage of
    outdoor air regardless of economizer control logic.
    """
    # Calculate stuck flow
    stuck_flow = (stuck_ratio) * sa_flow
    
    # The actual OA is the stuck flow, ignoring control logic
    faulty_oa = stuck_flow
    
    # Clamp to supply air flow (physical limit)
    faulty_oa = min(faulty_oa, sa_flow)
    
    return faulty_oa

def stuck_coil_fault(mat, coil_type, status="open"):
    """
    Calculates an extreme SAT setpoint to force a coil valve to 100% or 0%.
    
    Args:
        mat (float): Mixed Air Temperature (C)
        coil_type (str): "cooling" or "heating"
        status (str): "open" (stuck at 100%) or "closed" (stuck at 0%)
    """
    # Offset value to ensure controller saturation
    offset = 30.0

    # 1. Validate status input explicitly
    if status not in ["open", "closed"]:
        print(f"ERROR: Invalid status '{status}' passed to stuck_coil_fault. Expected 'open' or 'closed'.")
        return mat # Safe fallback: return unmodified MAT to avoid extreme un-faulted control behaviors
    
    # 2. Execute validated fault logic
    if coil_type == "cooling":
        if status == "open":
            return mat - offset  # Forces cooling valve full open
        elif status == "closed":
            return mat + offset  # Forces cooling valve tight closed
            
    elif coil_type == "heating":
        if status == "open":
            return mat + offset  # Forces heating valve full open
        elif status == "closed":
            return mat - offset  # Forces heating valve tight closed
    
    return mat # Fallback: No change

def no_eco_clg_fault(oat, rat, sat_sp, sa_flow, min_oa, max_oa, prev_oa):
    """
    Advanced Economizer Logic
    Region 1: OAT < -10C -> Locked to Minimum OA (Heating/Protection Mode)
    Region 2: -10C < OAT < SAT_sp -> Modulate OA to maintain SAT_sp
    Region 3 (Not Implemented in this Fault): SAT_sp < OAT < RAT -> Maximize OA (Free Cooling Mode)
    Region 4: OAT > RAT -> Return to Minimum OA (High Limit Shutoff)
    """
    target_oa = min_oa  # Default to minimum OA
    # Region 1: Very Cold OAT (Freeze protection / Minimum Ventilation) &
    # Region 4: High Limit Shutoff (OAT is too hot)
    if oat < -10.0 or oat > sat_sp:
        target_oa = min_oa

    # Region 2: Modulating Range (-10C < OAT < SAT_sp)
    # We calculate the fraction needed to hit SAT_sp without mechanical cooling.
    elif -10.0 <= oat <= sat_sp:
        # Avoid division by zero if OAT equals RAT (though Region 4 handles this)
        if abs(oat - rat) < 0.1:
            target_oa = min_oa
        else:    
            # Calculate theoretical fraction (X)
            oa_fraction = (sat_sp - rat) / (oat - rat)
            # Clamp the fraction between 0 and 1
            oa_fraction = max(0.0, min(1.0, oa_fraction))
            # Calculate target mass flow
            target_flow = oa_fraction * sa_flow
            # Ensure we never go below the required Minimum OA for ventilation
            target_oa = max(min_oa, target_flow)

    # --- FINAL PHYSICAL CLAMPING ---
    # 1. Never go below ventilation minimum
    # 2. Never exceed the hardware design limit (intake louver size)

def no_eco_clg_fault_2(oat, mat, sat_sp, sa_flow, min_oa, max_oa, prev_oa):
    """
    Advanced Economizer Logic
    Region 1: OAT < -10C -> Locked to Minimum OA (Heating/Protection Mode)
    Region 2: -10C < OAT < SAT_sp -> Modulate OA to maintain SAT_sp
    Region 3 (Not Implemented in this Fault): SAT_sp < OAT < RAT -> Maximize OA (Free Cooling Mode)
    Region 4: OAT > RAT -> Return to Minimum OA (High Limit Shutoff)
    """
    target_oa = min_oa  # Default to minimum OA
    # Region 1: Very Cold OAT (Freeze protection / Minimum Ventilation) &
    # Region 4: High Limit Shutoff (OAT is too hot)
    if oat < -10.0 or oat > sat_sp:
        target_oa = min_oa

    # Region 2: Modulating Range (-10C < OAT < SAT_sp)
    # We calculate the fraction needed to hit SAT_sp without mechanical cooling.
    elif -10.0 <= oat <= sat_sp:
        deadband = 0.1  # C, to prevent rapid cycling around the setpoint
        step_size = 0.2  # m3/s per timestep
        # Avoid division by zero if OAT equals RAT (though Region 4 handles this)
        if mat < (sat_sp - deadband): # Heating Demand
            target_oa = prev_oa - step_size  # Step DOWN the outdoor air to use more warm return air
        elif mat > (sat_sp + deadband): # Cooling Demand
            target_oa = prev_oa + step_size  # Step UP the outdoor air for more free cooling
        else:
            target_oa = prev_oa  # Hold if within deadband

    # --- FINAL PHYSICAL CLAMPING ---
    # 1. Never go below ventilation minimum
    # 2. Never exceed the hardware design limit (intake louver size)
    # 3. Never exceed the current total air being moved by the fan
    target_oa = max(min_oa, min(target_oa, max_oa, sa_flow))
    
    return target_oa

def high_htg_limit_fault(severity):
    """
    Fault Scenario: Outdoor air temperature heating limit is configured too high.
    
    Continuous Severity Mapping:
    - severity == 0.0 -> Baseline freeze protection limit (-10.0 °C)
    - severity == 1.0 -> Restrictive / High freeze protection limit (+5.0 °C)
    - severity in (0, 1) -> Linear interpolation between -10.0 °C and +5.0 °C
    """
    # Linear continuous mapping: T = -10.0 + severity * (5.0 - (-10.0))
    min_temp = -10.0
    max_temp = 5.0
    htg_limit_temp = min_temp + severity * (max_temp - min_temp)
    # Pass the modified minimum into your the economizer logic
    return htg_limit_temp 

def sat_sp_reset_fault(month, reset_type = "fixed_sat", severity = 1.0):
    """
    Fault Scenario: Supply Air Temperature (SAT) setpoint is fixed or manually reset.
    month (int): Current month (1-12)
    reset_type (str): Type of SAT reset fault ("manual_reset", "fixed_sat")
    """
    sat_sp = 18 # Default to 18C if month is invalid
    
    # Apply fault logic based on reset_type
    if reset_type == "fixed_sat":
        if severity <= 0.5:
            sat_sp = 15 # Fixed SAT setpoint regardless of conditions
        elif severity <= 1.0:
            sat_sp = 12 # More restrictive fixed SAT setpoint
        return sat_sp
    elif reset_type == "manual_reset":
        if (month >= 10 or month <= 4): 
            sat_sp = 18 # Winter months (Oct-Apr)
        else:
            sat_sp = 12 # Summer months (May-Sep)
        return sat_sp
    else:
        print(f"ERROR: Invalid reset_type '{reset_type}' passed to sat_sp_fault.")
        return sat_sp # Safe fallback

def fixed_sat_sp_fault(severity):
    """
    Fault Scenario: Supply Air Temperature (SAT) setpoint is overridden with a fixed constant value.
    
    Continuous Severity Mapping:
    - severity == 0.0 -> Mild fixed SAT setpoint (15.0 °C)
    - severity == 1.0 -> Aggressive fixed SAT setpoint (12.0 °C)
    - severity in (0, 1) -> Linear interpolation between 15.0 °C and 12.0 °C
    """
    max_sat = 15.0
    min_sat = 12.0
    
    # Linear continuous mapping: sat_sp = 15.0 - severity * (15.0 - 12.0)
    sat_sp = max_sat - severity * (max_sat - min_sat)
    
    return sat_sp

def manual_sat_reset_fault(month, severity=1.0):
    """
    Fault Scenario: Automatic Trim-and-Respond SAT reset is disabled and replaced 
    with manual seasonal setpoints.
    
    Discrete Seasonal Mapping:
    - Heating Season (Oct - Apr): 18.0 °C
    - Cooling Season (May - Sep): 12.0 °C
    """
    # Winter months (October through April)
    if month >= 10 or month <= 4:
        sat_sp = 18.0
    # Summer months (May through September)
    else:
        sat_sp = 12.0
        
    return sat_sp

def no_setup_fault(severity, baseline_sp=32.0):
    """
    Models a logic deletion fault where the unoccupied night-setup cooling override 
    is disabled.
    
    Discrete Severity Mapping:
    - severity < 0.5: Baseline behavior (Setup override active at baseline_sp, default 32.0 °C)
    - severity >= 0.5: Fault active (Setup setpoint overridden to 99.0 °C to prevent activation)
    
    Returns:
        setup_sp (float): The modified setup setpoint in °C
    """
    if severity >= 0.5:
        # FAULT ACTIVE: Pass an impossibly high setpoint (99.0 °C)
        # Guarantees max_zone_temp > setup_sp evaluates to False, disabling setup mode.
        setup_sp = 99.0
    else:
        # Baseline / Fault-Free
        setup_sp = baseline_sp

    return setup_sp

def setup_sp_fault(fault_type, severity, baseline_sp=32.0):
    """
    Calculates the overridden unoccupied cooling setup setpoint based on the fault direction and severity.
    Parameters:
        fault_type (str): "too_high" or "too_low"
        severity (float): Continuous value in range [0.0, 1.0]
        baseline_sp (float): Baseline unoccupied cooling setpoint (default 32.0 °C)
    Returns:
        setup_sp (float): The modified unoccupied setup setpoint in °C
    """
    if fault_type == "too_high":
        # Severity 0.0 -> 32.0 °C (Baseline)
        # Severity 1.0 -> 36.0 °C (Loose / Delayed setup cooling)
        max_sp = 36.0
        setup_sp = baseline_sp + severity * (max_sp - baseline_sp)
        
    elif fault_type == "too_low":
        # Severity 0.0 -> 32.0 °C (Baseline)
        # Severity 1.0 -> 24.0 °C (Aggressive / Over-cooling during unoccupied hours)
        min_sp = 24.0
        setup_sp = baseline_sp - severity * (baseline_sp - min_sp)
        
    else:
        # Fallback to baseline if an invalid string is passed
        setup_sp = baseline_sp
        
    return setup_sp
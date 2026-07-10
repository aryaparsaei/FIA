"""
fault_library.py
Contains all system-level fault logic functions designed to override baseline G36 sequences 
for the Fault Impact Analysis (FIA) training dataset generation.
"""

from src.g36_sequences import economizer_flow_2, mode_of_operation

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
    # 2. Never exceed the hardware design limit (intake louver size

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

def high_htg_limit_temp_fault(oat, rat, mat, sat_sp, sa_flow, min_oa, max_oa, prev_oa, severity):
    """
    Fault Scenario: freeze protection outdoor air temperature limit is configured too high.
    severity (float): the higher the severity, the more restrictive the freeze protection becomes.
    """
    # Overwrite the frz_protect_temp based on the severity percentage 
    if severity < 0.25:
        frz_protect_temp = -10.0
    elif severity < 0.50:
        frz_protect_temp = -5.0
    elif severity < 0.75:
        frz_protect_temp = 0.0
    elif severity <= 1.0:
        frz_protect_temp = 5.0
    # Pass the modified minimum into your standard, healthy economizer logic
    return economizer_flow_2(frz_protect_temp, oat, rat, mat, sat_sp, sa_flow, min_oa, max_oa, prev_oa)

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

def always_on_fault():
    """
    Fault Scenario: AHU is always on, ignoring time schedules and setup violations.
    """
    ahu_on = 1.0 # Always on
    return ahu_on

def setup_sp_fault(hour, day, wk_start, wk_end, wn_start, wn_end, zone_temperatures, severity):
    """
    Models a configuration or sensor-drift fault affecting the unoccupied setup setpoint.
    
    Severity Mapping:
    - severity == 0.0: Baseline (setup_sp = 27.0 C)
    - severity == 0.5: Aggressive / Low threshold (setup_sp = 25.0 C)
    - severity == 1.0: Loose / High threshold (setup_sp = 30.0 C)
    """
    # 1. Map severity to the corresponding setup setpoint
    if severity == 0.0:
        setup_sp = 27.0
    elif severity == 0.5:
        setup_sp = 25.0
    elif severity == 1.0:
        setup_sp = 30.0
    else:
        # Interpolate dynamically if severity is passed as a continuous range [0, 1]
        # Maps 0.0 -> 27.0, 0.5 -> 25.0, 1.0 -> 30.0 using a piecewise definition
        if severity < 0.5:
            # Scale between 27.0 and 25.0
            setup_sp = 27.0 - (severity / 0.5) * 2.0
        else:
            # Scale between 25.0 and 30.0
            setup_sp = 25.0 + ((severity - 0.5) / 0.5) * 5.0

    # 2. Re-use the core logic with the overridden setpoint
    return mode_of_operation(hour=hour, day=day, wk_start=wk_start, wk_end=wk_end, wn_start=wn_start, wn_end=wn_end, setup_sp=setup_sp, zone_temperatures=zone_temperatures)

def no_setup_fault(hour, day, wk_start, wk_end, wn_start, wn_end, zone_temperatures, severity):
    """
    Models a logic deletion fault where the unoccupied night-setup cooling override 
    is disabled. The system strictly obeys the time schedule.
    
    Severity Mapping:
    - severity == 0.0: Baseline behavior (Setup override is active at 27.0 C)
    - severity == 1.0: Fault active (Setup override is completely disabled)
    """
    if severity >= 0.5:
        # FAULT ACTIVE: Pass an impossibly high setup setpoint (e.g., 99 C).
        # This guarantees max_zone_temp > setup_sp will always evaluate to False,
        # effectively neutralizing the override block without breaking the function structure.
        target_setup_sp = 99.0
    else:
        # Baseline
        target_setup_sp = 27.0

    # Re-use the core logic with the overridden setpoint
    return mode_of_operation(
        hour=hour, 
        day=day, 
        wk_start=wk_start, 
        wk_end=wk_end, 
        wn_start=wn_start, 
        wn_end=wn_end, 
        setup_sp=target_setup_sp, 
        zone_temperatures=zone_temperatures
    )


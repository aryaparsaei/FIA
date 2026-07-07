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
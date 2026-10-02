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

def no_eco_clg_fault(htg_lockout, oat, mat, sat_sp, sa_flow, min_oa, max_oa, prev_oa):
    """
    Fault Scenario: Economizer damper fails to open during integrated free cooling with mechanical cooling.
    When OAT > sat_sp, damper closes to minimum outdoor air instead of remaining open up to RAT.
    
    Region 1: OAT < htg_lockout -> Locked to Minimum OA (Heating Lockout Mode)
    Region 2: htg_lockout <= OAT < SAT_sp -> Modulate OA to maintain SAT_sp
    Region 3 (Faulted): SAT_sp <= OAT <= RAT -> Returns to Minimum OA (Missing economizer with mechanical cooling)
    Region 4: OAT > RAT -> Return to Minimum OA (High Limit Shutoff)
    """
    target_oa = min_oa  # Default to minimum OA
    if oat < htg_lockout or oat > sat_sp:
        target_oa = min_oa
    elif htg_lockout <= oat <= sat_sp:
        deadband = 0.1  # C, to prevent rapid cycling around the setpoint
        step_size = 0.2  # m3/s per timestep
        if mat < (sat_sp - deadband):  # Heating Demand
            target_oa = prev_oa - step_size  # Step DOWN outdoor air to use warmer return air
        elif mat > (sat_sp + deadband):  # Cooling Demand
            target_oa = prev_oa + step_size  # Step UP outdoor air for more free cooling
        else:
            target_oa = prev_oa  # Hold if within deadband

    target_oa = max(min_oa, min(target_oa, max_oa, sa_flow))
    return target_oa


def no_eco_clg_fault_2(htg_lockout, oat, mat, sat_sp, sa_flow, min_oa, max_oa, prev_oa):
    """Alias for no_eco_clg_fault for backward compatibility."""
    return no_eco_clg_fault(htg_lockout, oat, mat, sat_sp, sa_flow, min_oa, max_oa, prev_oa)

def high_htg_limit_fault(severity, min_temp=-25.0, max_temp=5.0):
    """
    Fault Scenario: Outdoor air temperature heating lockout limit is configured too high.
    
    Continuous Severity Mapping:
    - severity == 0.0 -> Baseline heating lockout limit (-25.0 °C)
    - severity == 1.0 -> Restrictive / High heating lockout limit (+5.0 °C)
    - severity in (0, 1) -> Linear interpolation between -25.0 °C and +5.0 °C
    """
    htg_limit_temp = min_temp + severity * (max_temp - min_temp)
    return htg_limit_temp 

def sat_sp_reset_fault(month, reset_type="fixed_sat", severity=1.0):
    """
    Fault Scenario: Supply Air Temperature (SAT) setpoint is fixed or manually reset.
    month (int): Current month (1-12)
    reset_type (str): Type of SAT reset fault ("manual_reset", "fixed_sat")
    """
    sat_sp = 18.0  # Default to 18C if month is invalid
    
    if reset_type == "fixed_sat":
        if severity <= 0.5:
            sat_sp = 15.0  # Fixed SAT setpoint
        elif severity <= 1.0:
            sat_sp = 12.0  # More restrictive fixed SAT setpoint
        return sat_sp
    elif reset_type == "manual_reset":
        if (month >= 10 or month <= 4): 
            sat_sp = 18.0  # Winter months (Oct-Apr)
        else:
            sat_sp = 12.0  # Summer months (May-Sep)
        return sat_sp
    else:
        print(f"ERROR: Invalid reset_type '{reset_type}' passed to sat_sp_fault.")
        return sat_sp  # Safe fallback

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
    if month >= 10 or month <= 4:
        sat_sp = 18.0
    else:
        sat_sp = 12.0
    return sat_sp

def no_setup_fault(severity, baseline_sp=27.0):
    """
    Models a logic deletion fault where the unoccupied night-setup cooling override 
    is disabled.
    
    Discrete Severity Mapping:
    - severity < 0.5: Baseline behavior (Setup override active at baseline_sp, default 27.0 °C)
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

def setup_sp_fault(fault_type, severity, baseline_sp=27.0):
    """
    Calculates the overridden unoccupied cooling setup setpoint based on the fault direction and severity.
    Parameters:
        fault_type (str): "too_high" or "too_low"
        severity (float): Continuous value in range [0.0, 1.0]
        baseline_sp (float): Baseline unoccupied cooling setpoint (default 27.0 °C)
    Returns:
        setup_sp (float): The modified unoccupied setup setpoint in °C
    """
    if fault_type == "too_high":
        # Severity 0.0 -> 27.0 °C (Baseline)
        # Severity 1.0 -> 32.0 °C (Loose / Delayed setup cooling)
        max_sp = 32.0
        setup_sp = baseline_sp + severity * (max_sp - baseline_sp)
        
    elif fault_type == "too_low":
        # Severity 0.0 -> 27.0 °C (Baseline)
        # Severity 1.0 -> 22.0 °C (Aggressive / Over-cooling during unoccupied hours)
        min_sp = 22.0
        setup_sp = baseline_sp - severity * (baseline_sp - min_sp)
        
    else:
        setup_sp = baseline_sp
        
    return setup_sp


################################# Zone Level Faults #################################

def stuck_vav_damper_fault(zone_name, max_flow, stuck_ratio, faulty_zone=None, current_flow=None):
    """
    Simulates a stuck VAV terminal damper for a specific zone.
    
    The damper is stuck at a fixed position regardless of zone cooling demand,
    delivering a fixed airflow rate (fraction of maximum design flow).
    
    Args:
        zone_name (str): Name of the zone being evaluated (e.g., 'NORTH', 'CORE').
        max_flow (float): Maximum design air flow rate for the zone (m3/s or kg/s).
        stuck_ratio (float): Fixed position fraction [0.0 to 1.0].
        faulty_zone (str, optional): Target faulty zone. If provided and zone_name != faulty_zone,
                                    returns current_flow (or max_flow if current_flow is None).
        current_flow (float, optional): Baseline healthy flow rate to return if not the faulty zone.
        
    Returns:
        float: Overridden faulty air flow rate for the zone.
    """
    if faulty_zone is not None and zone_name.strip().upper() != faulty_zone.strip().upper():
        return current_flow if current_flow is not None else max_flow

    # Calculate fixed stuck airflow
    stuck_flow = stuck_ratio * max_flow
    
    # Clamp within physical limits [0, max_flow]
    return max(0.0, min(stuck_flow, max_flow))


def leaky_vav_damper_fault(zone_name, target_flow, max_flow, leak_ratio, faulty_zone=None):
    """
    Simulates a leaky VAV terminal damper for a specific zone.
    
    The damper fails to close completely to its minimum position, allowing
    uncontrolled supply airflow to leak into the zone when demand is low.
    
    Args:
        zone_name (str): Name of the zone being evaluated.
        target_flow (float): Commanded healthy supply air flow rate (m3/s or kg/s).
        max_flow (float): Maximum design air flow rate for the zone (m3/s or kg/s).
        leak_ratio (float): Minimum leakage fraction of design maximum airflow [0.0 to 1.0].
        faulty_zone (str, optional): Target faulty zone. If provided and zone_name != faulty_zone,
                                    returns target_flow unmodified.
                                    
    Returns:
        float: Overridden air flow rate with damper leakage applied.
    """
    if faulty_zone is not None and zone_name.strip().upper() != faulty_zone.strip().upper():
        return target_flow

    # Calculate leakage bypass flow
    leak_flow = leak_ratio * max_flow
    
    # Actual flow cannot fall below the leakage flow
    faulty_flow = max(target_flow, leak_flow)
    
    # Clamp within physical limits
    return min(faulty_flow, max_flow)


def stuck_radiant_panel_fault(zone_name, zone_temp, status="open", faulty_zone=None, baseline_hsp=21.0, offset=30.0):
    """
    Simulates a stuck open (100% heating) or stuck closed (0% heating) radiant panel / baseboard heater
    by calculating an extreme heating setpoint relative to the zone mean air temperature.
    
    Args:
        zone_name (str): Name of the zone being evaluated.
        zone_temp (float): Current zone mean air temperature (°C).
        status (str): "open" (stuck at 100% heating capacity) or "closed" (stuck at 0% heating).
        faulty_zone (str, optional): Target faulty zone. If provided and zone_name != faulty_zone,
                                    returns baseline_hsp unmodified.
        baseline_hsp (float): Baseline healthy zone heating setpoint (°C).
        offset (float): Offset in °C to guarantee controller saturation (default 30.0 °C).
        
    Returns:
        float: Overridden heating setpoint to actuate on thermostat_h_<zone>.
    """
    if faulty_zone is not None and zone_name.strip().upper() != faulty_zone.strip().upper():
        return baseline_hsp

    if status not in ["open", "closed"]:
        print(f"ERROR: Invalid status '{status}' passed to stuck_radiant_panel_fault for zone {zone_name}. Expected 'open' or 'closed'.")
        return baseline_hsp

    if status == "open":
        # Forces heating controller to 100% capacity continuous heating
        return zone_temp + offset
    elif status == "closed":
        # Forces heating controller to 0% capacity (never activates)
        return zone_temp - offset


def stuck_open_radiant_fault(zone_name, zone_temp, faulty_zone=None, baseline_hsp=21.0, offset=30.0):
    """Convenience alias to force a zone radiant panel / baseboard heater full open (100%)."""
    return stuck_radiant_panel_fault(
        zone_name=zone_name,
        zone_temp=zone_temp,
        status="open",
        faulty_zone=faulty_zone,
        baseline_hsp=baseline_hsp,
        offset=offset
    )


def stuck_closed_radiant_fault(zone_name, zone_temp, faulty_zone=None, baseline_hsp=21.0, offset=30.0):
    """Convenience alias to force a zone radiant panel / baseboard heater tight closed (0%)."""
    return stuck_radiant_panel_fault(
        zone_name=zone_name,
        zone_temp=zone_temp,
        status="closed",
        faulty_zone=faulty_zone,
        baseline_hsp=baseline_hsp,
        offset=offset
    )
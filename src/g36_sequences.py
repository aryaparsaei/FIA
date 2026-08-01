# funtions for baseline logic
"""
g36_sequences.py
Contains all fault-free baseline control logic adhering to ASHRAE Guideline 36.
"""

import numpy as np

def get_cooling_requests(allZones,tIn, tInSp_c ):
    room_requests = np.zeros(len(allZones))
    for i in range(len(allZones)):
        if tIn[i] > tInSp_c[i] + 3:
            room_requests[i] += 3
        elif tIn[i] > tInSp_c[i] + 2:
            room_requests[i] += 2
        elif tIn[i] > tInSp_c[i] + 1:
            room_requests[i] += 1
    return room_requests

def get_heating_requests(allZones,tIn, tInSp_h):
    room_requests = np.zeros(len(allZones))
    for i in range(len(allZones)):
        if tIn[i] < tInSp_h[i] - 3:
            room_requests[i] += 3
        elif tIn[i] < tInSp_h[i] - 2:
            room_requests[i] += 2
        elif tIn[i] < tInSp_h[i] - 1:
            room_requests[i] += 1
    return room_requests

def airflow_requests(allZones, vav_positions):
    room_requests = np.zeros(len(allZones))
    for i in range(len(allZones)):
        if vav_positions[i] > 0.95:
            room_requests[i] += 1
    return room_requests

def SAT_reset_trim_respond(current_sp, requests):
    # ASHRAE G36 T&R parameters
    SAT_MAX = 18.0   # C
    SAT_MIN = 12.0   # C
    TRIM = 0.05       # C (Increase SAT when no requests)
    RESPOND = -0.15   # C (Decrease SAT per request)
    MAX_STEP = -0.2  # C (Maximum jump per interval)
    IGNORED = 0      # Ignored requests

    if requests > IGNORED:
        change = (requests-IGNORED) * RESPOND
        # Ensure we don't exceed the maximum step size
        change = max(change, MAX_STEP)
    else:
         change = TRIM
    
    # Calculate and clamp to hardware limits
    return max(SAT_MIN, min(SAT_MAX, current_sp + change))

def economizer_flow_2(frz_protect_temp, oat, rat, mat, sat_sp, sa_flow, min_oa, max_oa, prev_oa):
    """
    Advanced Economizer Logic
    Region 1: OAT < frz_protect_temp -> Locked to Minimum OA (Heating/Protection Mode)
    Region 2: frz_protect_temp < OAT < SAT_sp -> Modulate OA to maintain SAT_sp
    Region 3: SAT_sp < OAT < RAT -> Maximize OA (Free Cooling Mode)
    Region 4: OAT > RAT -> Return to Minimum OA (High Limit Shutoff)
    """
    target_oa = min_oa  # Default to minimum OA
    # Region 1: Very Cold OAT (Freeze protection / Minimum Ventilation) &
    # Region 4: High Limit Shutoff (OAT is too hot)
    if oat < frz_protect_temp or oat > rat:
        target_oa = min_oa

    # Region 2: Modulating Range (frz_protect_temp < OAT < SAT_sp)
    # We calculate the fraction needed to hit SAT_sp without mechanical cooling.
    elif frz_protect_temp <= oat < sat_sp:
        deadband = 0.1  # C, to prevent rapid cycling around the setpoint
        step_size = 0.1  # m3/s per timestep
        # Avoid division by zero if OAT equals RAT (though Region 4 handles this)
        if mat < (sat_sp - deadband): # Heating Demand
            target_oa = prev_oa - step_size  # Step DOWN the outdoor air to use more warm return air
        elif mat > (sat_sp + deadband): # Cooling Demand
            target_oa = prev_oa + step_size  # Step UP the outdoor air for more free cooling
        else:
            target_oa = prev_oa  # Hold if within deadband
    
    # Region 3: The "Sweet Spot" (OAT is cooler than RAT but warmer than SAT_sp)
    # We want 100% OA because even at max flow, we still need mechanical cooling.
    elif sat_sp <= oat <= rat:
        target_oa = max_oa

    # --- FINAL PHYSICAL CLAMPING ---
    # 1. Never go below ventilation minimum
    # 2. Never exceed the hardware design limit (intake louver size)
    # 3. Never exceed the current total air being moved by the fan
    target_oa = max(min_oa, min(target_oa, max_oa, sa_flow))
    
    return target_oa

def mode_of_operation(hour, day, wk_start, wk_end, wn_start, wn_end, setup_sp, zone_temperatures):
    """
    Determines the AHU operational state based on time schedules
    and night-setup temperature threshold violations.
    day: 1=Sunday, 2=Monday... 7=Saturday
    zone_temperatures: List of floats representing current zone temperatures
    """
    is_weekend = True if (day == 1 or day == 7) else False
    ahu_on_scheduled = 0.0

    # 1. Evaluate Time Schedule
    if not is_weekend:
        if wk_start <= hour < wk_end:
            ahu_on_scheduled = 1.0
    else:
        if wn_start <= hour < wn_end:
            ahu_on_scheduled = 1.0

    # 2. Evaluate Setup Violation (Unoccupied Cooling Override)
    ahu_on = ahu_on_scheduled
    if ahu_on_scheduled == 0.0 and len(zone_temperatures) > 0:
        max_zone_temp = max(zone_temperatures)
        if max_zone_temp > setup_sp:
            ahu_on = 1.0

    return ahu_on

def mode_of_operation(hour, day, wk_start, wk_end, wn_start, wn_end, setup_sp, zone_temperatures):
    """
    Determines the AHU operational mode based on G36.
    Returns:
        0: Unoccupied mode (AHU off, OA closed)
        1: Occupied mode (AHU on, OA active/economizing)
        2: Warm-up/Cooldown mode (AHU on, OA closed)
        4: Setup mode (AHU on, OA closed)
    """
    is_weekend = True if (day == 1 or day == 7) else False
    mode = 0  # Default to Unoccupied

    # Establish daily schedule boundaries
    start_time = wn_start if is_weekend else wk_start
    end_time = wn_end if is_weekend else wk_end
    
    # Define Warm-up period (2 hours prior to occupancy)
    warmup_duration = 2
    warmup_start = start_time - warmup_duration

    # 1. Evaluate Time Schedule
    if start_time <= hour < end_time:
        mode = 1  # Occupied
    elif warmup_start <= hour < start_time:
        mode = 2  # Warm-up / Cooldown
    else:
        # 2. Evaluate Setup Violation (Unoccupied Cooling Override)
        if len(zone_temperatures) > 0:
            max_zone_temp = max(zone_temperatures)
            if max_zone_temp > setup_sp:
                mode = 4  # Setup (Cooling required during unoccupied hours)

    return mode
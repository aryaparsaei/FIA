# funtions for baseline logic
"""
g36_sequences.py
Contains all fault-free baseline control logic adhering to ASHRAE Guideline 36.
"""

import numpy as np

def get_cooling_requests(allZones, tIn, tInSp_c):
    room_requests = np.zeros(len(allZones))
    for i in range(len(allZones)):
        if tIn[i] > tInSp_c[i] + 1.5:
            room_requests[i] += 3
        elif tIn[i] > tInSp_c[i] + 0.8:
            room_requests[i] += 2
        elif tIn[i] > tInSp_c[i] + 0.3:
            room_requests[i] += 1
    return room_requests

def get_heating_requests(allZones, tIn, tInSp_h):
    room_requests = np.zeros(len(allZones))
    for i in range(len(allZones)):
        if tIn[i] < tInSp_h[i] - 1.5:
            room_requests[i] += 3
        elif tIn[i] < tInSp_h[i] - 0.8:
            room_requests[i] += 2
        elif tIn[i] < tInSp_h[i] - 0.3:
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

def economizer_flow_2(htg_lockout, oat, rat, mat, sat_sp, sa_flow, min_oa, max_oa, prev_oa):
    """
    Advanced Economizer Logic adhering to ASHRAE Guideline 36
    Region 1: OAT < htg_lockout -> Locked to Minimum OA (Heating Lockout Mode)
    Region 2: htg_lockout <= OAT < SAT_sp -> Modulate OA to maintain SAT_sp
    Region 3: SAT_sp <= OAT <= RAT -> Maximize OA (Free Cooling Mode)
    Region 4: OAT > RAT -> Return to Minimum OA (High Limit Shutoff)
    """
    target_oa = min_oa  # Default to minimum OA
    # Region 1: Cold OAT (Heating Lockout / Minimum Ventilation) &
    # Region 4: High Limit Shutoff (OAT is too hot)
    if oat < htg_lockout or oat > rat:
        target_oa = min_oa

    # Region 2: Modulating Range (htg_lockout <= OAT < SAT_sp)
    # We calculate the fraction needed to hit SAT_sp without mechanical cooling.
    elif htg_lockout <= oat < sat_sp:
        deadband = 0.1  # C, to prevent rapid cycling around the setpoint
        step_size = 0.1  # m3/s per timestep
        if mat < (sat_sp - deadband): # Heating Demand
            target_oa = prev_oa - step_size  # Step DOWN outdoor air to use warmer return air
        elif mat > (sat_sp + deadband): # Cooling Demand
            target_oa = prev_oa + step_size  # Step UP outdoor air for more free cooling
        else:
            target_oa = prev_oa  # Hold if within deadband
    
    # Region 3: Free Cooling Mode (OAT cooler than RAT but warmer than SAT_sp)
    # Maximum OA to reduce mechanical cooling load
    elif sat_sp <= oat <= rat:
        target_oa = max_oa

    # --- FINAL PHYSICAL CLAMPING ---
    target_oa = max(min_oa, min(target_oa, max_oa, sa_flow))
    return target_oa

def mode_of_operation(
    hour, day, 
    wk_start, wk_end, wn_start, wn_end, 
    occ_hsp=21.0, occ_csp=24.0, 
    unocc_hsp=18.0, unocc_csp=27.0, 
    zone_temperatures=None,
    current_mode=0
):
    """
    Determines the AHU operational mode based on ASHRAE Guideline 36 Section 5.1.
    Incorporates state latching with deadband hysteresis to prevent short-cycling.
    Returns:
        0: Unoccupied mode (AHU off, OA closed)
        1: Occupied mode (AHU on, OA active/economizing)
        2: Warm-up mode (Pre-occupancy heating, AHU on, OA closed, cooling locked OFF)
        3: Cool-down mode (Pre-occupancy cooling, AHU on, OA closed, heating locked OFF)
        4: Night Setback recovery mode (Unoccupied heating override, AHU off, radiant panels active)
        5: Night Setup recovery mode (Unoccupied cooling override, AHU on, OA closed)
    """
    is_weekend = True if (day == 1 or day == 7) else False
    mode = 0  # Default to Unoccupied

    # Establish daily schedule boundaries
    start_time = wn_start if is_weekend else wk_start
    end_time = wn_end if is_weekend else wk_end
    
    # Define Pre-Occupancy conditioning period (2 hours prior to occupancy)
    warmup_duration = 2
    warmup_start = start_time - warmup_duration

    # 1. Evaluate Time Schedule
    if start_time <= hour < end_time:
        mode = 1  # Occupied
    elif warmup_start <= hour < start_time:
        # Pre-occupancy conditioning with state latching
        if zone_temperatures and len(zone_temperatures) > 0:
            min_temp = min(zone_temperatures)
            max_temp = max(zone_temperatures)
            avg_temp = sum(zone_temperatures) / len(zone_temperatures)

            if current_mode == 2:
                # Mode 2 (Warm-Up) Latch: Remain latched in pre-occupancy warm-up
                # until occupancy starts so target_hsp stays at occ_hsp (21°C)
                # instead of dropping back to unocc_hsp (18°C) and short-cycling.
                mode = 2
            elif current_mode == 3:
                # Mode 3 (Cool-Down) Latch: Remain latched in pre-occupancy cool-down
                # until occupancy starts so target_csp stays at occ_csp (24°C) and the
                # AHU fan does not turn on and off during the 2-hour pre-occupancy window.
                mode = 3
            else:
                # Initial entry triggers
                if avg_temp < occ_hsp or min_temp < (occ_hsp - 0.5):
                    mode = 2  # Warm-Up (Heating required via zone radiant panels)
                elif avg_temp > occ_csp or max_temp > (occ_csp + 0.5):
                    mode = 3  # Cool-Down (Pre-occupancy AHU cooling required)
                else:
                    # Within comfort deadband, coast until occupancy starts
                    mode = 0
        else:
            mode = 2  # Default to Warm-Up
    else:
        # 2. Evaluate Unoccupied Setback / Setup with Deadband Hysteresis Latching
        if zone_temperatures and len(zone_temperatures) > 0:
            min_zone_temp = min(zone_temperatures)
            max_zone_temp = max(zone_temperatures)

            if current_mode == 4:
                # Mode 4 (Night Setback Heating) Latch:
                # Remain active until zones recover to setback target + 2.0 °C deadband
                if min_zone_temp < (unocc_hsp + 2.0):
                    mode = 4
                else:
                    mode = 0  # Setback recovery satisfied
            elif current_mode == 5:
                # Mode 5 (Night Setup Cooling) Latch:
                # Remain active until critical zone cools down to occ_csp (24.0 °C = unocc_csp - 3.0 °C)
                # so building thermal mass is cooled enough to prevent immediate surface-rebound cycling.
                if max_zone_temp > occ_csp:
                    mode = 5
                else:
                    mode = 0  # Setup recovery satisfied
            else:
                # Entry triggers
                if min_zone_temp < unocc_hsp:
                    mode = 4  # Trigger Night Setback Heating Override
                elif max_zone_temp > unocc_csp:
                    mode = 5  # Trigger Night Setup Cooling Override
                else:
                    mode = 0

    return mode

def get_mode_setpoints_and_schedules(
    ahu_mode, 
    occ_hsp=21.0, 
    occ_csp=24.0, 
    unocc_hsp=18.0, 
    unocc_csp=27.0,
    oat=None,
    sat_sp=None,
    htg_lockout_oat=15.0,
    prev_clg_available=1.0,
    lockout_deadband=0.5
):
    """
    Translates ASHRAE Guideline 36 operational mode into system availability schedules,
    central heating setpoint logic, and zone temperature setpoints, incorporating
    Guideline 36 mechanical cooling lockout with hysteresis (deadband 0.5°C) and seasonal heating lockout (when OAT > htg_lockout_oat).
    
    Returns:
        dict: {
            'ahu_sch': float,      # 1.0 (Fan ON) or 0.0 (Fan OFF)
            'htg_sch': float,      # 1.0 (Heating Available) or 0.0 (Heating Locked OFF)
            'clg_sch': float,      # 1.0 (Cooling Available) or 0.0 (Cooling Locked OFF)
            'target_hsp': float,   # Zone heating thermostat setpoint (°C)
            'target_csp': float,   # Zone cooling thermostat setpoint (°C)
            'htg_sat_sp': float,   # Central AHU heating coil SAT setpoint (°C)
            'clg_available': float,# Environmental cooling availability flag
            'htg_available': float # Environmental heating availability flag
        }
    """
    # Base seasonal heating lockout (OAT > 15.0°C)
    htg_available = 0.0 if (oat is not None and oat > htg_lockout_oat) else 1.0

    # Base mechanical cooling lockout with 0.5°C hysteresis deadband:
    # Lock out mechanical cooling when OAT <= (sat_sp - 0.5°C)
    # Re-enable mechanical cooling only when OAT > (sat_sp + 0.5°C)
    if oat is not None and sat_sp is not None:
        if prev_clg_available == 0.0:
            clg_available = 1.0 if oat > (sat_sp + lockout_deadband) else 0.0
        else:
            clg_available = 0.0 if oat <= (sat_sp - lockout_deadband) else 1.0
    else:
        clg_available = 1.0

    sync_sat_sp = sat_sp if sat_sp is not None else 18.0

    if ahu_mode == 1:  # Occupied Mode
        ahu_sch = 1.0
        htg_sch = htg_available
        clg_sch = clg_available
        target_hsp = occ_hsp
        target_csp = occ_csp
        htg_sat_sp = sync_sat_sp

    elif ahu_mode == 2:  # Warm-Up Mode (Pre-Occupancy Heating via Zone Radiant Panels)
        ahu_sch = 0.0  # AHU fan stays OFF; zone radiant baseboards warm up zones to occ_hsp
        htg_sch = 1.0  # Zone radiant heating active during warmup
        clg_sch = 0.0  # Physically lock cooling coil OFF during warmup
        target_hsp = occ_hsp
        target_csp = unocc_csp
        htg_sat_sp = sync_sat_sp

    elif ahu_mode == 3:  # Cool-Down Mode (Pre-Occupancy Cooling via Central AHU)
        ahu_sch = 1.0
        htg_sch = 0.0  # Physically lock heating OFF during cooldown
        clg_sch = clg_available
        target_hsp = unocc_hsp
        target_csp = occ_csp
        htg_sat_sp = sync_sat_sp

    elif ahu_mode == 4:  # Unoccupied Night Setback Heating Override
        ahu_sch = 0.0  # AHU off; radiant baseboards provide setback heating
        htg_sch = 1.0
        clg_sch = 0.0
        target_hsp = unocc_hsp + 2.0
        target_csp = unocc_csp
        htg_sat_sp = sync_sat_sp

    elif ahu_mode == 5:  # Unoccupied Night Setup Cooling Override
        ahu_sch = 1.0  # AHU fan on to provide night setup cooling (with economizer if OAT <= RAT)
        htg_sch = 0.0
        clg_sch = clg_available
        target_hsp = unocc_hsp
        target_csp = occ_csp  # Cool down to occ_csp (24.0°C) before releasing setup mode
        htg_sat_sp = sync_sat_sp

    else:  # Mode 0: Unoccupied
        ahu_sch = 0.0
        htg_sch = htg_available  # Radiant heating available for setback if OAT <= 15°C
        clg_sch = 0.0
        target_hsp = unocc_hsp
        target_csp = unocc_csp
        htg_sat_sp = sync_sat_sp

    return {
        'ahu_sch': ahu_sch,
        'htg_sch': htg_sch,
        'clg_sch': clg_sch,
        'target_hsp': target_hsp,
        'target_csp': target_csp,
        'htg_sat_sp': htg_sat_sp,
        'clg_available': clg_available,
        'htg_available': htg_available
    }
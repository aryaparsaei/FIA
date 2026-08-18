"""
hvac_controller.py
Manages the EnergyPlus API state, variable handles, and callback execution.
"""
import sys
import pandas as pd
sys.path.insert(0, r'C:\EnergyPlusV26-1-0')
from pyenergyplus.api import EnergyPlusAPI

# Import your newly separated logic modules
from src.core.g36_sequences import (
    get_cooling_requests, airflow_requests, SAT_reset_trim_respond, 
    economizer_flow_2, mode_of_operation
)
from src.core.fault_library import (
    leaky_damper_fault, stuck_damper_fault, stuck_coil_fault, 
    no_eco_clg_fault_2, high_htg_limit_fault, sat_sp_reset_fault, 
    fixed_sat_sp_fault, manual_sat_reset_fault, setup_sp_fault, no_setup_fault
)

class HVACController:
    def __init__(self, baseline_config=None, fault_config=None):
        self.api = EnergyPlusAPI()
        self.handles_done = False

        self.last_sat_sp = {"clg_sp": 18, "htg_sp": 12}
        self.last_fan_flow = 0.12
        self.last_oa_flow = 0.12
        self.last_sap = 300
        
        self.baseline_conf = baseline_config if baseline_config else {'sat_reset': False, 'economizer': False, 'fan_flow_reset': False}
        self.active_faults = fault_config if fault_config else {}

        # Derived occupied schedule bounds (default 8 to 20 for 12.0 hours)
        occ_hours = self.baseline_conf.get('occ_hours', 12.0)
        self.wk_start = self.baseline_conf.get('wk_start', 12.0 - occ_hours / 2.0)
        self.wk_end = self.baseline_conf.get('wk_end', 12.0 + occ_hours / 2.0)

        self.zone_names = [
            'NORTHWEST', 'NORTH', 'NORTHEAST', 'WEST', 'CORE', 'EAST', 
            'SOUTHWEST', 'SOUTH', 'SOUTHEAST'
        ]
        self.thrmst_names = { 
            'NORTHWEST': 'NW', 'NORTH': 'N', 'NORTHEAST': 'NE',
            'WEST': 'W', 'CORE': 'C', 'EAST': 'E',
            'SOUTHWEST': 'SW', 'SOUTH': 'S', 'SOUTHEAST': 'SE'
        }

        self.var_handles = {"system": {}, "zones": {name: {} for name in self.zone_names}}
        self.act_handles = {"system": {}, "zones": {name: {} for name in self.zone_names}}

    def get_handles(self, state):
        """Obtains all required handles once simulation is ready."""
        if not self.api.exchange.api_data_fully_ready(state):
            return False
        
        # --- Placeholder for Variables (Reading) ---
        # Example: self.var_handles['oa_temp'] = self.api.exchange.get_variable_handle(...)
        
        # AHU variables (temperatures, flow rate, etc.)
        self.var_handles["system"]["oat"] = self.api.exchange.get_variable_handle(
            state, "Site Outdoor Air Drybulb Temperature", "Environment")
        self.var_handles["system"]["rat"] = self.api.exchange.get_variable_handle(
            state, "System Node Temperature", "AHU1 Return Fan Outlet")
        self.var_handles["system"]["sat"] = self.api.exchange.get_variable_handle(
            state, "System Node Temperature", "AHU1 Supply Fan Outlet")
        self.var_handles["system"]["mat"] = self.api.exchange.get_variable_handle(
            state, "System Node Temperature", "AHU1 Mixed Air Outlet")
        self.var_handles["system"]["sat_sp"] = self.api.exchange.get_variable_handle(
            state, "System Node Setpoint Temperature", "AHU1 Supply Fan Outlet")
        self.var_handles["system"]["sa_flow"] = self.api.exchange.get_variable_handle(
            state, "System Node Standard Density Volume Flow Rate", "AHU1 Supply Fan Outlet")
        self.var_handles["system"]["oa_flow"] = self.api.exchange.get_variable_handle(
            state, "System Node Standard Density Volume Flow Rate", "AHU1 OUTSIDE AIR INLET")
        
        self.var_handles["system"]["rho"] = self.api.exchange.get_variable_handle(
            state, "Site Outdoor Air Density", "Environment")
        self.var_handles["system"]["max_oa"] = self.api.exchange.get_internal_variable_handle(
            state, "Outdoor Air Controller Maximum Mass Flow Rate", "AHU1 OA Controller")
        self.var_handles["system"]["min_oa"] = self.api.exchange.get_internal_variable_handle(
            state, "Outdoor Air Controller Minimum Mass Flow Rate", "AHU1 OA Controller")
        #self.var_handles["system"]["min_sa_flow"] = self.api.exchange.get_internal_variable_handle(
        #    state, "Fan Minimum Mass Flow Rate", "AHU1 Supply Fan")
        self.var_handles["system"]["max_sa_flow"] = self.api.exchange.get_internal_variable_handle(
            state, "Fan Maximum Mass Flow Rate", "AHU1 Supply Fan")

        # AHU actuators (e.g., SAT_SP)
        self.act_handles["system"]["sat_sp"] = self.api.exchange.get_actuator_handle(
            state, "System Node Setpoint", "Temperature Setpoint", "AHU1 Supply Fan Outlet")
        self.act_handles["system"]["sat_sp"] = self.api.exchange.get_actuator_handle(
            state, "System Node Setpoint", "Temperature Setpoint", "AHU1 Supply Path Inlet")
        self.act_handles["system"]["mat_sp"] = self.api.exchange.get_actuator_handle(
            state, "System Node Setpoint", "Temperature Setpoint", "AHU1 Mixed Air Outlet")
        self.act_handles["system"]["sat_sp_h"] = self.api.exchange.get_actuator_handle(
            state, "Schedule:Constant", "Schedule Value", "SAT_SP_h")
        self.act_handles["system"]["sat_sp_c"] = self.api.exchange.get_actuator_handle(
            state, "Schedule:Constant", "Schedule Value", "SAT_SP_c")
        self.act_handles["system"]["min_oa"] = self.api.exchange.get_actuator_handle(
            state, "Schedule:Constant", "Schedule Value", "minOA_Sch")
        self.act_handles["system"]["oa_mass_flo"] = self.api.exchange.get_actuator_handle(
            state, "Outdoor Air Controller", "Air Mass Flow Rate", "AHU1 OA Controller")
        self.act_handles["system"]["fan_flow_sp"] = self.api.exchange.get_actuator_handle(
            state, "Fan", "Fan Air Mass Flow Rate", "AHU1 Supply Fan")
        self.act_handles["system"]["sap_rise"] = self.api.exchange.get_actuator_handle(
            state, "Fan", "Fan Pressure Rise", "AHU1 Supply Fan")


        # Availability Schedules
        self.act_handles["system"]["ahu_sch"] = self.api.exchange.get_actuator_handle(
            state, "Schedule:Constant", "Schedule Value", "AHUSch")
        self.act_handles["system"]["htg_sch"] = self.api.exchange.get_actuator_handle(
            state, "Schedule:Constant", "Schedule Value", "heatingSch")
        self.act_handles["system"]["clg_sch"] = self.api.exchange.get_actuator_handle(
            state, "Schedule:Constant", "Schedule Value", "coolingSch")
        # Internal Gains and Occupancy Actuators
        self.act_handles["system"]["occ_sch"] = self.api.exchange.get_actuator_handle(
            state, "Schedule:Constant", "Schedule Value", "occupancy")
        self.act_handles["system"]["light_sch"] = self.api.exchange.get_actuator_handle(
            state, "Schedule:Constant", "Schedule Value", "lightSch")
        self.act_handles["system"]["plug_sch"] = self.api.exchange.get_actuator_handle(
            state, "Schedule:Constant", "Schedule Value", "plugSch")
        
        ## Zone-Level Handles
        for zone in self.zone_names:
            # Variables (Sensors/States)
            self.var_handles["zones"][zone]["temp"] = self.api.exchange.get_variable_handle(
                state, "Zone Mean Air Temperature", zone)
            self.var_handles["zones"][zone]["tInSp_h"] = self.api.exchange.get_variable_handle(
                state, "Zone Thermostat Heating Setpoint Temperature", zone)
            self.var_handles["zones"][zone]["tInSp_c"] = self.api.exchange.get_variable_handle(
                state, "Zone Thermostat Cooling Setpoint Temperature", zone)
            
            # Actuators (Overriding)
            self.act_handles["zones"][zone]["heat_sp"] = self.api.exchange.get_actuator_handle(
                state, "Schedule:Constant", "Schedule Value", f"thermostat_h_{self.thrmst_names[zone]}")
            self.act_handles["zones"][zone]["cool_sp"] = self.api.exchange.get_actuator_handle(
                state, "Schedule:Constant", "Schedule Value", f"thermostat_c_{self.thrmst_names[zone]}")

        # --- VALIDATION CHECK ---
        error_found = False
        
        # Check System Handles
        for category, h_dict in [("Variables", self.var_handles["system"]), ("Actuators", self.act_handles["system"])]:
            for name, handle in h_dict.items():
                if handle == -1:
                    print(f"ERROR: System {category} handle NOT FOUND: {name}")
                    error_found = True

        # Check Zone Handles
        for zone in self.zone_names:
            for name, handle in self.var_handles["zones"][zone].items():
                if handle == -1:
                    print(f"ERROR: Zone Variable handle NOT FOUND: {zone} -> {name}")
                    error_found = True
            for name, handle in self.act_handles["zones"][zone].items():
                if handle == -1:
                    print(f"ERROR: Zone Actuator handle NOT FOUND: {zone} -> {name}")
                    error_found = True

        # Validation for new handles
        new_handles = ["occ_sch", "light_sch", "plug_sch"]
        for name in new_handles:
            if self.act_handles["system"][name] == -1:
                print(f"ERROR: Internal Gain handle NOT FOUND: {name}")
                error_found = True

        if error_found:
            print("Handle validation failed. Check IDF names and .edd file.")
            self.api.runtime.stop_simulation(state)
            sys.exit(1)
        else:
            print("\nSUCCESS: All handles successfully initialized and validated.")
            self.handles_done = True
        return True
    
    def baseline_control_logic(self, state):
        """Function to house all fault-free sequences."""
        # Implement G36 logic, SAT Reset, etc.
        # This returns a dictionary of target setpoints/positions
        """Executes logic based on baseline_config flags."""
        control_actions = {}

        # --- Time Sensing ---
        hour = self.api.exchange.hour(state)
        day = self.api.exchange.day_of_week(state) # 1=Sunday, 2=Monday... 7=Saturday
        is_weekend = True if (day == 1 or day == 7) else False

        # --- 1. Occupancy Schedule ---
        # Weekdays/Weekends: 8am-6pm (Weekends at 0.5)
        occ_val = 0.0
        if 8 <= hour < 18:
            occ_val = 0.5 if is_weekend else 1.0
        control_actions['occ_sch'] = occ_val

        # --- 2. Lighting and Plugs ---
        # 8am-6pm (Assuming 0 at night)
        gain_val = 1.0 if (8 <= hour < 18) else 0.0
        control_actions['light_sch'] = gain_val
        control_actions['plug_sch'] = gain_val

        # Heating/Cooling availability schedules
        current_month = self.api.exchange.month(state)
        is_heating_season = (current_month >= 10 or current_month <= 4)

        # Allow heating if in season OR warm-up OR any zone is too cold
        any_zone_too_cold = any(self.api.exchange.get_variable_value(state, self.var_handles["zones"][z]["temp"]) < 20.5 for z in self.zone_names)
        heating_on = 1.0 if (is_heating_season or any_zone_too_cold) else 0.0
        cooling_on = 1.0 if (5 <= current_month <= 9) else 0.0
       
        control_actions['htg_sch'] = heating_on
        control_actions['clg_sch'] = cooling_on

        ############################### Mode of Operation ###############################
        # Read current temperatures to check for Setup/Setback violations
        zone_temps = [
            self.api.exchange.get_variable_value(state, self.var_handles["zones"][z]["temp"])
            for z in self.zone_names
            ]
        # Call the standalone function
        ahu_mode = mode_of_operation(
            hour=hour, 
            day=day, 
            wk_start=self.wk_start,
            wk_end=self.wk_end, 
            wn_start=9, 
            wn_end=18, 
            setup_sp=27.0, 
            zone_temperatures=zone_temps
            )
        
        # Map G36 modes to physical AHU fan schedule (1.0 = On, 0.0 = Off)
        # Fan runs during Occupied (1), Warm-up (2), and Setup (4)
        control_actions['ahu_sch'] = 1.0 if ahu_mode > 0 else 0.0
        control_actions['ahu_mode'] = ahu_mode

        # Zone Setpoint Overrides: Establish target setpoints based on operational mode
        target_hsp = 22.0 if (ahu_mode == 1 or ahu_mode == 2) else 18.0  # 18.0°C Night Setback
        target_csp = 23.5 if (ahu_mode == 1 or ahu_mode == 2) else 27.0  # 27.0°C Night Setup

        # Dictionary to store per-zone setpoint overrides
        control_actions['zone_setpoints'] = {}

        for zone in self.zone_names:
            control_actions['zone_setpoints'][zone] = {'htg_sp': target_hsp,'clg_sp': target_csp}

        ############################### SAT_SP Reset ###############################
        # If enabled, calculate it. If disabled, read what the IDF is doing.
        if self.baseline_conf.get('sat_reset', False):
            ## Collect zone data
            tIn = []
            tInSp_c = []
            for zone in self.zone_names:
                temp = self.api.exchange.get_variable_value(state, self.var_handles["zones"][zone]["temp"])
                csp = self.api.exchange.get_variable_value(state, self.var_handles["zones"][zone]["tInSp_c"])
                tIn.append(temp)
                tInSp_c.append(csp)

            ## Calculate new SAT_SP
            mode = 'cooling' if cooling_on == 1 else 'heating' if heating_on == 1 else 'none'

            clg_requests = get_cooling_requests(self.zone_names, tIn, tInSp_c)
            temp_sat_sp = SAT_reset_trim_respond(self.last_sat_sp['clg_sp'], sum(clg_requests))
            new_sat_sp = {"clg_sp": temp_sat_sp, "htg_sp": temp_sat_sp}
            
            # Add to actions dict
            control_actions['sat_sp'] = new_sat_sp
        else:
            # If disabled, trust the IDF, but read it so Economizer can use it
            temp_sat_sp = self.api.exchange.get_variable_value(state, self.var_handles["system"]["sat_sp"])
            new_sat_sp = {"clg_sp": temp_sat_sp, "htg_sp": temp_sat_sp} # Assuming same SP for heating and cooling in this case
            self.last_sat_sp = new_sat_sp # Keep internal state synced

        ############################### Economizer Control ###############################
        # G36 Hard Rule: Outdoor air dampers must remain closed during Warm-up, Setup, and Unoccupied modes
        if ahu_mode != 1:
            control_actions['target_oa'] = 0.0

        elif self.baseline_conf.get('economizer', False): 
            # Only execute normal economizing and minimum ventilation if Mode is 1 (Occupied)
            oat = self.api.exchange.get_variable_value(state, self.var_handles["system"]["oat"])
            rat = self.api.exchange.get_variable_value(state, self.var_handles["system"]["rat"])
            mat = self.api.exchange.get_variable_value(state, self.var_handles["system"]["mat"])
            sa_flow = self.api.exchange.get_variable_value(state, self.var_handles["system"]["sa_flow"])
            rho = self.api.exchange.get_variable_value(state, self.var_handles["system"]["rho"]) # kg/m3
            # Handle autosized vars (avoid div by zero)
            if rho > 0:
                min_oa = self.api.exchange.get_internal_variable_value(state, self.var_handles["system"]["min_oa"]) / rho # m3/s (Fixed minimum OA for ventilation - fixed autosized value)
                max_oa = self.api.exchange.get_internal_variable_value(state, self.var_handles["system"]["max_oa"]) / rho # m3/s (Fixed maximum OA based on design - fixed autosized value)
                counter = self.api.exchange.current_time(state)
                frz_protect_temp = -10.0 # C, hard-coded freeze protection limit
                if mode == 'cooling':
                    #target_oa_vol = economizer_flow(oat, rat, new_sat_sp['clg_sp'], sa_flow, min_oa, max_oa, self.last_oa_flow) # m3/s
                    target_oa_vol = economizer_flow_2(frz_protect_temp, oat, rat, mat, new_sat_sp['clg_sp'], sa_flow, min_oa, max_oa, self.last_oa_flow) # m3/s
                else:
                    #target_oa_vol = economizer_flow(oat, rat, new_sat_sp['htg_sp'], sa_flow, min_oa, max_oa, self.last_oa_flow) # m3/s
                    target_oa_vol = economizer_flow_2(frz_protect_temp, oat, rat, mat, new_sat_sp['htg_sp'], sa_flow, min_oa, max_oa, self.last_oa_flow) # m3/s
                target_oa_mass = target_oa_vol * rho # kg/s

                control_actions['target_oa'] = target_oa_mass
            
            #target_mat_sp = economizer_mat_sp(oat, rat, new_sat_sp)
            #control_actions['mat_sp'] = target_mat_sp
    
        return control_actions


    def fault_library(self, state, baseline_results):
        """Applies faults if they exist in active_faults dictionary."""
        
        fault_results = baseline_results.copy() # Start with baseline and modify as needed
        current_mode = baseline_results.get("ahu_mode", 0)
        
        # 1. OA Damper Leak Fault
        if "leaky_damper" in self.active_faults:
            # The value is the severity (e.g., 0.3 for 30% leak)
            severity = self.active_faults["leaky_damper"]
            actual_sa_flow = self.api.exchange.get_variable_value(state, self.var_handles["system"]["sa_flow"])

            if "target_oa" in baseline_results:
                healthy_oa = baseline_results["target_oa"]
            else:
                # Using IDF baseline logic (reading current state)
                healthy_oa = self.api.exchange.get_variable_value(state, self.var_handles["system"]["oa_flow"])

            # Apply fault logic using the severity directly
            fault_results["target_oa"] = leaky_damper_fault(
                healthy_oa,
                actual_sa_flow,
                severity
            )

        # 2. OA Damper Stuck Fault
        if "stuck_damper" in self.active_faults:
            severity = self.active_faults["stuck_damper"]
            
            actual_sa_flow = self.api.exchange.get_variable_value(state, self.var_handles["system"]["sa_flow"])
            fault_results["target_oa"] = stuck_damper_fault(
                actual_sa_flow,
                severity
            )

        # 3.1 Stuck Cooling Valve Fault
        if "clg_valve_stuck_open" in self.active_faults:
            mat = self.api.exchange.get_variable_value(state, self.var_handles["system"]["mat"])
            # Ensure we have a sat_sp dictionary to write into
            if "sat_sp" not in fault_results:
                fault_results["sat_sp"] = self.last_sat_sp.copy()
            fault_results["sat_sp"]["clg_sp"] = stuck_coil_fault(mat, "cooling", "open")

        if "clg_valve_stuck_closed" in self.active_faults:
            mat = self.api.exchange.get_variable_value(state, self.var_handles["system"]["mat"])
            # Ensure we have a sat_sp dictionary to write into
            if "sat_sp" not in fault_results:
                fault_results["sat_sp"] = self.last_sat_sp.copy()
            fault_results["sat_sp"]["clg_sp"] = stuck_coil_fault(mat, "cooling", "closed")

            
        # 3.2 Stuck Heating Valve Fault
        if "htg_valve_stuck_open" in self.active_faults:
            mat = self.api.exchange.get_variable_value(state, self.var_handles["system"]["mat"])            
            if "sat_sp" not in fault_results:
                fault_results["sat_sp"] = self.last_sat_sp.copy()
            fault_results["sat_sp"]["htg_sp"] = stuck_coil_fault(mat, "heating", "open")
        
        if "htg_valve_stuck_closed" in self.active_faults:
            mat = self.api.exchange.get_variable_value(state, self.var_handles["system"]["mat"])            
            if "sat_sp" not in fault_results:
                fault_results["sat_sp"] = self.last_sat_sp.copy()
            fault_results["sat_sp"]["htg_sp"] = stuck_coil_fault(mat, "heating", "closed")

        # 4.1 State of Operation Fault: No Economizer with Mech Cooling State
        if "no_eco_clg" in self.active_faults:
            # Note: severity 1.0 just flags that the fault is active
            severity = self.active_faults["no_eco_clg"] 
            # Only apply control logic faults during Occupied Mode (current_mode == 1)
            if current_mode == 1:
                # Read current environmental and system variables from handles
                oat = self.api.exchange.get_variable_value(state, self.var_handles["system"]["oat"])
                rat = self.api.exchange.get_variable_value(state, self.var_handles["system"]["rat"])
                mat = self.api.exchange.get_variable_value(state, self.var_handles["system"]["mat"])
                sat_sp = fault_results["sat_sp"]["clg_sp"] 
                sa_flow = self.api.exchange.get_variable_value(state, self.var_handles["system"]["sa_flow"])
                rho = self.api.exchange.get_variable_value(state, self.var_handles["system"]["rho"]) # kg/m3
                
                # Safe local fallback initializations to protect against early warmup timesteps
                min_oa = 0.1
                max_oa = 0.5
        
                # Handle autosized design variable conversions dynamically
                if rho > 0:
                    min_oa = self.api.exchange.get_internal_variable_value(state, self.var_handles["system"]["min_oa"]) / rho # m3/s
                    max_oa = self.api.exchange.get_internal_variable_value(state, self.var_handles["system"]["max_oa"]) / rho # m3/s
                
                    # Execute the fault logic and hijack the baseline/healthy target outdoor air
                    #fault_results["target_oa"] = no_eco_clg_fault(oat, rat, sat_sp, sa_flow, min_oa, max_oa, self.last_oa_flow) * rho
                    fault_results["target_oa"] = no_eco_clg_fault_2(oat, mat, sat_sp, sa_flow, min_oa, max_oa, self.last_oa_flow) * rho

        # 4.2 State of Operation Fault: High Heating Limit Temperature Limit
        if "high_htg_limit_tmp" in self.active_faults:
            severity = self.active_faults["high_htg_limit_tmp"] # e.g., 0.40
            # Only apply control logic faults during Occupied Mode (current_mode == 1)
            if current_mode == 1:
                # Read current values from handles
                oat = self.api.exchange.get_variable_value(state, self.var_handles["system"]["oat"])
                rat = self.api.exchange.get_variable_value(state, self.var_handles["system"]["rat"])
                mat = self.api.exchange.get_variable_value(state, self.var_handles["system"]["mat"])
                sat_sp = fault_results["sat_sp"]["clg_sp"] # assuming cooling setpoint acts as target
                sa_flow = self.api.exchange.get_variable_value(state, self.var_handles["system"]["sa_flow"])
                rho = self.api.exchange.get_variable_value(state, self.var_handles["system"]["rho"]) # kg/m3                
                # Handle autosized vars (avoid div by zero)
                if rho > 0:
                    min_oa = self.api.exchange.get_internal_variable_value(state, self.var_handles["system"]["min_oa"]) / rho # m3/s (Fixed minimum OA for ventilation - fixed autosized value)
                    max_oa = self.api.exchange.get_internal_variable_value(state, self.var_handles["system"]["max_oa"]) / rho # m3/s (Fixed maximum OA based on design - fixed autosized value)
                    # Call fault logic

                    htg_limit_temp = high_htg_limit_fault(severity)
                    fault_results["target_oa"] = economizer_flow_2(htg_limit_temp, oat, rat, mat, sat_sp, sa_flow, min_oa, max_oa, self.last_oa_flow) * rho

        # 5.1 SAT Reset Fault: Manual SAT Reset Override
        if "manual_sat_reset" in self.active_faults:
            current_month = self.api.exchange.month(state)
            sat_sp = manual_sat_reset_fault(current_month)
            fault_results["sat_sp"] = {"clg_sp": sat_sp, "htg_sp": sat_sp}

        # 5.2 SAT Reset Fault: Fixed SAT Setpoint
        if "fixed_sat" in self.active_faults:
            severity = self.active_faults["fixed_sat"]
            sat_sp = fixed_sat_sp_fault(severity)
            fault_results["sat_sp"] = {"clg_sp": sat_sp, "htg_sp": sat_sp}

        # 6.1 Mode of Operation Fault: Always on (AHU never shuts down)
        if "always_on" in self.active_faults:
            fault_results["ahu_sch"] = 1.0 # Override to always on

        # 6.2 Mode of Operation Fault: No Set-Up 
        if "no_setup" in self.active_faults:
            severity = self.active_faults["no_setup"]
            faulty_setup_sp = no_setup_fault(severity) # This returns a setpoint value too high for setup, effectively disabling it

            hour = self.api.exchange.hour(state)
            day = self.api.exchange.day_of_week(state) # 1=Sunday, 2=Monday... 7=Saturday
            wk_start, wk_end = self.wk_start, self.wk_end
            wn_start, wn_end = 9, 18 # Weekend occupied hours
            zone_temps = [
                self.api.exchange.get_variable_value(state, self.var_handles["zones"][z]["temp"])
                for z in self.zone_names
            ]
            faulty_mode = mode_of_operation(
                hour, day, wk_start, wk_end, wn_start, wn_end, faulty_setup_sp, zone_temps
                )
            fault_results["ahu_mode"] = faulty_mode
            fault_results["ahu_sch"] = 1.0 if faulty_mode > 0 else 0.0
            
        # 6.3 Mode of Operation Fault: Improper Set-Up Setpoint (AHU runs during unoccupied hours)
        if "unocc_clg_sp_too_high" in self.active_faults:
            severity = self.active_faults["unocc_clg_sp_too_high"]
            faulty_setup_sp = setup_sp_fault(fault_type="too_high", severity=severity)

            hour = self.api.exchange.hour(state)
            day = self.api.exchange.day_of_week(state) # 1=Sunday, 2=Monday... 7=Saturday
            wk_start, wk_end = self.wk_start, self.wk_end
            wn_start, wn_end = 9, 18 # Weekend occupied hours
            zone_temps = [
                self.api.exchange.get_variable_value(state, self.var_handles["zones"][z]["temp"])
                for z in self.zone_names
            ]
            faulty_mode = mode_of_operation(
                hour, day, wk_start, wk_end, wn_start, wn_end, faulty_setup_sp, zone_temps
                )
            fault_results["ahu_mode"] = faulty_mode
            fault_results["ahu_sch"] = 1.0 if faulty_mode > 0 else 0.0

        if "unocc_clg_sp_too_low" in self.active_faults:
            severity = self.active_faults["unocc_clg_sp_too_low"]
            faulty_setup_sp = setup_sp_fault(fault_type="too_low", severity=severity)

            hour = self.api.exchange.hour(state)
            day = self.api.exchange.day_of_week(state) # 1=Sunday, 2=Monday... 7=Saturday
            wk_start, wk_end = self.wk_start, self.wk_end
            wn_start, wn_end = 9, 18 # Weekend occupied hours
            zone_temps = [
                self.api.exchange.get_variable_value(state, self.var_handles["zones"][z]["temp"])
                for z in self.zone_names
            ]
            faulty_mode = mode_of_operation(
                hour, day, wk_start, wk_end, wn_start, wn_end, faulty_setup_sp, zone_temps
                )
            fault_results["ahu_mode"] = faulty_mode
            fault_results["ahu_sch"] = 1.0 if faulty_mode > 0 else 0.0



        return fault_results
    
    def timestep_callback(self, state):
        """The main brain called by EnergyPlus at every timestep."""
        try:
            # Skip Warmup iterations
            if self.api.exchange.warmup_flag(state):
                return

            # Initialize handles if not already done
            if not self.handles_done:
                if not self.get_handles(state):
                    return

            # 1. RUN LOGIC
            baseline_actions = self.baseline_control_logic(state)
            final_actions = self.fault_library(state, baseline_actions)
            
            # 2. ACTUATE (Only if key exists)
            # --- Actuation ---
            # AHU Availability
            if "ahu_sch" in final_actions:
                self.api.exchange.set_actuator_value(state, self.act_handles["system"]["ahu_sch"], final_actions["ahu_sch"])
            
            # Internal Gains
            if "occ_sch" in final_actions:
                self.api.exchange.set_actuator_value(state, self.act_handles["system"]["occ_sch"], final_actions["occ_sch"])
            if "light_sch" in final_actions:
                self.api.exchange.set_actuator_value(state, self.act_handles["system"]["light_sch"], final_actions["light_sch"])
            if "plug_sch" in final_actions:
                self.api.exchange.set_actuator_value(state, self.act_handles["system"]["plug_sch"], final_actions["plug_sch"])

            # Heating/Cooling Availability
            if "htg_sch" in final_actions:
                self.api.exchange.set_actuator_value(state, self.act_handles["system"]["htg_sch"], final_actions["htg_sch"])
            if "clg_sch" in final_actions:
                self.api.exchange.set_actuator_value(state, self.act_handles["system"]["clg_sch"], final_actions["clg_sch"])
            
            # Zone Setpoint Overrides
            if "zone_setpoints" in final_actions:
                for zone, sp_dict in final_actions["zone_setpoints"].items():
                    if "htg_sp" in sp_dict:
                        self.api.exchange.set_actuator_value(state, self.act_handles["zones"][zone]["heat_sp"], sp_dict["htg_sp"])
                    if "clg_sp" in sp_dict:
                        self.api.exchange.set_actuator_value(state, self.act_handles["zones"][zone]["cool_sp"], sp_dict["clg_sp"])

            # SAT Reset
            if "sat_sp" in final_actions:
                htg_val = final_actions["sat_sp"]['htg_sp']
                clg_val = final_actions["sat_sp"]['clg_sp']
                self.api.exchange.set_actuator_value(state, self.act_handles["system"]["sat_sp_c"], clg_val)
                self.api.exchange.set_actuator_value(state, self.act_handles["system"]["sat_sp_h"], htg_val)

                self.last_sat_sp = {"clg_sp": clg_val, "htg_sp": htg_val}
            

            # Fan Flow Reset
            if "fan_flow_sp" in final_actions:
                self.api.exchange.set_actuator_value(state, self.act_handles["system"]["fan_flow_sp"], final_actions["fan_flow_sp"])

            if "sap_sp" in final_actions:
                self.api.exchange.set_actuator_value(state, self.act_handles["system"]["sap_rise"], final_actions["sap_sp"])

            # Economizer
            if "target_oa" in final_actions:
                val = final_actions["target_oa"]
                self.api.exchange.set_actuator_value(state, self.act_handles["system"]["oa_mass_flo"], val)
                rho = self.api.exchange.get_variable_value(state, self.var_handles["system"]["rho"])
                self.last_oa_flow = val / rho # Update internal state for smoothing in next interval

            if "mat_sp" in final_actions:
                val = final_actions["mat_sp"]
                self.api.exchange.set_actuator_value(state, self.act_handles["system"]["mat_sp"], val)



            # 3. LOG DATA (For Results Storage)
            # Get current time
            day = self.api.exchange.day_of_month(state)
            time = self.api.exchange.current_time(state)
            timestamp = pd.Timestamp("2021-01-01") + pd.Timedelta(days=day-1) + pd.Timedelta(hours=time)
            
            # Get the actual fan airflow reading
            actual_sa_flow = self.api.exchange.get_variable_value(state, self.var_handles["system"]["sa_flow"])
            
        except Exception as e:
            print(f"Error in Timestep Callback: {e}")
            self.api.runtime.stop_simulation(state)
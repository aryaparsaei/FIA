"""
weather_utils.py
Utilities to parse EPW weather files and calculate heating/cooling degree days (HDD18 and CDD10).
"""

import os
import logging
import numpy as np

logger = logging.getLogger(__name__)

# Fallback lookup dictionary for known Canadian cities if EPW path is missing or invalid
CANADIAN_CITIES_DEGREE_DAYS = {
    "OTTAWA": {"hdd18": 4520.0, "cdd10": 340.0},
    "TORONTO": {"hdd18": 3850.0, "cdd10": 450.0},
    "MONTREAL": {"hdd18": 4320.0, "cdd10": 380.0},
    "CALGARY": {"hdd18": 5050.0, "cdd10": 120.0},
    "VANCOUVER": {"hdd18": 2820.0, "cdd10": 150.0},
    "EDMONTON": {"hdd18": 5210.0, "cdd10": 110.0},
    "WINNIPEG": {"hdd18": 5650.0, "cdd10": 260.0},
    "HALIFAX": {"hdd18": 4020.0, "cdd10": 180.0},
    "DEFAULT": {"hdd18": 4520.0, "cdd10": 340.0}
}


def parse_epw_temperatures(epw_path: str) -> np.ndarray:
    """
    Parses an EPW file and extracts the 8,760 hourly dry-bulb temperatures in °C.
    
    Parameters
    ----------
    epw_path : str
        Path to the EPW weather file.
        
    Returns
    -------
    np.ndarray
        1D float array of 8,760 dry-bulb temperatures.
    """
    if not os.path.exists(epw_path):
        raise FileNotFoundError(f"EPW file not found at: {epw_path}")

    temperatures = []
    with open(epw_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.strip().split(',')
            # EPW data rows start after DATA PERIODS header and contain 30+ fields where fields[0] is year
            if len(parts) >= 7 and parts[0].strip().isdigit() and len(parts[0].strip()) == 4:
                try:
                    # Column index 6 (7th field) is Dry Bulb Temperature
                    temp = float(parts[6].strip())
                    temperatures.append(temp)
                except ValueError:
                    continue

    if len(temperatures) < 8760:
        logger.warning(f"EPW file {epw_path} contained {len(temperatures)} hourly records (expected 8,760). Padding or truncating.")
        if len(temperatures) == 0:
            raise ValueError(f"No valid temperature records extracted from EPW: {epw_path}")
        # Tile or slice to exactly 8760
        temperatures = np.resize(np.array(temperatures, dtype=float), 8760)
    elif len(temperatures) > 8760:
        temperatures = np.array(temperatures[:8760], dtype=float)
    else:
        temperatures = np.array(temperatures, dtype=float)

    return temperatures


def calculate_degree_days(epw_path: str, base_hdd: float = 18.0, base_cdd: float = 10.0) -> dict:
    """
    Computes annual cumulative Heating Degree Days (HDD) and Cooling Degree Days (CDD) in °C-days.
    
    HDD_base = sum_{d=1}^{365} max(0, base_hdd - T_mean,d)
    CDD_base = sum_{d=1}^{365} max(0, T_mean,d - base_cdd)
    
    Parameters
    ----------
    epw_path : str
        Path to EPW weather file.
    base_hdd : float, default 18.0
        Base temperature for heating degree days (°C).
    base_cdd : float, default 10.0
        Base temperature for cooling degree days (°C).
        
    Returns
    -------
    dict
        Dictionary containing {"hdd18": float, "cdd10": float}
    """
    try:
        temps = parse_epw_temperatures(epw_path)
        # Reshape to 365 days x 24 hours
        daily_temps = temps.reshape(365, 24)
        daily_means = np.mean(daily_temps, axis=1)

        hdd = np.sum(np.maximum(0.0, base_hdd - daily_means))
        cdd = np.sum(np.maximum(0.0, daily_means - base_cdd))

        return {
            "hdd18": round(float(hdd), 2),
            "cdd10": round(float(cdd), 2)
        }
    except Exception as e:
        logger.warning(f"Error parsing EPW file '{epw_path}': {e}. Using fallback city lookup.")
        filename = os.path.basename(epw_path).upper()
        for city, dd in CANADIAN_CITIES_DEGREE_DAYS.items():
            if city in filename:
                return dd
        return CANADIAN_CITIES_DEGREE_DAYS["DEFAULT"]


if __name__ == "__main__":
    # Self-test
    test_epw = os.path.join("models", "building", "ON_OTTAWA-INTL-ONT_716280_19.epw")
    if os.path.exists(test_epw):
        dd = calculate_degree_days(test_epw)
        print(f"Test EPW Degree Days: {dd}")

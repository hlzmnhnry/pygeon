"""Physical and geometric constants used in pygeon.geometry"""

# --- fundamental constants ---

G_NRW_DEFAULT = 9.8120  # [m/s^2] approx. standard gravity in NRW, Germany
R_DRY_AIR = 287.05  # [J/(kg*K)] specific gas constant for dry air

# --- derived constants ---

G_OVER_R = G_NRW_DEFAULT / R_DRY_AIR  # [1/m*K]
R_OVER_G = R_DRY_AIR / G_NRW_DEFAULT  # [m*K]

# --- Temperature conversion ---

KELVIN_OFFSET = 273.15  # [K]

# --- atmospheric reference values (ISA) ---

T0_ISA = 288.15  # [K] sea level standard temperature
P0_ISA = 1013.25  # [hPa] sea level standard pressure
LAPSE_RATE_ISA = 0.0065  # [K/m]

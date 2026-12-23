from dataclasses import dataclass
from car_simulator import CAR_SIMULATOR


@dataclass
class Common_Params:
    # Definisci nome e tipo (i valori di default sono opzionali)
    Ts: float = 0.1       # Sampling time
    v_min: float = 0      # m/s
    v_max: float = 25     # m/s
    a_min: float = 0.0 #Minimum acceleration (negative, we are braking)
    a_max: float = 0.0 #Maximum acceleration (positive we are running)
    A: list = None #System dynamics matrix A n_x * n_x
    B: list = None #System dynamics matrix B n_x * n_u
    v_ref: float = 0.0 #Reference velocity
    T_obstacle: int = 100 #Time available to avoid the obstacle
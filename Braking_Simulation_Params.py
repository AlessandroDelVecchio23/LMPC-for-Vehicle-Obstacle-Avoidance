from dataclasses import dataclass
from Common_Params import Common_Params
from Braking_Params import Braking_Params

@dataclass
class Braking_Simulation_Params:

    common_params: Common_Params
    braking_params_seed: Braking_Params
    braking_params_LMPC: Braking_Params
    
from dataclasses import dataclass
from Common_Params import Common_Params
from Running_Params import Running_Params

@dataclass
class Running_Simulation_Params:

    common_params: Common_Params
    running_params_seed: Running_Params
    running_params_LMPC: Running_Params
    
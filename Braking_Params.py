from dataclasses import dataclass
from Common_Params import Common_Params
@dataclass
class Braking_Params:

    #CFTOC Braking parameters 
    N: int = 1 #Prediction horizon length
    Q_d: float = 0.0 #State cost weight for distance 
    Q_v: float = 0.0 #State cost weight for velocity 
    R_delta : float = 0.0 #Input cost weight for change in control input


################################################################
# Import modules and set environment
################################################################

import numpy as np
import process_manager as father
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

################################################################
# Define StabilityAnalysis class
################################################################

class StabilityAnalysis(father.ProcessManager):

    def __init__(self):

        setup = {
            'N' : 200,
            'L' : 0.3,
            'kx' : np.linspace(1, 1000, 20),
            't' : 40,
            'dt' : 0.1,
            'A_T' : np.linspace(0, 1, 40),
            'f' : 0.01,
            'T_T' : 5.1,
            'T_B' : 5,
            'p0' : 67000,
            'plot' : False
        }
        super().__init__(setup)

if __name__ == "__main__": 
    analysis = StabilityAnalysis()
    analysis.compute()
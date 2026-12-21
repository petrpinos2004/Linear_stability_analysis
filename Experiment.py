################################################################
# Import modules
################################################################

import numpy as np
import process_manager as father
import os

################################################################
# Define global variables and environment setup
################################################################

AVAILABLE_CORES = 12  # Maximum number of cores on which simulation should run

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

################################################################
# Define StabilityAnalysis class
################################################################

class StabilityAnalysis(father.ProcessManager):

    def __init__(self, t):

        setup = {
            'N' : 200,
            'L' : 0.3,
            'kx' : np.linspace(1, 1000, 20),
            't' : t,
            'dt' : 0.1,
            'A_T' : np.linspace(0, 1, 40),
            'f' : 0.01,
            'T_T' : 5.1,
            'T_B' : 5,
            'p0' : 67000,
            'plot' : False,
            'animation' : True
        }
        super().__init__(setup, AVAILABLE_CORES)

if __name__ == "__main__":
    t = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    for value in t: 
        analysis = StabilityAnalysis(value)
        analysis.compute()
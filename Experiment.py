import numpy as np
import linear_stability as mother

################################################################
# Define StabilityAnalysis class
################################################################

class StabilityAnalysis(mother.LinearStability):

    def __init__(self, AT):
        setup = {
            'N' : 200,
            'L' : 0.3,
            'kx' : np.linspace(1, 1000, 20),
            't' : 40,
            'dt' : 0.1,
            'A_T' : AT,
            'f' : 0.01,
            'T_T' : 5.1,
            'T_B' : 5,
            'p0' : 67000,
            'plot' : False
        }
        super().__init__(setup)

    @classmethod
    def run_sweep(cls, AT_values):
        for at in AT_values:
            cls(at).run()


if __name__ == "__main__":
    AT = np.linspace(0, 1, 40)
    StabilityAnalysis.run_sweep(AT)
################################################################
# Import modules
################################################################

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import linear_stability as mother
import grafix as grafix

################################################################
# Define helper methods
################################################################

def _create_setup_for_each_worker(base_setup, param_name, value):
    setup = base_setup.copy()
    setup[param_name] = float(value)
    return setup

def _compute_single(setup):
    analysis = mother.LinearStability(setup)
    analysis.run()


################################################################
# Define ProcessManager class
################################################################

class ProcessManager:

    def __init__(self, setup, cores):

        self.setup = setup
        self.cores =  cores

    def compute(self, param_name='A_T', max_workers=None):

        values = np.atleast_1d(self.setup[param_name])

        if values.size == 0:
            raise ValueError(f"No values provided for '{param_name}'. Check computation inputs!")

        if values.size == 1:
            _compute_single(_create_setup_for_each_worker(self.setup, param_name, values[0]))
            return

        if max_workers is None:
            max_workers = min(len(values), self.cores)

        setups = [_create_setup_for_each_worker(self.setup, param_name, val) for val in values]

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            list(executor.map(_compute_single, setups))

        self.plot()

    def plot(self):

        grafix.ResultPlotter(self.setup['p0'], self.setup['T_T'], self.setup['T_B'], self.setup['f'], self.setup['t'])
        return 
    
    def animate(self):

        return grafix.AnimationPlotter(self.setup)
    

This repository contains computation of linear stability analysis for a given temperature profile using hydrodynamic equations (detailed derivation coming soon https://github.com/petrpinos2004/master_thesis_text).

At this stage base solution is given by analytic model solution for the piston effect problem (inverse temperature profile), but solver can be generalized in the future.

Hepak calls are used in the process 'using HEAPAK_API.py' (documented elswhere for simple usage https://github.com/petrpinos2004/HEPAK-in-python).

Computation is designed to be launched from 'Experiment.py' where parameters can be tuned in Anslysis class. This file can be modified and copy pasted by users to create more scenarios.
By default sweep over A_T and k_x is expected, therefore ProcessManager class in 'process_manager.py' handles distribution of computation to multiple threads run in parallel.

The solver, equations and numerics are stored in 'linear_stability.py'. This is the heart of the program and it should remain untouched.

Finally 'grafix.py' is a collection template plots which might be interesting to generate. The important is the ResultPlotter class which stores stability map of all A_T and k_x for given t
and AnimationPlotter class which generates final animation from previously generated figures. Plotting methods were mostly AI genereted and the code requires cleanup.

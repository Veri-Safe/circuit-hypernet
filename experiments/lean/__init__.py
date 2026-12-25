"""S5 synthetic-Lean circuit-conditioned HyperNet experiments."""

import sys

# In Windows environments with MKL, initialize NumPy before importing torch.
if sys.platform == "win32":
    import numpy

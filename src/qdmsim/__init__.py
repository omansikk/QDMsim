"""qdmsim: a toy quantum-diamond-microscope simulator and B->J benchmark."""
from .layout import Layout, demo_layout, with_open, with_short
from .current import solve_current
from .field import MU0, divergence_free, forward
from .simulate import ground_truth
from . import generate
from .instrument import InstrumentConfig, measure
from .processing import inpaint, stitch, to_vector
from .reconstruct import Problem, fourier, fourier_xy, iterative, posterior_samples, tikhonov, tv
from . import provenance
from . import standoff
from . import align

__all__ = [
    "Layout", "demo_layout", "with_open", "with_short", "solve_current", "MU0",
    "divergence_free", "forward", "ground_truth", "InstrumentConfig", "measure", "inpaint",
    "stitch", "to_vector", "Problem", "fourier", "iterative",
    "posterior_samples", "tikhonov", "fourier_xy", "tv", "provenance", "generate", "standoff",
    "align",
]
__version__ = "0.7.0"

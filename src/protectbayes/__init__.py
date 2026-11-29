"""Gaussian Bayesian partially protected Lasso and elastic net regression.

Cite Yaman, Atalan & Gill (2024), doi:10.1016/j.electstud.2023.102730,
and Atalan, Yaman & Gill (2026), doi:10.1080/02664763.2025.2559025.
"""

from .core import ProtectedFit, load_fit, protect_elastic_net, protect_lasso
from .cv import CVResult, cv_protect

__version__ = "0.1.0"
__all__ = [
    "ProtectedFit",
    "CVResult",
    "protect_lasso",
    "protect_elastic_net",
    "cv_protect",
    "load_fit",
]

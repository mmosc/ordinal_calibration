"""Recommenders: RecBole (BPR, ItemKNN, DMF) and implicit (ALS)."""
from .recbole_wrapper import RecBoleWrapper

IMPLICIT_AVAILABLE = False
try:
    from .recommenders_implicit import ALS
    IMPLICIT_AVAILABLE = True
except ImportError:
    pass

__all__ = ["RecBoleWrapper"]
if IMPLICIT_AVAILABLE:
    __all__.append("ALS")

"""Quantum CSS codes: a generic base class and the code families used in the paper."""
from .css import DATA_A, DATA_B, NUM_NODE_TYPES, X_CHECK, X_MEAS, Z_CHECK, Z_MEAS, CSSCode
from .kasai import KasaiCode
from .lifted_product import LiftedProductCode
from .mitten import MittenCode

# name -> constructor of the named code instances shipped with the package
CODES = {
    "lp_1122_148": LiftedProductCode.lp_1122_148,
    "kasai_1152_580": KasaiCode.kasai_1152_580,
    "kasai_2304_1156": KasaiCode.kasai_2304_1156,
    "mitten_150_30": MittenCode.mitten_150_30,
    "mitten_300_60": MittenCode.mitten_300_60,
    "mitten_540_108": MittenCode.mitten_540_108,
}


def get_code(name: str) -> CSSCode:
    """Build a named code instance, e.g. ``get_code("kasai_1152_580")``."""
    if name not in CODES:
        raise KeyError(f"unknown code {name!r}; available: {sorted(CODES)}")
    return CODES[name]()


__all__ = [
    "CSSCode", "LiftedProductCode", "KasaiCode", "MittenCode", "CODES", "get_code",
    "X_CHECK", "Z_CHECK", "DATA_A", "DATA_B", "Z_MEAS", "X_MEAS", "NUM_NODE_TYPES",
]

"""CPU distributed paired contrastive training, NumPy float64.

Explicit shared-projection semantics are declared with
:class:`contrastive.sharing.SharingPlan`; a shared projection is one logical
parameter with one gradient and one Adam update, while the two front towers
stay independent.
"""

from .sharing import (
    SharingPlan,
    ShareGroup,
    CANONICAL_SLOTS,
    PROJECTION_SLOTS,
)
from .state import State, commit
from .engine import Trainer, reference, forward_backward
from .checkpoint import save, load

__all__ = [
    'SharingPlan', 'ShareGroup', 'CANONICAL_SLOTS', 'PROJECTION_SLOTS',
    'State', 'commit', 'Trainer', 'reference', 'forward_backward',
    'save', 'load',
]

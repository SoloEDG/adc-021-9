import numpy as np
from .sharing import CANONICAL_SLOTS

def collect(contributions,total):
    if not contributions:raise ValueError('missing contributors')
    shape=contributions[0].shape
    if len(shape)!=2 or shape[0]!=total:raise ValueError('global feature row count differs')
    result=np.zeros(shape,dtype=np.float64)
    for g in contributions:
        if g.shape!=shape or not np.isfinite(g).all():raise ValueError('invalid feature contribution')
        result+=g
    return result

def owned(global_gradient,indices):
    ix=np.asarray(indices,dtype=np.int64)
    if len(np.unique(ix))!=len(ix) or np.any(ix<0) or np.any(ix>=len(global_gradient)):
        raise ValueError('invalid gradient ownership')
    return global_gradient[ix].copy()

def parameter_sum(pieces,params):
    out={k:np.zeros_like(v) for k,v in params.items()}
    for piece in pieces:
        if set(piece)!=set(out):raise ValueError('missing or unexpected model parameter')
        for k,g in piece.items():
            if g.shape!=out[k].shape or not np.isfinite(g).all():raise ValueError('invalid parameter gradient')
            out[k]+=g
    return out

def route_slot_piece(piece,plan):
    """Route one worker's/tower's canonical slot gradients to logical ids.

    Slots bound to the same declared logical parameter (the shared projection)
    are added together *within* the piece; every returned logical gradient is
    an independent array keyed by the unique logical identity.
    """
    out={name:np.zeros(shape,dtype=np.float64) for name,shape in plan.logical_shapes.items()}
    for slot,g in piece.items():
        if slot not in plan.binding:
            raise ValueError('unknown tower slot gradient %r' % slot)
        identity=plan.binding[slot]
        if g.shape!=plan.logical_shapes[identity] or not np.isfinite(g).all():
            raise ValueError('invalid gradient for logical parameter %r (slot %r)' % (identity,slot))
        out[identity]+=g
    return out

def aggregate_slot_gradients(pieces,plan):
    """Sum all slot-gradient contributions into one gradient per logical param.

    Contributions may arrive from different real processes and from either
    direction's anchors/remote candidates (already merged into feature
    derivatives upstream).  A declared shared matrix therefore receives exactly
    one combined gradient, regardless of how many processes/slots contributed.
    """
    if not pieces:raise ValueError('missing gradient contributors')
    routed=[route_slot_piece(piece,plan) for piece in pieces]
    out={name:np.zeros(shape,dtype=np.float64) for name,shape in plan.logical_shapes.items()}
    for part in routed:
        for name in out:
            out[name]+=part[name]
    seen_slots={slot for piece in pieces for slot in piece}
    missing=[slot for slot in CANONICAL_SLOTS if slot not in seen_slots]
    if missing:
        raise ValueError('missing tower slot gradient contributions: %s' % ','.join(missing))
    return out

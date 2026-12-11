from dataclasses import dataclass
import copy
import hashlib,json
import numpy as np
from .towers import initialize
from .sharing import SharingPlan, CANONICAL_SLOTS, check_equal_initial_members

@dataclass
class State:
    """Complete Adam state keyed by *logical parameter identity*.

    With no sharing declaration the six conventional tower slots are six
    independent logical parameters (the original semantics).  With a
    :class:`~contrastive.sharing.SharingPlan`, bound slots (for example
    ``left_w2`` and ``right_w2``) resolve to ONE logical key, so ``params``,
    ``m`` and ``v`` each contain that matrix exactly once.
    """
    params:dict
    m:dict
    v:dict
    step:int=0
    log_scale:float=1.0
    scale_m:float=0.
    scale_v:float=0.
    lr:float=0.001
    beta1:float=0.9
    beta2:float=0.999
    epsilon:float=1e-8
    sharing:object=None

    @classmethod
    def fresh(cls,left_dim=8,right_dim=6,hidden=32,output=16,seed=21,sharing=None):
        if sharing is None:
            p=initialize(left_dim,right_dim,hidden,output,seed)
            return cls(p,{k:np.zeros_like(v) for k,v in p.items()},{k:np.zeros_like(v) for k,v in p.items()})
        if not isinstance(sharing,SharingPlan):
            raise ValueError('sharing must be a SharingPlan or None')
        if (sharing.left_dim,sharing.right_dim,sharing.hidden,sharing.embedding)!=(left_dim,right_dim,hidden,output):
            raise ValueError('sharing plan dimensions do not match State.fresh dimensions')
        # One RNG draw stream over the UNIQUE logical parameters: a shared
        # projection is drawn once and used by both towers.
        rng=np.random.default_rng(seed);p={}
        for name in sharing.logical_names:
            shape=sharing.logical_shapes[name]
            if len(shape)==2:
                p[name]=rng.normal(size=shape)/np.sqrt(shape[0])
            else:
                p[name]=np.zeros(shape,dtype=np.float64)
        return cls(p,{k:np.zeros_like(v) for k,v in p.items()},{k:np.zeros_like(v) for k,v in p.items()},
                   sharing=sharing)

    @classmethod
    def from_slot_parameters(cls,slot_params,sharing,lr=.001,beta1=.9,beta2=.999,epsilon=1e-8):
        """Build a logical state from conventional per-slot initial arrays.

        Declared shared members must already hold identical values; otherwise
        :class:`ValueError` is raised before any optimizer state exists.  The
        declaration (not the equality) is what makes the parameters shared.
        """
        if not isinstance(sharing,SharingPlan):
            raise ValueError('sharing must be a SharingPlan')
        if not isinstance(slot_params,dict) or any(s not in slot_params for s in CANONICAL_SLOTS):
            raise ValueError('slot_parameters must contain all canonical tower slots')
        logical={}
        for name in sharing.logical_names:
            members=[s for s in CANONICAL_SLOTS if sharing.binding[s]==name]
            if not members:raise ValueError('logical parameter %r has no tower slot' % name)
            if len(members)==1 and members[0]==name:
                arr=np.asarray(slot_params[name],dtype=np.float64)
                if arr.shape!=sharing.logical_shapes[name] or not np.isfinite(arr).all():
                    raise ValueError('initial parameter %r has invalid shape/values' % name)
                logical[name]=arr
            else:
                group=next(g for g in sharing.groups if g.identity==name)
                logical[name]=check_equal_initial_members(
                    slot_params,group,sharing.logical_shapes[name])
        return cls(logical,{k:np.zeros_like(v) for k,v in logical.items()},
                   {k:np.zeros_like(v) for k,v in logical.items()},
                   lr=lr,beta1=beta1,beta2=beta2,epsilon=epsilon,sharing=sharing)

    def effective_plan(self):
        """The declaration governing this state.

        A state built without a plan keeps the legacy flat six-slot identity
        map, inferred only from its own parameter shapes (never from names'
        similarity or values across parameters).
        """
        if self.sharing is not None:
            if not isinstance(self.sharing,SharingPlan):
                raise ValueError('state sharing declaration is not a SharingPlan')
            return self.sharing
        p=self.params
        try:
            left_dim=int(p['left_w1'].shape[0]);right_dim=int(p['right_w1'].shape[0])
            hidden=int(p['left_w1'].shape[1]);embedding=int(p['left_w2'].shape[1])
        except (KeyError,IndexError,TypeError) as exc:
            raise ValueError('cannot infer independent layout from state parameters') from exc
        if p['right_w1'].shape[1]!=hidden or p['left_w2'].shape[0]!=hidden or p['right_w2'].shape[0]!=hidden:
            raise ValueError('inconsistent hidden width across towers')
        if p['right_w2'].shape[1]!=embedding:
            raise ValueError('inconsistent embedding width across towers')
        return SharingPlan(left_dim,right_dim,hidden,embedding,groups=())

    def validate(self):
        """Structural + finiteness check; raises ValueError before an update."""
        plan=self.effective_plan()
        if set(self.params)!=set(plan.logical_names):
            raise ValueError('state parameter identities do not match the declared sharing layout')
        if set(self.m)!=set(self.params) or set(self.v)!=set(self.params):
            raise ValueError('Adam moments must exist for exactly the logical parameters')
        for name,shape in plan.logical_shapes.items():
            for table in (self.params,self.m,self.v):
                arr=table[name]
                if arr.shape!=shape or not np.isfinite(arr).all():
                    raise ValueError('invalid logical parameter state for %r' % name)
        if any(np.any(self.v[k]<0) for k in self.v):
            raise ValueError('negative Adam second moment')
        if not (0<self.lr and 0<=self.beta1<1 and 0<=self.beta2<1 and self.epsilon>0):
            raise ValueError('invalid optimizer settings')
        if not np.isfinite(self.log_scale) or not -12<=self.log_scale<=12:
            raise ValueError('invalid log_scale')
        return self

    def clone(self):
        """Deep copy (arrays and the immutable declaration)."""
        return copy.deepcopy(self)

    def adopt_sharing(self, plan):
        """Adopt an explicit declaration over a legacy six-slot state.

        This is the input-given sharing path for a state that was originally
        built with the flat slot layout.  It is legal only for a step-0 state
        whose Adam moments for the bound slots are still zero and whose
        declared shared members hold exactly identical initial values;
        otherwise it raises before any update.  The returned state is keyed by
        the plan's unique logical identities (one matrix / one moment pair per
        shared projection).
        """
        if not isinstance(plan, SharingPlan):
            raise ValueError('sharing must be a SharingPlan')
        if (plan.left_dim, plan.right_dim, plan.hidden, plan.embedding) != (
                int(self.params['left_w1'].shape[0]), int(self.params['right_w1'].shape[0]),
                int(self.params['left_w1'].shape[1]), int(self.params['left_w2'].shape[1])):
            raise ValueError('sharing plan dimensions do not match the state parameters')
        if self.step != 0:
            raise ValueError('cannot adopt a sharing declaration into a trained state: '
                             'moment identity can only be established from a step-0 logical state; '
                             'save/load a shared checkpoint instead')
        logical_p, logical_m, logical_v = {}, {}, {}
        for name in plan.logical_names:
            members = [s for s in CANONICAL_SLOTS if plan.binding[s] == name]
            if not members:
                raise ValueError('logical parameter %r has no tower slot' % name)
            arrays = [np.asarray(self.params[s], dtype=np.float64) for s in members]
            for slot, arr in zip(members, arrays):
                if arr.shape != plan.logical_shapes[name] or not np.isfinite(arr).all():
                    raise ValueError('state slot %r has invalid shape/values for logical %r' % (slot, name))
            base = arrays[0]
            for slot, arr in zip(members[1:], arrays[1:]):
                if not np.array_equal(base, arr):
                    raise ValueError(
                        'inconsistent initial values for declared shared parameter %r: '
                        'slots %r and %r differ; equalize them or correct the declaration '
                        'before the update' % (name, members[0], slot))
            for slot in members:
                if not (np.all(self.m[slot] == 0.0) and np.all(self.v[slot] == 0.0)):
                    raise ValueError('cannot merge non-zero Adam moments for shared %r' % name)
            logical_p[name] = base
            if len(members) > 1:
                logical_m[name] = np.zeros_like(base)
                logical_v[name] = np.zeros_like(base)
            else:
                logical_m[name] = self.m[members[0]]
                logical_v[name] = self.v[members[0]]
        return State(logical_p, logical_m, logical_v, 0, self.log_scale,
                     self.scale_m, self.scale_v, self.lr, self.beta1, self.beta2,
                     self.epsilon, sharing=plan)

    def payload(self):
        x=dict(self.__dict__)
        for name in ('params','m','v'):
            x[name]={k:v.tolist() for k,v in x[name].items()}
        x['sharing']=self.sharing.to_dict() if isinstance(self.sharing,SharingPlan) else None
        return x
    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.payload(),sort_keys=True,allow_nan=False).encode()).hexdigest()

def commit(state,gradient,scale_gradient):
    plan=state.effective_plan()
    if set(gradient)!=set(state.params) or not np.isfinite(scale_gradient):raise ValueError('incomplete/nonfinite update')
    if not (0<state.lr and 0<=state.beta1<1 and 0<=state.beta2<1 and state.epsilon>0):raise ValueError('invalid optimizer settings')
    step=state.step+1;p={};m={};v={}
    for k,g in gradient.items():
        if k not in plan.logical_shapes or g.shape!=state.params[k].shape or not np.isfinite(g).all():raise ValueError('bad parameter gradient for logical parameter %r' % k)
        m[k]=state.beta1*state.m[k]+(1-state.beta1)*g
        v[k]=state.beta2*state.v[k]+(1-state.beta2)*g*g
        p[k]=state.params[k]-state.lr*(m[k]/(1-state.beta1**step))/(np.sqrt(v[k]/(1-state.beta2**step))+state.epsilon)
    sm=state.beta1*state.scale_m+(1-state.beta1)*scale_gradient
    sv=state.beta2*state.scale_v+(1-state.beta2)*scale_gradient**2
    scale=state.log_scale-state.lr*(sm/(1-state.beta1**step))/(np.sqrt(sv/(1-state.beta2**step))+state.epsilon)
    if not all(np.isfinite(a).all() for a in list(p.values())+list(m.values())+list(v.values())) or not -12<=scale<=12:
        raise ValueError('invalid candidate update')
    return State(p,m,v,step,float(scale),float(sm),float(sv),state.lr,state.beta1,state.beta2,state.epsilon,
                  sharing=state.sharing)

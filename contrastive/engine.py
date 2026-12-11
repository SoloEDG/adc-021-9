import multiprocessing as mp
import os,time,tracemalloc
import numpy as np
from .pairs import Registry
from .schedule import shard,balanced
from .towers import encode,pullback
from .objective import anchor_loss
from .gradients import collect,owned,aggregate_slot_gradients,route_slot_piece
from .state import commit
from .sharing import SharingPlan
from .transport import Session,worker_receive

# Each worker owns input vectors and encoder caches for its assigned occurrences.
# Only projected features and their derivatives cross the post-encoding boundary.
# Workers receive the canonical six-slot parameter view; when a projection is
# declared shared, two slot keys alias one logical array in the parent, but the
# worker only ever reads parameters and never owns Adam state.
def _worker(conn):
    try:
        while True:
            msg=conn.recv()
            if msg is None:return
            step,phase,payload=msg
            if phase!='start':raise RuntimeError('expected start')
            pairs,params,scale,crash=payload
            if crash:os._exit(23)
            tracemalloc.start()
            dl=params['left_w1'].shape[0];dr=params['right_w1'].shape[0]
            left=np.asarray([p.left for p in pairs],dtype=float).reshape(-1,dl)
            right=np.asarray([p.right for p in pairs],dtype=float).reshape(-1,dr)
            a,ca=encode(left,params,'left');b,cb=encode(right,params,'right')
            conn.send((step,'features',(a,b,os.getpid())))
            aa,bb,ix=worker_receive(conn,step,'global')
            result=anchor_loss(aa,bb,ix,scale)
            conn.send((step,'contribution',result))
            ga,gb=worker_receive(conn,step,'owned_gradient')
            pg=pullback(ga,ca,params,'left');pg.update(pullback(gb,cb,params,'right'))
            conn.send((step,'parameter_gradient',pg))
            peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
            conn.send((step,'allocation_peak',peak))
            del pairs,params,left,right,a,b,ca,cb,aa,bb,ix,result,ga,gb,pg,payload,msg
    except (EOFError,BrokenPipeError):pass
    finally:conn.close()

class Trainer:
    def __init__(self,world=2,timeout=15.):
        if not isinstance(world,int) or world<1:raise ValueError('positive world required')
        self.world=world;self.timeout=timeout;self._counter=0;self._workers=[];self._connections=[]
    def _start(self):
        context=mp.get_context('spawn')
        for _ in range(self.world):
            parent,child=context.Pipe();p=context.Process(target=_worker,args=(child,),daemon=True)
            p.start();child.close();self._workers.append(p);self._connections.append(parent)
    def close(self):
        # Never send a shutdown frame to a peer that may have stopped reading.
        for p in self._workers:
            if p.is_alive():p.terminate()
        for c in self._connections:c.close()
        for p in self._workers:
            p.join(timeout=2)
            if p.is_alive():p.kill();p.join()
        self._workers=[];self._connections=[]
    def __enter__(self):self._start();return self
    def __exit__(self,*args):self.close()
    def step(self,state,pairs,counts=None,crash_rank=None,sharing=None):
        # Identity/declaration checks happen BEFORE any process, counter or
        # optimizer mutation so a bad declaration is rejected atomically and
        # the same state can be retried after correction.
        plan=state.effective_plan()
        if sharing is not None:
            candidate=sharing if isinstance(sharing,SharingPlan) else SharingPlan.from_dict(sharing)
            if candidate.fingerprint()!=plan.fingerprint():
                if state.sharing is None:
                    # A declaration supplied for a legacy flat state is an
                    # explicit adoption request; adoption itself validates
                    # equal initial values and zero moments before any update.
                    state=state.adopt_sharing(candidate)
                    plan=state.effective_plan()
                else:
                    raise ValueError(
                        'conflicting sharing declaration: step declaration %s does not match the '
                        'declaration embedded in the state %s' % (candidate.fingerprint()[:12],plan.fingerprint()[:12]))
        state.validate()
        registry=Registry()
        for p in pairs:registry.add(p)
        if len(registry)!=len(pairs):raise ValueError('deduplicate retransmission before scheduling')
        counts=balanced(len(pairs),self.world) if counts is None else counts
        if len(counts)!=self.world:raise ValueError('one count per worker')
        pieces=shard(pairs,counts)
        if not pairs:return state,{'loss':0.,'worker_pids':[],'skipped':True}
        if not self._workers:self._start()
        self._counter+=1;session=Session(self._connections,self._counter,self.timeout);start=time.perf_counter()
        slot_params=plan.slot_view(state.params)
        try:
            for rank,part in enumerate(pieces):session.send(rank,'start',(part,slot_params,state.log_scale,rank==crash_rank))
            features=session.receive('features');a=np.concatenate([x[0] for x in features]);b=np.concatenate([x[1] for x in features]);ix=[];offset=0
            for rank,n in enumerate(counts):
                local=np.arange(offset,offset+n);ix.append(local);offset+=n
                session.send(rank,'global',(a,b,local))
            contributions=session.receive('contribution')
            ga=collect([x[1] for x in contributions],len(pairs));gb=collect([x[2] for x in contributions],len(pairs))
            for rank,local in enumerate(ix):session.send(rank,'owned_gradient',(owned(ga,local),owned(gb,local)))
            completed=session.receive('parameter_gradient')
            peaks=session.receive('allocation_peak')
            # Each worker piece is keyed by canonical slots; routing merges
            # every contribution (any rank, either direction) into the unique
            # logical gradient.  Exactly one commit() below performs the single
            # Adam update for all logical parameters, shared matrix included.
            rank_routed=[route_slot_piece(piece,plan) for piece in completed]
            gradients=aggregate_slot_gradients(completed,plan)
            scale_gradient=sum(x[3] for x in contributions)
            updated=commit(state,gradients,scale_gradient)
            rank_norms={name:[float(np.linalg.norm(part[name])) for part in rank_routed]
                        for name in plan.logical_names}
            shared_rank_contributions={group.identity:rank_norms[group.identity] for group in plan.groups}
            return updated,{'loss':sum(x[0] for x in contributions),'gradients':gradients,'scale_gradient':scale_gradient,'worker_pids':[x[2] for x in features],'worker_traced_peak_bytes':peaks,'wire_bytes_sent':session.bytes_sent,'seconds':time.perf_counter()-start,'counts':list(counts),'sharing_fingerprint':plan.fingerprint(),'sharing':plan.to_dict(),'optimizer_owner':{'role':plan.owner,'pid':os.getpid(),'commits':1,'logical_parameters':list(plan.logical_names),'shared_identities':[g.identity for g in plan.groups]},'rank_logical_gradient_norms':rank_norms,'shared_rank_contributions':shared_rank_contributions}
        except BaseException:
            self.close()
            raise

def forward_backward(state,pairs):
    """Centralized single-process forward/backward with the state's layout.

    The shared matrix is one logical array used by both towers; the two slot
    pullbacks are routed and summed into one logical gradient.  Returns
    ``(loss, logical_gradients, scale_gradient)`` without an optimizer commit.
    """
    plan=state.effective_plan()
    if not pairs:
        return 0.,{k:np.zeros_like(v) for k,v in state.params.items()},0.
    view=plan.slot_view(state.params)
    left=np.asarray([p.left for p in pairs],dtype=np.float64)
    right=np.asarray([p.right for p in pairs],dtype=np.float64)
    a,ca=encode(left,view,'left')
    b,cb=encode(right,view,'right')
    loss,ga,gb,gs=anchor_loss(a,b,np.arange(len(pairs)),state.log_scale)
    piece=pullback(ga,ca,view,'left')
    piece.update(pullback(gb,cb,view,'right'))
    gradients=aggregate_slot_gradients([piece],plan)
    return loss,gradients,gs

def reference(state,pairs):
    """Centralized reference update (single variable per logical parameter)."""
    if not pairs:return state,{'loss':0.}
    loss,gradients,scale_gradient=forward_backward(state,pairs)
    return commit(state,gradients,scale_gradient),{'loss':loss,'gradients':gradients,'scale_gradient':scale_gradient}

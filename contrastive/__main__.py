import argparse,json
from pathlib import Path
import numpy as np
from .pairs import synthetic,read_jsonl
from .state import State
from .schedule import batches
from .engine import Trainer,reference
from .checkpoint import save,load
from .sharing import SharingPlan

def build_plan(args,data):
    if not args.sharing:
        return None
    decl=json.loads(Path(args.sharing).read_text(encoding='utf-8'))
    groups=SharingPlan.groups_from_declaration(decl)
    return SharingPlan(
        len(data[0].left),len(data[0].right),args.hidden,args.embedding,
        groups=groups,owner=decl.get('owner','coordinator'))

def main():
    p=argparse.ArgumentParser(description='Real CPU multiprocess contrastive training')
    p.add_argument('--input');p.add_argument('--pairs',type=int,default=17);p.add_argument('--batch',type=int,default=11)
    p.add_argument('--workers',type=int,default=3);p.add_argument('--steps',type=int,default=2)
    p.add_argument('--hidden',type=int,default=32);p.add_argument('--embedding',type=int,default=16)
    p.add_argument('--seed',type=int,default=21)
    p.add_argument('--sharing',help='JSON declaration of explicit shared logical parameters')
    p.add_argument('--checkpoint');p.add_argument('--restore');args=p.parse_args()
    data=read_jsonl(args.input) if args.input else synthetic(args.pairs,seed=args.seed)
    if not data:raise ValueError('demo requires at least one pair')
    plan=build_plan(args,data)
    state=load(args.restore) if args.restore else State.fresh(len(data[0].left),len(data[0].right),args.hidden,args.embedding,args.seed,sharing=plan)
    reports=[]
    with Trainer(args.workers) as trainer:
        for epoch in range(args.steps):
            for batch in batches(data,args.batch):
                expected,ref=reference(state,batch)
                got,report=trainer.step(state,batch,sharing=plan)
                error=max(float(np.max(np.abs(got.params[k]-expected.params[k]))) for k in got.params)
                if error>1e-11:raise AssertionError('distributed update mismatch')
                reports.append({k:v for k,v in report.items() if k!='gradients'})
                reports[-1].update(step=got.step,parameter_max_abs_error=error)
                state=got
    if args.checkpoint:save(args.checkpoint,state)
    print(json.dumps({'reports':reports,'state_sha256':state.fingerprint(),'sharing':state.effective_plan().to_dict()},indent=2))
if __name__=='__main__':main()

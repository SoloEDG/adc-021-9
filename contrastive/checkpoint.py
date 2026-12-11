import hashlib,json,os,tempfile
from pathlib import Path
import numpy as np
from .state import State
from .sharing import SharingPlan

def save(path,state):
    data=state.payload();body=json.dumps(data,sort_keys=True,allow_nan=False)
    envelope={'format':'adam-v1','sha256':hashlib.sha256(body.encode()).hexdigest(),'state':data}
    path=Path(path);fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=path.name+'.')
    try:
        with os.fdopen(fd,'w') as f:json.dump(envelope,f,sort_keys=True,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def load(path):
    x=json.loads(Path(path).read_text());data=x['state']
    body=json.dumps(data,sort_keys=True,allow_nan=False)
    if x.get('format')!='adam-v1' or x.get('sha256')!=hashlib.sha256(body.encode()).hexdigest():raise ValueError('checkpoint integrity')
    sharing_data=data.pop('sharing',None)
    plan=SharingPlan.from_dict(sharing_data) if sharing_data else None
    for name in ('params','m','v'):data[name]={k:np.asarray(v,dtype=np.float64) for k,v in data[name].items()}
    if not isinstance(data['step'],int) or data['step']<0:raise ValueError('invalid checkpoint step')
    state=State(**data,sharing=plan)
    state.validate()
    return state

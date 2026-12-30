"""New scenario bank. Only pilot perturbation 1 can affect map selection."""
import json,os,hashlib,sqlite3,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import torch as t
from rsi21.profile import profiles
from rsi25.world import episode
from rsi25.run import Planner,encoder,choose,ROOT
from rsi23.evaluate import program

def clip(i):
    # Each stream uses disjoint indices across lineages within a run.
    k=i%100000
    domain=k//10000
    row=k%10000
    return profiles(['magni_train','ethucy_test','magni_test'][domain])[row]

def simulate(job):
    i,j,p=job
    a=[episode(i,j,p,m,clip=clip(i)) for m in ('normal','off')]
    raw=np.array([z[1] for z in a])
    ok=raw[:,0]==0
    u=float(ok.all())+.12*ok.mean()-.2*(raw[:,0]==1).mean()-.05*np.where(ok,raw[:,1],360).mean()/360
    r=dict(u=float(u),J=int(ok.all()),ends=raw[:,0].astype(int).tolist(),ticks=raw[:,1].astype(int).tolist())
    if j==0:r['x']=np.stack([z[0] for z in a]).reshape(72,11).tolist()
    return r

def seal(path,data):
    payload=json.dumps(data,sort_keys=True,allow_nan=False).encode()
    if path.exists() and path.read_bytes()!=payload:raise ValueError(f'Changed inputs: use new RUN ({path})')
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(payload)
    tmp.replace(path)
    path.with_suffix('.sha256').write_text(hashlib.sha256(payload).hexdigest())

def read(path):
    data=path.read_bytes()
    assert hashlib.sha256(data).hexdigest()==path.with_suffix('.sha256').read_text()
    return json.loads(data)

class Bank:
    def __init__(self,out):
        self.db=sqlite3.connect(out/'cache.db')
        self.db.execute('create table if not exists tasks(k text primary key,v text)')
        self.pool=ProcessPoolExecutor(int(os.getenv('WORKERS','4')),mp_context=get_context('spawn'))
        self.calls=0
        self.allowed=set()
    def get(self,jobs):
        jobs=list(jobs)
        assert all(i>=100000 and (j in (0,1,2) or (j==3 and i in self.allowed)) for i,j,p in jobs)
        self.calls+=2*len(jobs)
        keys=[json.dumps(job) for job in jobs]
        data={};missing={}
        for k,job in zip(keys,jobs):
            row=self.db.execute('select v from tasks where k=?',(k,)).fetchone()
            if row:data[k]=json.loads(row[0])
            else:missing[k]=job
        for k,v in zip(missing,self.pool.map(simulate,missing.values())):
            data[k]=v
            self.db.execute('insert into tasks values (?,?)',(k,json.dumps(v)))
        self.db.commit()
        return [data[k] for k in keys]
    def close(self):
        self.pool.shutdown()
        self.db.close()

@t.no_grad()
def ctx(bank,enc,ids,dev):
    x=t.tensor([r['x'] for r in bank.get((i,0,ROOT) for i in ids)],device=dev)
    clips=t.tensor(np.stack([clip(i)[:8] for i in ids]),device=dev)
    return x/x.new_tensor([10,5,5,6,3,5,1,8,10,1,1]),enc.encode(clips)

def root(s,dev):
    net=Planner()
    net.load_state_dict(t.load(f'runs/rsi25/full-{s%5}-11.pt',map_location='cpu',weights_only=True)['model'])
    return net.to(dev).eval()

def layout(s,small):
    start=100000 if small else 200000
    a=start+s*80;b=start+10000+s*60;c=start+20000+s*40
    n,m,v,h=(6,3,3,3) if small else (16,12,12,8)
    return dict(train=list(range(a,a+3*n)),val=list(range(a+48,a+48+v)),
                oldval=list(range(a+60,a+60+v)),natural=list(range(b,b+m)),
                stress=list(range(b+12,b+12+3*m)),retention=list(range(c,c+h)))

def select_maps(bank,s,small):
    sets=layout(s,small)
    screening={}
    for key in ['train','stress']:
        ids=sets[key]
        probes=bank.get((i,1,(p,)) for i in ids for p in (49,1,37))
        u=np.array([r['u'] for r in probes]).reshape(-1,3)
        j=np.array([r['J'] for r in probes]).reshape(-1,3)
        value=np.ptp(j,1)+.25*np.ptp(u,1)
        ix=np.argsort(-value,kind='stable')
        screening[key]=dict(pool=ids,priority=value.tolist())
        if key=='stress':sets[key]=[ids[k] for k in ix[:len(ids)//3]]
        else:sets[key]=[ids[k] for k in ix]
    return sets,screening

def labelled(bank,rows):
    y=bank.get((r['i'],3,program(p)) for r in rows for p in r['trials'])
    return [dict(r,labels=y[5*k:5*k+5]) for k,r in enumerate(rows)]

def prepare(out,small):
    out.mkdir(exist_ok=True,parents=True)
    bank=Bank(out)
    try:
        for s in range(5 if small else 20):
            dest=out/f'scenes-{s}.json'
            if dest.exists() and dest.with_suffix('.sha256').exists():
                read(dest)
                continue
            net=root(s,'cpu');enc=encoder(s%5,'cpu')
            sets,screen=select_maps(bank,s,small)
            rows={}
            for key,ids in sets.items():
                rows[key]=choose(net,bank,ids,ctx(bank,enc,ids,'cpu'),s,'full')
            seal(out/f'pool-{s}.json',dict(screen=screen,sets=sets,rows=rows))
            bank.allowed=set(sets['train']+sets['val']+sets['oldval'])
            for key in ['train','val','oldval']:rows[key]=labelled(bank,rows[key])
            seal(dest,rows)
            print('Prepared',s,bank.calls,flush=True)
    finally:bank.close()

if __name__=='__main__':prepare(Path(sys.argv[1]),sys.argv[2]=='cpu')

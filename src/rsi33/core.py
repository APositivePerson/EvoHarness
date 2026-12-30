"""Map allocation, online rollouts and frozen audit partitions."""
import hashlib,json,os,sys,sqlite3
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import torch as t,numpy as np
from rsi32.scenes import clip,ctx,seal,read
from rsi25.world import episode
from rsi25.run import Planner,ROOT,choose,objective
from rsi31.branches import pack
from rsi23.evaluate import program
from rsi21.motion import Motion

ARMS=('online','static','random','no_behavior','no_guard','no_memory')
def layout(s,small):
    def block(start,n):return list(range(start,start+n))
    # Reserve separate trajectory indices for the CPU pilot.
    a=(301600+43*s) if small else (400000+80*s)
    b=312000+80*s if small else 410000+80*s
    c=320700+32*s if small else 420000+32*s
    g=3 if small else 8
    spec=dict(warm=block(a,4 if small else 8),
                motion=block(a+(27 if small else 64),16),
                train=[block(a+8+7*i,3 if small else 4) for i in range(g)],
                gate=[block(a+12+7*i,1 if small else 3) for i in range(g)],
                transfer=block(b,2 if small else 12),natural=block(b+12,2 if small else 12),
                learn=block(b+24,3 if small else 6),probe=block(b+32,3 if small else 16),
                monitor=block(b+48,3 if small else 16),old=block(c,2 if small else 8))

    # Remove exact duplicate ETH windows before formal training or evaluation.
    if not small:
        dup=[410347,410618,410501,410684,410690,410812,410820,410844,410916,410919,411447]
        swap={x:411600+n for n,x in enumerate(dup)}
        for k in ('natural','transfer','monitor','learn','probe'):
            spec[k]=[swap.get(i,i) for i in spec[k]]
    return spec

def simulate(job):
    i,j,p=job
    a=[episode(i,j,p,m,clip=clip(i)) for m in ('normal','off')]
    raw=np.array([r[1] for r in a])
    ok=raw[:,0]==0
    u=float(ok.all())+.12*ok.mean()-.2*(raw[:,0]==1).mean()-.05*np.where(ok,raw[:,1],360).mean()/360
    r=dict(u=float(u),J=int(ok.all()),ends=raw[:,0].astype(int).tolist(),ticks=raw[:,1].astype(int).tolist())
    if j==0:r['x']=np.stack([v[0] for v in a]).reshape(72,11).tolist()
    if j==3 and i%100000<10000:
        # Desired speed, base displacement and heading, padded after termination.
        traj=np.stack([v[0] for v in a])
        r['behavior']=np.stack([traj[:,:,6],traj[:,:,0]/10,traj[:,:,1]/5,
                                 np.sin(traj[:,:,2])*traj[:,:,10],traj[:,:,10]],-1).round(5).tolist()
    return r

class Bank:
    def __init__(self,out):
        self.pool=ProcessPoolExecutor(int(os.getenv('WORKERS','4')),mp_context=get_context('spawn'))
        self.db=sqlite3.connect(out/'physics.db')
        self.db.execute('create table if not exists sim(k text primary key,v text)')
        self.allowed=set()
        self.reveal=set()
        self.calls=0
    def get(self,jobs):
        jobs=list(jobs)
        if any(i not in self.allowed or j not in range(4) or (j==3 and i not in self.reveal) for i,j,p in jobs):
            raise ValueError('Map or evaluation perturbation outside current stage')
        self.calls+=2*len(jobs)
        keys=[json.dumps(q) for q in jobs]
        data={};miss={}
        for k,q in zip(keys,jobs):
            hit=self.db.execute('select v from sim where k=?',(k,)).fetchone()
            if hit:data[k]=json.loads(hit[0])
            else:miss[k]=q
        for k,r in zip(miss,self.pool.map(simulate,miss.values())):
            data[k]=r
            self.db.execute('insert into sim values (?,?)',(k,json.dumps(r)))
        self.db.commit()
        return [data[k] for k in keys]
    def close(self):
        self.pool.shutdown()
        self.db.close()

def digest(state):
    return hashlib.sha256(b''.join(v.detach().cpu().contiguous().numpy().tobytes() for v in state.values())).hexdigest()

def save(path,obj):
    tmp=path.with_suffix('.tmp')
    t.save(obj,tmp)
    tmp.replace(path)

def collect(net,bank,ids,context,seed,mode='full',source=None):
    start=bank.calls
    rows=choose(net,bank,ids,context,seed,mode,train=True,source=net if source is None else source)
    y=bank.get((r['i'],3,p) for r in rows for p in r['trials'])
    for k,r in enumerate(rows):r['labels']=y[5*k:5*k+5]
    assert bank.calls-start==30*len(ids)
    return rows

def fit_root(path,s,small,bank):
    seed=330000+s
    t.manual_seed(seed)
    spec=layout(s,small)
    bank.allowed=bank.reveal=set(spec['warm'])
    motion=Motion()
    clips=t.tensor(np.stack([clip(i) for i in spec['motion']]))
    opt=t.optim.AdamW(motion.parameters(),lr=.0004)
    for _ in range(6 if small else 30):
        y=motion(clips[:,:8])[0]
        loss=(y-clips[:,8:]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    motion.eval()
    net=Planner().eval()
    before=digest(net.state_dict())
    c=ctx(bank,motion,spec['warm'],'cpu')
    rows=collect(net,bank,spec['warm'],c,s)
    batch=pack(rows,c,'cpu')
    opt=t.optim.AdamW(net.parameters(),lr=.0006)
    losses=[]
    for _ in range(5 if small else 24):
        L=objective(net.train(),batch[:-1],'full')[0]
        opt.zero_grad()
        L.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(L.item())
    save(path,dict(s=s,seed=seed,before=before,model=net.state_dict(),motion=motion.state_dict(),
                   rows=rows,loss=losses,motion_loss=loss.item(),spec=spec))

def load_root(path,dev):
    a=t.load(path,map_location='cpu',weights_only=True)
    net=Planner()
    net.load_state_dict(a['model'])
    motion=Motion()
    motion.load_state_dict(a['motion'])
    return a,net.to(dev).eval(),motion.to(dev).eval()

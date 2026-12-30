"""Fixed-pool paired replay interventions. No test-query access."""
import argparse, hashlib, json, sqlite3
from pathlib import Path
import numpy as np
import torch as t
from rsi25.run import arms, Planner, encoder, verify, tokens, ROOT
from rsi25.model import context

BASE=Path('runs/rsi25')
OUT=Path('runs/rsi30')
H=(1,2,4,8)

class Frozen:
    def __init__(self):
        self.dbs=[sqlite3.connect(f'file:{p}/physics.db?mode=ro',uri=True) for p in (BASE,OUT)]
    def get(self,jobs):
        rows=[]
        for job in jobs:
            i,j,p=job
            assert j==0 and i<512 and p==ROOT
            row=self.dbs[int(i>=432)].execute('select v from outcomes where k=?',(json.dumps(job),)).fetchone()
            if not row: raise ValueError(f'Missing diagnostic {job}')
            rows.append(json.loads(row[0]))
        return rows

@t.no_grad()
def encode_rows(net,rows,ctx,device):
    code=t.tensor([[tokens(q) for q in r['trials']] for r in rows],device=device)
    z=net(*ctx,code)[2]
    e=t.tensor([r['evidence'] for r in rows],device=device)
    y=t.tensor([[a['u'] for a in r['labels']] for r in rows],device=device)
    j=t.tensor([[a['J'] for a in r['labels']] for r in rows],device=device)
    return z,e,y,j

def forward(params,z,e):
    w,b,u,c,v,d=params
    def linear(a,W,B):
        return (a.flatten(1,2)@W.transpose(1,2)+B[:,None]).view(*a.shape[:3],-1)
    heads=linear(z,w,b)
    verifier=linear(t.nn.functional.gelu(linear(t.cat([z,e],-1),u,c)),v,d).squeeze(-1)
    return heads,verifier

def branch(net,train,panel,schedule,steps):
    # Each leading dimension is a separate optimizer, sharing no gradients.
    n=schedule.shape[1]
    params=[t.nn.Parameter(p.detach().repeat(n,*([1]*p.ndim)))
            for p in [*net.head.parameters(),*net.verify.parameters()]]
    results=[]
    for g,idx in enumerate(schedule,1):
        opt=t.optim.AdamW(params,lr=.0008,foreach=False)
        z,e,y,_=[a[idx] for a in train]
        for _ in range(steps):
            h,v=forward(params,z,e)
            loss=(h-y[...,None]).square().mean((1,2,3))+(v-y).square().mean((1,2))
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            opt.step()
        if g in H:
            with t.no_grad():
                z,e,y,j=[a.expand(n,*a.shape) for a in panel]
                h,v=forward(params,z,e)
                score=.25*(h.mean(-1)+v)+.5*e[...,:2].mean(-1)
                choice=score.argmax(-1,keepdim=True)
                results.append(t.stack([((score/.12).softmax(-1)*y).sum(-1).mean(1),
                    y.gather(2,choice).mean((1,2)),j.gather(2,choice).float().mean((1,2))],-1))
    return t.stack(results,1)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--repeats',type=int,default=1)
    ap.add_argument('--steps',type=int,default=2)
    ap.add_argument('--dose',type=int,choices=[1,8],default=1)
    ap.add_argument('--out',default='pilot')
    a=ap.parse_args()
    assert min(a.steps,a.repeats)>0
    device=a.device
    if device=='cuda' and not t.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch_seed=3001
    t.manual_seed(torch_seed)
    out=OUT/a.out
    out.mkdir(exist_ok=True,parents=True)
    verify(BASE,5)
    print('Verified 480 logs, weights and rollbacks',flush=True)
    bank=Frozen()
    panel=json.loads((OUT/'panel.json').read_text())
    assert [r['i'] for r in panel]==list(range(432,512))
    digest=hashlib.sha256()
    for f in [Path(__file__), OUT/'panel.json']+sorted(BASE.glob('*-*-*.pt'))+sorted(BASE.glob('*-*-*.json')):
        digest.update(f.read_bytes())
    cfg=dict(vars(a),digest=digest.hexdigest(),horizons=list(H),torch=str(t.__version__))
    meta=out/'config.json'
    if meta.exists() and json.loads(meta.read_text())!=cfg: raise ValueError('Changed inputs: use new --out')
    meta.write_text(json.dumps(cfg,indent=2))
    net=Planner().to(device).eval()
    for s in range(5):
        split=min(2,max(0,s-2))
        test=panel[:48] if split==0 else panel[48:64] if split==1 else panel[64:]
        enc=encoder(s,device)
        ctx=context(bank,enc,list(range(288)),device)
        test_ctx=context(bank,enc,[r['i'] for r in test],device)
        for arm in arms:
            target=out/f'{arm}-{s}.npz'
            if target.exists():continue
            records=[]
            for g in range(12):
                stem=BASE/f'{arm}-{s}-{g}'
                state=t.load(stem.with_suffix('.pt'),map_location='cpu',weights_only=True)
                net.load_state_dict(state['model'])
                rows=json.loads(stem.with_suffix('.json').read_text())['train']
                assert [r['i'] for r in rows]==list(range(24*g,24*g+24))
                rows=rows[6*split:6*split+6]+rows[18:]
                ids=[r['i'] for r in rows]
                train=encode_rows(net,rows,[x[ids] for x in ctx],device)
                probe=encode_rows(net,test,test_ctx,device)
                z,e,y,j=train
                with t.no_grad():
                    _,mu,sd,_=net.utility(z)
                    pred=net.verify(t.cat([z,e],-1)).squeeze(-1)
                    features=t.cat([z,e,y[...,None],j[...,None],mu[...,None],sd[...,None],pred[...,None]],-1)
                rng=np.random.default_rng(torch_seed+g)
                schedules=[]
                for rep in range(a.repeats):
                    common=rng.integers(6,12,(8,1,5))
                    ref=int(common[0,0,0])
                    common[0,0,1:]=rng.choice([k for k in range(6,12) if k!=ref],4,replace=False)
                    schedule=np.repeat(common,7,axis=1)
                    schedule[:a.dose,:6,0]=np.arange(6)
                    schedule[:a.dose,6,0]=ref
                    schedules.append(schedule)
                sch=t.tensor(np.concatenate(schedules,axis=1),device=device)
                scores=branch(net,train,probe,sch,a.steps).view(a.repeats,7,4,3)
                if g==0 and arm=='full':
                    same=branch(net,train,probe,sch[:,[0,0]],a.steps)
                    t.testing.assert_close(same[0],same[1],atol=1e-6,rtol=0)
                    t.testing.assert_close(same[0],scores[0,0],atol=2e-5,rtol=0)
                assert t.isfinite(scores).all()
                records.append((features[:6].cpu().numpy(),scores.cpu().numpy(),sch.cpu().numpy(),np.array(ids)))
            tmp=target.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**dict(zip(['x','scores','schedule','maps'],map(np.stack,zip(*records)))))
            tmp.replace(target)
            print(target,flush=True)

if __name__=='__main__':main()

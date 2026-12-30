"""Replay a whole Planner for eight updates of its training distribution."""
from rsi23.evaluate import program
import sys, json, hashlib, os, copy
from pathlib import Path
import numpy as np
import torch as t
from torch.nn import functional as F
from rsi25.run import Planner, arms, encoder, context, tokens, encode, objective, choose, verify
from rsi30.generate import BASE, Frozen
from .panel import Restricted, ids, commit

def pack(rows,ctx,dev):
    def tensor(x): return t.tensor(x,device=dev)
    return (*ctx,tensor([[tokens(q) for q in r['trials']] for r in rows]),
            tensor([r['evidence'] for r in rows]),
            tensor([[v['u'] for v in r['labels']] for r in rows]),
            tensor([[encode(q) for q in r['trials'][1:]] for r in rows]),
            tensor([[len(q)==3 for q in r['trials'][1:]] for r in rows]),
            tensor([[v['J'] for v in r['labels']] for r in rows]).float())

@t.no_grad()
def score(net,batch):
    x,m,c,e,y,_,_,j=batch
    z=net(x,m,c)[2]
    _,mu,sd,_=net.utility(z)
    v=net.verify(t.cat([z,e],-1)).squeeze(-1)
    rank=.25*(mu+v)+.5*e[...,:2].mean(-1)
    return rank,mu,sd,z

@t.no_grad()
def features(net,batch):
    rank,mu,sd,z=score(net,batch)
    _,_,_,e,y,_,_,j=batch
    top,idx=rank.topk(2)
    gap=top[:,0]-top[:,1]
    regret=y.max(1).values-y.gather(1,idx[:,:1]).flatten()
    disagreement=(e[:,:,0]-e[:,:,1]).abs().mean(1)
    boundary=t.stack([gap,(-gap/.1).exp(),regret,regret*(-gap/.1).exp(),disagreement],1)
    signals=t.stack([j.mean(1),y.mean(1),y.std(1),e[:,:,2:].mean((1,2)),
                     (mu-y).abs().mean(1),sd.mean(1),j.std(1)],1)
    return t.cat([signals,boundary,z.mean(1)],1).cpu().numpy()

@t.no_grad()
def evaluate(net,batch):
    rank,_,_,_=score(net,batch)
    j,y=batch[-1],batch[4]
    idx=rank.argmax(1,keepdim=True)
    return t.cat([j.gather(1,idx),y.gather(1,idx),
                  ((rank/.12).softmax(-1)*y).sum(1,keepdim=True),idx.float()],1).cpu().numpy()

def update(net,batch,opt):
    opt.zero_grad(set_to_none=True)
    loss,_=objective(net,batch[:-1],'full')
    # Supervise legacy value and similarity heads as well as the active Planner.
    val,key,_=net(*batch[:3])
    y=batch[4]
    affinity=t.exp(-2*(y[:,:,None]-y[:,None,:]).abs())
    loss=loss+.05*(F.mse_loss(val,y)+F.mse_loss(key@key.transpose(1,2),affinity))
    loss.backward()
    assert all(p.grad is not None for p in net.parameters())
    t.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return loss.detach()

def run(out,small):
    dev='cpu' if small else 'cuda'
    if not small and not t.cuda.is_available(): raise RuntimeError('CUDA required')
    steps=int(os.getenv('STEPS','1' if small else '4'))
    assert steps>0
    verify(BASE,5)
    payload=(out/'panel.json').read_bytes()
    assert hashlib.sha256(payload).hexdigest()==(out/'panel.sha256').read_text()
    panel=json.loads(payload)
    assert [r['i'] for r in panel]==sum([ids(s,small) for s in range(5)],[])
    digest=hashlib.sha256(payload)
    for path in sorted([Path(__file__),Path('rsi31/panel.py'),*Path('rsi25').glob('*.py'),
                         *BASE.glob('*-*-*.pt'),*BASE.glob('*-*-*.json')]):
        digest.update(path.read_bytes())
    commit(out/'design.json',dict(small=small,device=dev,steps=steps,digest=digest.hexdigest(),
                                   torch=str(t.__version__)))
    bank=Restricted(out,int(os.getenv('WORKERS','4')))
    bank.allowed=set(sum([ids(s,small)+ids(s,small,True) for s in range(5)],[]))
    old=Frozen()
    cases=['full'] if small else arms
    gens=[0,5,11] if small else range(12)
    try:
        for s in range(5):
            enc=encoder(s,dev)
            history=context(old,enc,list(range(288)),dev)
            maps=ids(s,small)
            probe=pack([r for r in panel if r['i'] in maps],context(bank,enc,maps,dev),dev)
            free=ids(s,small,True)
            fctx=context(bank,enc,free,dev)
            for arm in cases:
                for g in gens:
                    name=f'{arm}-{s}-{g}'
                    dst=out/(name+'.npz')
                    if dst.exists():continue
                    state=t.load(BASE/(name+'.pt'),map_location='cpu',weights_only=True)['model']
                    original=Planner().to(dev)
                    original.load_state_dict(state)
                    original.eval()
                    rows=json.loads((BASE/(name+'.json')).read_text())['train']
                    rows=rows[4*s:4*s+4]+rows[20:24]
                    keys=[r['i'] for r in rows]
                    assert keys==[24*g+i for i in [*range(4*s,4*s+4),20,21,22,23]]
                    batch=pack(rows,[a[keys] for a in history],dev)
                    feat=features(original,batch)[:4]
                    scores=[];losses=[];plans=[];changes=[]
                    initial=evaluate(original,probe)
                    for b in range(4):
                        net=copy.deepcopy(original)
                        t.manual_seed(310000+s*100+g)
                        trace=[];loss=[]
                        for h in range(8):
                            net.train()
                            opt=t.optim.AdamW(net.parameters(),lr=.0004)
                            for k in range(steps):
                                # Position zero always belongs to the inner update.
                                perm=np.random.default_rng(31000+g*1000+h*steps+k).permutation(4)+4
                                idx=t.tensor([b,*perm],device=dev)
                                loss.append(update(net,tuple(a[idx] for a in batch),opt))
                            net.eval()
                            if h+1 in (1,2,4,8):trace.append(evaluate(net,probe))
                        scores.append(trace)
                        losses.append(t.stack(loss).cpu().numpy())
                        changes.append([float((p.detach()-dict(original.named_parameters())[n].detach()).abs().sum())
                                        for n,p in net.named_parameters() if n in
                                        ('sensor.weight_ih_l0','joint.0.weight','ar.layers.0.linear1.weight',
                                         'out.weight','head.weight','verify.0.weight','acquire.0.weight')])
                        if arm=='full' and g==11:
                            plans.append(choose(net,bank,free,fctx,s,'full'))
                    assert np.all(np.array(changes)>0) and np.isfinite(losses).all()
                    if plans:commit(out/f'free-{s}.json',plans)
                    tmp=dst.with_suffix('.tmp.npz')
                    np.savez_compressed(tmp,x=feat,score=scores,initial=initial,loss=losses,
                                        changes=changes,keys=keys,seed=s,g=g,arm=arm)
                    tmp.replace(dst)
                    print(name,flush=True)
        # Only expose fresh rollout outcomes after all proposals have been committed.
        bank.sealed=True
        results=[]
        for s in range(5):
            path=out/f'free-{s}.json'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==path.with_suffix('.sha256').read_text()
            plans=json.loads(path.read_text())
            assert all([r['i'] for r in q]==ids(s,small,True) for q in plans)
            results.append([bank.get((r['i'],3,program(r['chosen'])) for r in branch) for branch in plans])
        commit(out/'fresh.json',results)
        print('PASS',len(cases)*5*len(gens),'paired groups',flush=True)
    finally:bank.close()

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2]=='cpu')

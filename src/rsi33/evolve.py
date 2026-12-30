"""Current editor -> new program trials -> update -> promotion -> next collection."""
import copy
from torch.nn import functional as F
from .core import *
from rsi32.scenes import labelled

def rank(net,b):
    z=net(*b[:3])[2]
    v=net.verify(t.cat([z,b[3]],-1)).squeeze(-1)
    return .25*(net.utility(z)[1]+v)+.5*b[3][:,:,:2].mean(-1)

def behavior(net,b,traces):
    # Soft execution over five measured trajectories, two response modes.
    weights=(rank(net,b)/.12).softmax(-1)
    return t.einsum('bi,bimtd->bmtd',weights,traces)

def learn(start,teacher,current,replay,anchor,traces,steps,arm,seed):
    t.manual_seed(seed)
    net=copy.deepcopy(start).train()
    for block in net.modules():
        if isinstance(block,t.nn.GRU):block.flatten_parameters()
    opt=t.optim.AdamW(net.parameters(),lr=.0005)
    with t.no_grad():target=behavior(teacher,anchor,traces)
    logs=[]
    for step in range(steps):
        idx=t.arange(2,device=traces.device)+2*step
        source=current if arm=='no_memory' else replay
        idx=idx%len(source[0])
        batch=tuple(t.cat([a,b[idx]]) for a,b in zip(current,source))
        loss=objective(net,batch[:-1],'full')[0]
        kd=F.mse_loss(behavior(net,anchor,traces),target)
        total=loss+float(arm!='no_behavior')*2*kd
        opt.zero_grad(set_to_none=True)
        total.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        logs.append(t.stack([total.detach(),kd.detach()]))
    return net.eval(),t.stack(logs).cpu().tolist()

@t.no_grad()
def performance(net,b):
    q=rank(net,b)
    pick=q.argmax(1,keepdim=True)
    return dict(success=b[-1].gather(1,pick).flatten().int().tolist(),
                utility=b[4].gather(1,pick).mean().item(),
                soft=((q/.12).softmax(1)*b[4]).sum(1).mean().item())

def improve(a,b):
    gap=sum(b['success'])-sum(a['success'])
    du=b['utility']-a['utility']
    return gap>0 or (gap==0 and (du>1e-6 or (abs(du)<=1e-6 and b['soft']>a['soft']+1e-6)))

def prepare(bank,enc,rows,dev):
    return pack(rows,ctx(bank,enc,[r['i'] for r in rows],dev),dev)

def run(out,roots,small):
    dev='cpu' if small else 'cuda'
    steps=1 if small else 4
    records=read(roots/'roots.json')
    assert len(records)==(3 if small else 20)
    bank=Bank(out)
    try:
        for s,rec in enumerate(records):
            f=roots/f'root-{s}.pt'
            assert hashlib.sha256(f.read_bytes()).hexdigest()==rec['sha256']
            a,initial,enc=load_root(f,dev)
            maps=a['spec']
            assert maps==layout(s,small)
            bank.allowed=bank.reveal=set(maps['warm']+sum(maps['train']+maps['gate'],[]))
            anchor=prepare(bank,enc,a['rows'],dev)
            traces=t.tensor([[y['behavior'] for y in r['labels']] for r in a['rows']],device=dev)
            anchor_j=performance(initial,anchor)['success']
            for g,(ids,valid) in enumerate(zip(maps['train'],maps['gate']),1):
                c=ctx(bank,enc,ids,dev)
                cv=ctx(bank,enc,valid,dev)
                check=choose(initial,bank,valid,cv,s,'full')
                test=pack(labelled(bank,check),cv,dev)
                for arm in ARMS:
                    prefix=out/f'{s}-{arm}-{g}'
                    if prefix.with_suffix('.sha256').exists():
                        read(prefix.with_suffix('.json'))
                        continue
                    prev=out/f'{s}-{arm}-{g-1}.pt'
                    net=copy.deepcopy(initial)
                    if g>1:net.load_state_dict(t.load(prev,weights_only=True,map_location='cpu'))
                    # Static still sees new maps, but all its trial programs come from G0.
                    producer=initial if arm=='static' else net
                    mode='random_support' if arm=='random' else 'full'
                    rows=collect(producer,bank,ids,c,s,mode)
                    batch=pack(rows,c,dev)
                    replay=anchor
                    if g>1:
                        old=read((out/f'{s}-{arm}-{g-1}.json'))['rows']
                        # Replay the most informative earlier failures first, even after rejection.
                        old.sort(key=lambda r:max(y['u'] for y in r['labels'])-r['labels'][0]['u'],reverse=True)
                        past=prepare(bank,enc,old,dev)
                        replay=tuple(t.cat([v,w]) for v,w in zip(past,anchor))
                    new,loss=learn(net,initial,batch,replay,anchor,traces,steps,arm,3300000+s*100+g)
                    before=performance(net,test);after=performance(new,test)
                    old_j=performance(new,anchor)['success']
                    lost=sum(x>y for x,y in zip(anchor_j,old_j))
                    accept=arm=='no_guard' or (not lost and improve(before,after))
                    deploy=new if accept else net
                    state=deploy.state_dict()
                    save(prefix.with_suffix('.pt'),state)
                    seal(prefix.with_suffix('.json'),dict(root=s,g=g,arm=arm,rows=rows,
                         source=digest(producer.state_dict()),before=digest(net.state_dict()),
                         candidate=digest(new.state_dict()),deployed=digest(state),accepted=accept,
                         validation=valid,old=before,new=after,loss=loss,lost=lost,
                         trials=32*len(ids)+32*len(valid),anchor=old_j))
                print('root',s,'round',g,'online accepted',read(out/f'{s}-online-{g}.json')['accepted'],flush=True)
    finally:bank.close()

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='cpu')

"""Blind evaluation: fit is finished, proposals committed before query j=3."""
import copy
from rsi23.editor import tokens
from .evolve import learn,rank,prepare
from .core import *

def trial(net,bank,ids,c,s,parent=ROOT):
    n=bank.calls
    rows=choose(net,bank,ids,c,s,'full',parent)
    assert bank.calls-n==20*len(ids)
    return [r['chosen'] for r in rows]

@t.no_grad()
def monitor(net,b):
    return rank(net,b).argmax(1).tolist()

def plan(out,roots,small,bank):
    num=3 if small else 20
    for s in range(num):
        f=out/f'plan-{s}.json'
        if f.exists() and f.with_suffix('.sha256').exists():
            read(f);continue
        a,start,enc=load_root(roots/f'root-{s}.pt','cpu')
        spec=a['spec'];G=len(spec['train'])
        # Neighboring root supplies one successful-if-available non-parent trial.
        donor=(s+1)%num
        log=read(out/f'{donor}-online-{G}.json')
        options=[(label['u'],p) for r in log['rows'] for label,p in zip(r['labels'][1:],r['trials'][1:])]
        foreign=program(max(options,key=lambda pair:pair[0])[1])
        panels=['natural','old','transfer','probe','monitor','learn']
        bank.allowed=set(sum([spec[k] for k in panels],[]))
        bank.reveal=set(spec['learn'])
        c={k:ctx(bank,enc,spec[k],'cpu') for k in panels}
        local=collect(start,bank,spec['learn'],c['learn'],s)
        lesson=pack(local,c['learn'],'cpu')
        fixed=choose(start,bank,spec['monitor'],c['monitor'],s,'full')
        # The monitor only needs support trials, no outcome labels.
        e=t.tensor([r['evidence'] for r in fixed])
        codes=t.tensor([[tokens(p) for p in r['trials']] for r in fixed])
        b=(*c['monitor'],codes,e)
        order={}
        for name in ('frozen',*ARMS):
            net=copy.deepcopy(start)
            hist=[monitor(net,b)]
            if name!='frozen':
                for g in range(1,G+1):
                    net.load_state_dict(t.load(out/f'{s}-{name}-{g}.pt',map_location='cpu',weights_only=True))
                    hist.append(monitor(net,b))
            else:hist*=G+1
            entry=dict(history=hist)
            for k in ('natural','old','transfer','probe'):
                entry[k]=trial(net,bank,spec[k],c[k],s,foreign if k=='transfer' else ROOT)
            # Identical new lesson, optimizer seed and number of steps for every editor.
            adapted=copy.deepcopy(net).train()
            opt=t.optim.AdamW(adapted.parameters(),lr=.0005)
            t.manual_seed(530000+s)
            for step in range(2 if small else 8):
                loss=objective(adapted,lesson[:-1],'full')[0]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                t.nn.utils.clip_grad_norm_(adapted.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            entry['post']=trial(adapted.eval(),bank,spec['probe'],c['probe'],s)
            order[name]=entry
        seal(f,dict(spec=spec,donor=donor,foreign=foreign,plans=order,
                    fixed=[r['trials'] for r in fixed],lesson=local))
        print('locked',s,flush=True)
    seal(out/'lock.json',[(out/f'plan-{s}.sha256').read_text() for s in range(num)])

def query(out,bank):
    for s,h in enumerate(read(out/'lock.json')):
        assert h==(out/f'plan-{s}.sha256').read_text()
        record=read(out/f'plan-{s}.json')
        spec=record['spec']
        bank.allowed=bank.reveal=set(sum([spec[k] for k in ['monitor','natural','transfer','old','probe']],[]))
        jobs=[]
        for i,ps in zip(spec['monitor'],record['fixed']):
            jobs.extend((i,3,program(p)) for p in ps)
        for arm,plan in record['plans'].items():
            for k in ('natural','old','transfer','probe','post'):
                ids=spec['probe' if k=='post' else k]
                assert len(ids)==len(plan[k])
                jobs.extend((i,3,program(p)) for i,p in zip(ids,plan[k]))
        results=iter(bank.get(jobs))
        fix=[[next(results) for _ in range(5)] for i in spec['monitor']]
        answer={}
        for arm,p in record['plans'].items():
            row={'history':[[r[i] for r,i in zip(fix,choices)] for choices in p['history']]}
            for k in ('natural','old','transfer','probe','post'):
                row[k]=[next(results) for _ in p[k]]
            answer[arm]=row
        seal(out/f'test-{s}.json',answer)
        print('scored',s,flush=True)

if __name__=='__main__':
    out=Path(sys.argv[1]);bank=Bank(out)
    try:
        plan(out,Path(sys.argv[2]),sys.argv[3]=='cpu',bank)
        query(out,bank)
    finally:bank.close()

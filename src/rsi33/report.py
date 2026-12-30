"""Reconstruct inheritance and re-simulate locked terminal decisions."""
import csv
from collections import Counter
from .evolve import improve
from .core import *

def flips(ds):
    counts=Counter({0:1})
    for d in ds:
        nxt=Counter()
        for x,n in counts.items():
            for sign in (-1,1):nxt[x+sign*d]+=n
        counts=nxt
    return sum(n for x,n in counts.items() if abs(x)>=abs(sum(ds)))/2**len(ds)

def write(out,name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def run(out,roots,small):
    records=read(roots/'roots.json')
    lock=read(out/'lock.json')
    assert len(records)==len(lock)==(3 if small else 20)
    rows=[];history=[];jobs={}
    keys=('natural','old','transfer','probe','post')
    for s,rec in enumerate(records):
        assert lock[s]==(out/f'plan-{s}.sha256').read_text()
        plan=read(out/f'plan-{s}.json')
        test=read(out/f'test-{s}.json')
        spec=layout(s,small)
        assert plan['spec']==spec and plan['donor']==(s+1)%len(records)
        for arm in ('frozen',*ARMS):
            prev=rec['model'];accepted=changed=budget=0
            if arm!='frozen':
                for g,ids in enumerate(spec['train'],1):
                    path=out/f'{s}-{arm}-{g}.json'
                    r=read(path)
                    assert [x['i'] for x in r['rows']]==ids
                    assert r['before']==prev and r['source']==(rec['model'] if arm=='static' else prev)
                    assert r['accepted']==(arm=='no_guard' or (not r['lost'] and improve(r['old'],r['new'])))
                    assert r['trials']==32*(len(ids)+len(spec['gate'][g-1]))
                    budget+=r['trials'];accepted+=r['accepted'];changed+=r['source']!=rec['model']
                    prev=r['candidate'] if r['accepted'] else prev
                    assert prev==r['deployed']==digest(t.load(path.with_suffix('.pt'),map_location='cpu',weights_only=True))
            a=test[arm];p=plan['plans'][arm]
            row=dict(root=s,arm=arm,accepted=accepted,nonroot_collection=changed,episodes=budget)
            for k in keys:
                ids=spec['probe' if k=='post' else k]
                assert len(ids)==len(a[k])==len(p[k])
                row[k]=sum(y['J'] for y in a[k])
                for i,pr,y in zip(ids,p[k],a[k]):
                    job=(i,3,program(pr))
                    assert jobs.setdefault(job,y)==y
            row['gain']=row['post']-row['probe']
            rows.append(row)
            assert len(a['history'])==len(spec['train'])+1
            for g,ys in enumerate(a['history']):
                assert len(ys)==len(spec['monitor'])
                history.append(dict(root=s,arm=arm,g=g,success=sum(y['J'] for y in ys)))
                for i,ps,j,y in zip(spec['monitor'],plan['fixed'],p['history'][g],ys):
                    assert jobs.setdefault((i,3,program(ps[j])),y)==y
    with ProcessPoolExecutor(int(os.getenv('WORKERS','4'))) as pool:
        for job,y in zip(jobs,pool.map(simulate,jobs,chunksize=8)):
            assert jobs[job]==y,job
    print('uncached paired simulations verified',len(jobs))
    write(out,'roots.csv',rows);write(out,'history.csv',history)
    totals=[];contrasts=[]
    for arm in ('frozen',*ARMS):
        subset=[r for r in rows if r['arm']==arm]
        result=dict(arm=arm,**{k:sum(x[k] for x in subset) for k in subset[0] if k not in ('root','arm')})
        totals.append(result);print(result)
        if arm!='online':
            d=[x['gain']-y['gain'] for x,y in zip([r for r in rows if r['arm']=='online'],subset)]
            contrasts.append(dict(reference=arm,delta_pp=100*sum(d)/len(d)/len(spec['probe']),
                positive=sum(x>0 for x in d),negative=sum(x<0 for x in d),p_raw=flips(d)))
    print('primary',contrasts[0])
    write(out,'metrics.csv',totals);write(out,'contrasts.csv',contrasts)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='cpu')

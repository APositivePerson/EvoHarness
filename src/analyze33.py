from rsi33.report import *
out=Path('runs/rsi33/gpu01')
roots=Path('runs/rsi33/formal20')
records=read(roots/'roots.json')
assert len(records)==20 and len(list(out.glob('*.pt')))==960
for k in ['init','model','motion','seed']:assert len(set(x[k] for x in records))==20
seen=set();diff=0
tests=[]
for s,r in enumerate(records):
    f=roots/f'root-{s}.pt'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256']
    d,net,m=load_root(f,'cpu')
    assert digest(net.state_dict())==r['model'] and digest(m.state_dict())==r['motion']
    plan=read(out/f'plan-{s}.json')
    assert plan['spec']==d['spec']==layout(s,False)
    for k,v in d['spec'].items():
        for i in (sum(v,[]) if k in ('train','gate') else v):
            h=clip(i).tobytes()
            assert h not in seen
            seen.add(h)
    for g in range(1,9):
        logs=[read(out/f'{s}-{a}-{g}.json') for a in ARMS]
        assert all(len(x['loss'])==4 for x in logs)
        diff+=sum(set(map(program,x['trials']))!=set(map(program,y['trials'])) for x,y in zip(logs[0]['rows'],logs[1]['rows']))
    tests.append(read(out/f'test-{s}.json'))
print('roots 20 windows',len(seen),'changed unordered pools',diff,'of 640')
def data(a,k):
    return np.array([[v['J'] for v in x[a][k]] for x in tests])
def hist(a):
    return np.array([[sum(v['J'] for v in ys) for ys in x[a]['history']] for x in tests])
for a in ('frozen',*ARMS):
    h=hist(a)
    z=data(a,'post')-data(a,'probe')
    print(a,h.sum(0),'lesson repairs/losses',sum((z==1).flat),sum((z==-1).flat))
rows=[]
def compare(ref,k,z,n):
    d=z.sum(1)
    ci=np.percentile(np.random.default_rng(330).choice(d,(50000,20)).mean(1)*100/n,[2.5,97.5])
    rows.append(dict(reference=ref,panel=k,net=int(d.sum()),pp=d.mean()*100/n,lower=ci[0],upper=ci[1],p=flips(d.tolist()),positive=int((d>0).sum()),negative=int((d<0).sum())))
for a in ('frozen','static','random','no_behavior','no_guard','no_memory'):
    for k in ('natural','old','lesson'):
        def metric(b):return data(b,'post')-data(b,'probe') if k=='lesson' else data(b,k)
        z=metric('online')-metric(a)
        compare(a,k,z,z.shape[1])
h=hist('online')
compare('G0','G8',(h[:,8]-h[:,0])[:,None],16)
print('monotone + gain',sum((np.diff(h)>=0).all(1)&(h[:,8]>h[:,0])))
write(out.parent,'paired33.csv',rows)

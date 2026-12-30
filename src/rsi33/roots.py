from .core import *

def run(out,small):
    out.mkdir(parents=True,exist_ok=True)
    n=3 if small else 20
    bank=Bank(out)
    try:
        records=[];seen=set();windows=set()
        for s in range(n):
            spec=layout(s,small)
            for k,block in spec.items():
                for i in (sum(block,[]) if k in ('train','gate') else block):
                    assert i not in seen and clip(i).shape==(20,2)
                    seen.add(i)
                    h=hashlib.sha256(clip(i).tobytes()).hexdigest()
                    assert h not in windows,(s,k,i)
                    windows.add(h)
            path=out/f'root-{s}.pt'
            if not path.exists():fit_root(path,s,small,bank)
            d,net,motion=load_root(path,'cpu')
            assert d['s']==s and spec==d['spec'] and d['before']!=digest(d['model'])
            records.append(dict(seed=d['seed'],init=d['before'],model=digest(d['model']),motion=digest(d['motion']),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            print('root',s,records[-1]['model'][:12],flush=True)
        assert all(len(set(x[k] for x in records))==n for k in ('init','model','motion'))
        seal(out/'roots.json',records)
        print('PASS independent roots',n,flush=True)
    finally:bank.close()
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2]=='cpu')

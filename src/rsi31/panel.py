"""New fixed and free-generation maps. Never read 2.5 reserved queries."""
import json, hashlib, os, sys
from pathlib import Path
import torch as t
from rsi25.run import Bank, encoder, context, choose, source_model

def ids(s,small,free=False):
    start=(1100 if small else 1200)+s*(16 if small else 64)
    n=8 if small else 48
    return list(range(start+n,start+n+(3 if small else 12))) if free else list(range(start,start+n))

class Restricted(Bank):
    def get(self,jobs):
        jobs=list(jobs)
        if any(i not in self.allowed for i,_,_ in jobs):
            raise ValueError('Map outside panel')
        return super().get(jobs)

def commit(path,data):
    payload=json.dumps(data,sort_keys=True).encode()
    if path.exists() and path.read_bytes()!=payload:
        raise RuntimeError('Commitment changed; use a fresh directory')
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(payload)
    tmp.replace(path)
    path.with_suffix('.sha256').write_text(hashlib.sha256(payload).hexdigest())

def prepare(out,small):
    t.manual_seed(310)
    bank=Restricted(out,int(os.getenv('WORKERS','4')))
    bank.allowed=set(sum([ids(s,small) for s in range(5)],[]))
    try:
        net=source_model(0,'cpu')
        enc=encoder(0,'cpu')
        rows=[]
        for s in range(5):
            maps=ids(s,small)
            for k in range(0,len(maps),8):
                block=maps[k:k+8]
                rows.extend(choose(net,bank,block,context(bank,enc,block,'cpu'),0,
                                   'random_support',train=True,source=net))
                print('panel',len(rows),flush=True)
        commit(out/'candidates.json',rows)
        bank.sealed=True
        y=bank.get((r['i'],3,p) for r in rows for p in r['trials'])
        for k,r in enumerate(rows):
            r['labels']=y[k*5:k*5+5]
        assert bank.calls==32*len(rows)
        commit(out/'panel.json',rows)
        print('panel complete',bank.calls,flush=True)
    finally:
        bank.close()

if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir(parents=True,exist_ok=True)
    prepare(out,sys.argv[2]=='cpu')

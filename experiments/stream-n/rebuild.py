"""Regenerate exits and proxy observations from the two archived K0 files."""
import argparse, ctypes as ct, gzip, hashlib, json, pickle
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
hashes={'A':'a3171343fca61957b5bdfa9fa82c6b7a36beb88f9309a03be3a5579fa6983a42',
        'B':'b7ed94bf647c03bd6d272a4fa9493bb0b8da49f115e88a1eecadfebcc536454b'}
class Read(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name) in [('numpy._core.multiarray','scalar'),('numpy','dtype')]:
            return super().find_class(module,name)
        raise RuntimeError((module,name))
def load(path,p):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[p], 'Check archived K0 input'
    with path.open('rb') as f:return Read(f).load()['games']
def cells(b):return [(int(b)>>(4*j))&15 for j in range(16)]
def mass(b):return sum(1<<v for v in cells(b) if v)
def potential(b):return sum((v-1)*(1<<v) for v in cells(b) if v)
x=np.arange(16).reshape(4,4)
orders=[[int(i) for i in np.rot90(y,j).ravel()] for y in (x,x.T) for j in range(4)]
def canonical(b):
    data=cells(b)
    idx=max(orders,key=lambda r:[data[i] for i in r])
    return ''.join(format(data[i],'x') for i in idx),[idx.index(j) for j in range(16)]
def native(b,order):return sum(((b>>(4*j))&15)<<(4*i) for i,j in enumerate(order))
def simulate(panel,seed,g,d):
    sc,b,_,st,legal=g['thresholds'][32512]
    a,r=canonical(b)
    if not (legal and a[:4]=='edcb' and a[5:8]=='79a'):return
    rng=np.random.default_rng();rng.bit_generator.state=st
    x=int(a[::-1],16);m=mass(x)
    assert native(x,r)==int(b)
    score=int(sc); count4=0
    n=ct.c_int();v=ct.c_double()
    entry=None;proxy=False;exit_point=None
    while True:
        y=d.act(x,m,ct.byref(n),ct.byref(v))
        if entry is None:entry=v.value
        if exit_point is None and (m>=32768 or not y or v.value<=0):
            assert mass(x)==m and score==int(sc)+potential(x)-potential(b)-4*count4
            exit_point=dict(board=format(native(x,r),'016x'),score=score,rng=rng.bit_generator.state,
                            mass=m,alive=bool(y),crossed=m>=32768)
        if m>=32780 and y:proxy=True;break
        if not y or v.value<=0:break
        score+=potential(y)-potential(x)
        free=[j for j in r if not (y>>(4*j))&15]
        j=free[rng.integers(0,len(free))]
        val=1 if rng.random()<.9 else 2
        x=y|(val<<(4*j));m+=1<<val;count4+=int(val==2)
    hit=g['first32'] is not None
    # Terminal mass 32782 can mean a four skipped over the threshold into death.
    # Give it to the control. This makes the difference conservative.
    return dict(panel=panel,seed=int(seed),exit=exit_point,proxy=proxy,
                p_proxy=entry,k0_proxy=hit or mass(g['end'][2])>32780,
                k0_hit=hit,k0_to32=int(g['to32'][0]),k0_end=int(g['end'][0]))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('A',type=Path);ap.add_argument('B',type=Path)
    args=ap.parse_args()
    d=ct.CDLL(str(here/'model.so'))
    d.act.argtypes=[ct.c_uint64,ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_double)]
    d.act.restype=ct.c_uint64
    d.start()
    with gzip.open('regenerated.jsonl.gz','wt') as out:
        for p in 'AB':
            rows=[]
            for seed,g in load(getattr(args,p),p).items():
                if 32512 not in g['thresholds']:continue
                rec=simulate(p,seed,g,d)
                if rec:
                    rows.append(rec)
                    print(json.dumps(rec),file=out)
            print(p,len(rows),sum(i['proxy'] for i in rows),sum(i['k0_proxy'] for i in rows),flush=True)

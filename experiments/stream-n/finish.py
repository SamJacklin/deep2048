"""Run from the Deep2048 repo root with the local Stream K checkpoints."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import gzip
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent

def read():
    with gzip.open(HERE/'exits.jsonl.gz','rt') as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == len({r['seed'] for r in rows}) == 5729
    assert sum(r['k0_hit'] for r in rows) == 4508
    return rows

def summary(rows, key, control):
    for tag in ('A','B','AB'):
        group = [r for r in rows if r['panel'] in tag]
        v = np.array([(int(r[key]),int(r[control])) for r in group])
        d = 100*(v[:,0]-v[:,1])
        hw = 1.96*d.std(ddof=1)/np.sqrt(len(d))
        print(tag, len(d), 'candidate / incumbent', *v.sum(axis=0),
              'paired pp %.3f [%.3f, %.3f]'%(d.mean(), d.mean()-hw, d.mean()+hw),
              'wins / losses', (d>0).sum(), (d<0).sum())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--out',default='n-conversions.jsonl')
    args=parser.parse_args()
    rows=read()
    print('Development proxy only')
    summary(rows,'proxy','k0_proxy')
    if args.check_only:
        return
    sys.path[:0]=[str(Path.cwd()/'experiments/stream-k'),str(Path.cwd())]
    import player
    nets=player.load()
    def finish(row):
        x=row['exit']
        b=int(x['board'],16)
        # Restore the board in native orientation and the full PCG64 state.
        if not x['alive']:
            assert not player.legal_moves(np.uint64(b))
            return dict(seed=row['seed'],hit=False,score=x['score'],moves=0)
        assert player.legal_moves(np.uint64(b))
        tile=1<<max((b>>(4*i))&15 for i in range(16))
        assert tile==16384
        game=player.play(nets,'K0',row['seed'],(x['score'],tile,b,b,x['rng']),stop='to32')
        return dict(seed=row['seed'],hit=game['first32'] is not None,
                    score=int(game['to32'][0]),moves=int(game['to32'][3]),
                    first32=game['first32'])
    def scalar(v):
        if isinstance(v,np.integer):return int(v)
        raise TypeError(type(v))
    with open(args.out,'x') as out, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for r,a in zip(rows,pool.map(finish,rows)):
            assert r['seed']==a['seed']
            r.update(a)
            print(json.dumps(dict(a,panel=r['panel'],k0_hit=r['k0_hit']),default=scalar),file=out)
    print('Diagnostic conversion to tile')
    summary(rows,'hit','k0_hit')
    print('Projected absolute conversion change in pp per 8000 source games',
          sum(int(r['hit'])-int(r['k0_hit']) for r in rows)/80)
    print('Development screen only. This is not a fixed D3 benchmark.')
if __name__=='__main__':
    main()

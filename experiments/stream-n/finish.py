"""Run from the Deep2048 repo root with the local Stream K checkpoints."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import gzip
import json
from pathlib import Path
import sys
import time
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

def identity(player):
    """The digests a run depends on: the handoffs, the pinned checkpoints and the code that plays."""
    code = ('experiments/stream-k/policy.py','experiments/stream-k/player.py','experiments/search/dual.py')
    return dict(handoffs=player.sha(HERE/'exits.jsonl.gz'),
                checkpoints={k:v[1] for k,v in player.CHECKPOINTS.items()},
                code={p:player.sha(p) for p in code})

def completed(path, rows):
    """The rows an interrupted run finished, each checked against its handoff. A torn last line is dropped."""
    lines = Path(path).read_text().split('\n')
    if lines.pop():
        Path(path).write_text(''.join(line+'\n' for line in lines))
    done, by_seed = {}, {r['seed']:r for r in rows}
    for line in lines:
        a = json.loads(line)
        r = by_seed[a['seed']]
        assert a['seed'] not in done, f"seed {a['seed']} is saved twice"
        assert (a['panel'],a['k0_hit'])==(r['panel'],r['k0_hit'])
        assert a['hit']==(a.get('first32') is not None) and a['score']>=r['exit']['score']
        assert r['exit']['alive'] or (not a['hit'] and a['moves']==0 and a['score']==r['exit']['score'])
        done[a['seed']] = {k:a[k] for k in a if k not in ('panel','k0_hit')}
    return done

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--out',default='n-conversions.jsonl')
    parser.add_argument('--resume',action='store_true',help='carry on an interrupted --out made from the same inputs')
    args=parser.parse_args()
    rows=read()
    print('Development proxy only')
    summary(rows,'proxy','k0_proxy')
    if args.check_only:
        return
    sys.path[:0]=[str(Path.cwd()/'experiments/stream-k'),str(Path.cwd())]
    import player
    found, record = identity(player), Path(args.out+'.inputs.json')
    if args.resume:
        assert json.loads(record.read_text())==found, 'the interrupted run read different inputs'
        done = completed(args.out,rows)
    else:
        assert not Path(args.out).exists(), f'{args.out} exists: --resume carries it on'
        record.write_text(json.dumps(found,indent=1)+'\n')
        done = {}
    print(f'{len(done):,} rows already saved, loading the networks',flush=True)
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
    left = [r for r in rows if r['seed'] not in done]
    began = time.perf_counter()
    with open(args.out,'a' if args.resume else 'x') as out, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n,(r,a) in enumerate(zip(left,pool.map(finish,left)),1):
            assert r['seed']==a['seed']
            done[r['seed']] = a
            print(json.dumps(dict(a,panel=r['panel'],k0_hit=r['k0_hit']),default=scalar),file=out,flush=True)
            if n%250==0 or n==len(left):
                so_far = [x for x in rows if x['seed'] in done]
                print(f"{len(done):,} of {len(rows):,} in {time.perf_counter()-began:,.0f} s: hits",
                      sum(done[x['seed']]['hit'] for x in so_far),'against K0',sum(x['k0_hit'] for x in so_far),flush=True)
    for r in rows:
        r.update(done[r['seed']])
    print('Diagnostic conversion to tile')
    summary(rows,'hit','k0_hit')
    print('Projected absolute conversion change in pp per 8000 source games',
          sum(int(r['hit'])-int(r['k0_hit']) for r in rows)/80)
    print('Development screen only. This is not a fixed D3 benchmark.')
if __name__=='__main__':
    main()

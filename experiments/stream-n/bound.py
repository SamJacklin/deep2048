import numpy as np
from functools import lru_cache
from collections import Counter
@lru_cache(None)
def slide(line):
 t=[v for v in line if v]
 a=[]
 while t:
  x=t.pop(0)
  if t and x==t[0]:
   x+=1;t.pop(0)
  a.append(x)
 return tuple(a+[0]*(4-len(a)))
def moves(b):
 for d in (1,4):
  for sign in (1,-1):
   x=list(b)
   for inc in range(4):
    coords=list(range(4*inc,4*inc+4) if d==1 else range(inc,16,4))[::sign]
    line=slide(tuple(b[p] for p in coords))
    for i,v in zip(coords,line):x[i]=v
   if x!=list(b):yield tuple(x)
@lru_cache(500000)
def f(b,k):
 v=0
 if 15 in b:return 1
 if not k:
  return int(0 in b or any(a==c for i,a in enumerate(b) for c in (b[i+4:i+5]+(b[i+1:i+2] if i%4!=3 else ()))))
 for a in moves(b):
  if 15 in a:return 1
  val=0
  for i,t in enumerate(a):
   if not t:
    val+=9*f(a[:i]+(1,)+a[i+1:],k-1)+f(a[:i]+(2,)+a[i+1:],k-1)
  v=max(v,val/(10*a.count(0)))
  if v>=1-1e-12:return 1
 return v
if __name__=='__main__':
 import sys
 from pathlib import Path
 from rebuild import load,cells
 rows=[]
 for p,path in zip('AB',sys.argv[1:],strict=True):
  for g in load(Path(path),p).values():
   if 32768 not in g['thresholds']:continue
   _,b,_,_,live=g['thresholds'][32768]
   if live:rows.append((int(g['first32'] is not None),f(tuple(cells(b)),4)))
 print('live, observed hits, sum of four-move upper probabilities',len(rows),np.sum(rows,axis=0))

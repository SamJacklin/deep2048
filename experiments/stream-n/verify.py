"""Check saved handoffs without model weights."""
from collections import Counter
import numpy as np
from bound import moves
from rebuild import cells, mass, canonical
from finish import read

rows=read()
cnt=Counter()
for row in rows:
    x=row['exit']
    b=int(x['board'],16)
    assert bool(list(moves(tuple(cells(b)))))==x['alive']
    assert mass(b)==x['mass'] and x['crossed']==(x['mass']>=32768)
    assert max(cells(b))==14
    rng=np.random.default_rng()
    rng.bit_generator.state=x['rng']
    assert rng.bit_generator.state==x['rng']
    cnt['live crossing' if x['alive'] and x['crossed'] else
        ('early fallback' if x['alive'] else 'dead')]+=1
print(cnt)
assert cnt=={'live crossing':5144,'early fallback':161,'dead':424}

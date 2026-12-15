"""Read only finished atomic score files. Emit compact aggregate records without image IDs."""
from pathlib import Path
from collections import defaultdict
import csv, json, sys, math, gzip
from cells import valid,name
HERE=Path(__file__).resolve().parent
LONG=HERE.parent/'neighbour_10000_20261215'
KEYS=['bank','condition','method','budget']
PAIR=KEYS+['membership_key','annotation_sha256','fitted_count','test_count','seed','draw']

def records(path):
    with path.open() as f:
        for row in csv.DictReader(f):
            for k in ('budget','fitted_count','test_count','seed','draw','classes_seen'):
                if k in row:row[k]=int(row[k])
            yield row
def key(row):return tuple(row[k] for k in KEYS)
def index(rows):
    out={}
    for r in rows:
        i=key(r)
        assert i not in out,i
        out[i]=r
    return out
def gather():
    panels=index(row for p in sorted((LONG/'panels').glob('*/*.csv')) for row in records(p))
    fits=index(row for p in sorted((LONG/'mlp').glob('*/*.csv')) for row in records(p))
    known=index(records(HERE/'roster.csv'))
    hashes={p.stem:json.loads(p.read_text())['graph']['kernel_sha256'] for p in (HERE/'graphs').glob('*.json')}
    for i,r in panels.items():
        if i in fits:
            assert all(fits[i][k]==r[k] for k in PAIR),i
            r['mlp']=float(fits[i]['mlp'])
        else:r['mlp']=None
    known.update(panels)
    results=[]
    for path in sorted((HERE/'results').glob('*/*.json')):
        v=json.loads(path.read_text())
        i=key(v)
        assert name(i)==path.stem and valid(*i) and v['graph_sha256']==hashes[i[0]],i
        assert v['epochs']==300 and 0<v['epoch']<=300 and 0<v['rounds']<=50
        assert v['steps']==300*math.ceil(v['train_count']/100)
        assert v['admitted']+v['fitted_count']==v['train_count']
        assert abs(v['itai']-100*v['correct']/v['test_count'])<1e-8
        if i in known:
            assert all(known[i][k]==v[k] for k in PAIR),i
        results.append(v)
    return {'heads':list(panels.values()),'itai':results}
if __name__=='__main__':
    sys.stdout.buffer.write(gzip.compress(json.dumps(gather(),allow_nan=False,separators=(',',':')).encode(),compresslevel=2))

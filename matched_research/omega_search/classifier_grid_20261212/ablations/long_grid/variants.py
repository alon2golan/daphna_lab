"""One factor per validation leader. Deduplicate equivalent settings."""
import csv,re
from pathlib import Path
BASE=Path(__file__).resolve().parent
TEN=[row['name'] for row in csv.DictReader((BASE/'locked.csv').open())]
def params(key):
    h,a=key.split('_a')
    if h.startswith('reg'):return 13,float(h[3:]),float(a)
    return int(h[1:]),0.,float(a)
def name(k,l,a,unit):
    if not unit:return f'normoff{k}_l{l:g}_a{a:g}'
    if not l:return f'k{k}_a{a:g}'
    if k==13:return f'reg{l:g}_a{a:g}'
    return f'joint{k}_l{l:g}_a{a:g}'
def design():
    rows={}
    for p in TEN:
        k,l,a=params(p)
        for factor,values in [('parent',[0]),('k',[5,13,30,50,100,200]),('lambda',[0,.1,.2,.3,.4,.5,.6,.7,.75,.8,.9]),('alpha',[.25,.35,.4,.45,.5,.6,.65,.7,.75,.8,.9,1.,1.25]),('unit',[0])]:
            for v in values:
                spec=(v if factor=='k' else k, v if factor=='lambda' else l, v if factor=='alpha' else a, factor!='unit')
                key=name(*spec)
                if key==p and factor!='parent':continue
                meta=rows.setdefault(key,dict(k=spec[0],l=spec[1],a=spec[2],unit=spec[3],parents={}))
                meta['parents'][p]=factor
    return rows
if __name__=='__main__':
    import json
    D=design()
    print(len(D),sorted(set(x['k'] for x in D.values())))
    (BASE/'design.json').write_text(json.dumps(D,indent=1)+'\n')

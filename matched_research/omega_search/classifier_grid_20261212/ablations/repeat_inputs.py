from data import *
data={}
for b in BANKS:
    data[b]={}
    for i in [1,2]:
        m=json.loads((HERE.parents[1]/f'prototype_maxherding_20261211/confirmation/{2026121200+i}/{b}/manifest.json').read_text())
        data[b][i]={c:[p,m['annotations'][c]] for c,p in m['noise_paths'].items() if c.startswith('sym')}
        assert len(data[b][i])==4
(HERE/'repeats.json').write_text(json.dumps(data,indent=2)+'\n')

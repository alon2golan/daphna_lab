"""Publish independent BYOL pairings only where real same-bank reference scores exist."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from recovered_byol import CASES,CORE,FOUR,OUT,UP
KEY=['condition','draw','budget','seed','annotation_sha256','test_count','metric']


def write(name,df):
    f=OUT/name;tmp=f.with_suffix('.pending')
    df.to_csv(tmp,index=False,float_format='%.6f');tmp.replace(f)


def run():
    refs=sorted((UP/'byol_references/cells').glob('*.csv'))
    ours=sorted((OUT/'cells').glob('*.csv'))
    if not refs or not ours:return
    q=pd.concat([pd.read_csv(f) for f in [*ours,*refs]],ignore_index=True)
    q=q[q.condition.isin(CASES)]
    assert not q.duplicated([*KEY,'method']).any()
    p=q.pivot(index=KEY,columns='method',values='accuracy')
    parts=[]
    for m in ['assignment_pc','row_pc']:
        if m not in p:continue
        labels={'probcover':['probcover'],'maxherding':['maxherding'],'uherding':['uherding'],'strongest_three':list(CORE)}
        if m=='assignment_pc':labels['independent_rows']=['row_pc']
        for name,ref in labels.items():
            if not set(ref).issubset(p):continue
            both=p[[m,*ref]].dropna()
            if both.empty:continue
            best=both[ref].max(axis=1)
            parts.append(pd.DataFrame(dict(method=m,reference=name,reference_winner=both[ref].idxmax(axis=1),accuracy=both[m],
                  reference_accuracy=best,delta_pp=(both[m]-best).round(6))).reset_index())
    if not parts:return
    _,file=OUT,OUT/'pc_replay.json'
    if not file.exists():return
    replay=json.loads(file.read_text());assert replay['identical_official_and_weighted']==1400
    d=pd.concat(parts,ignore_index=True)
    cold=d[(d.budget==100)&d.reference.isin(['probcover','independent_rows'])];assert not cold.empty and cold.delta_pp.eq(0).all()
    write('accuracy.csv',q);write('paired.csv',d)
    combined=pd.concat([d.assign(regime=d.condition),d[d.condition.str.startswith('sym')].assign(regime='symmetric')])
    summary=combined.groupby(['method','reference','metric','regime']).delta_pp.agg(cells='size',wins=lambda s:s.gt(0).sum(),mean_pp='mean').reset_index()
    summary['expected']=np.where(summary.regime.eq('symmetric'),4,1)*np.where(summary.metric.eq('one_nn'),14,4)
    summary['complete']=summary.cells.eq(summary.expected)
    write('summary.csv',summary)
    scored=q[q.method.isin(['assignment_pc','row_pc'])]
    for (case,m),rows in scored.groupby(['condition','method']):
        with np.load(OUT/'orders'/f'{case}_{m}.npz') as z:
            assert len(np.unique(z['rows']))==1400
            for r in rows.itertuples():
                import hashlib
                h=hashlib.sha256()
                for ar in (z['rows'][:r.budget],z['known'][:r.budget]):
                    a=np.ascontiguousarray(ar,dtype=np.int64);h.update(str(a.shape).encode());h.update(a.tobytes())
                assert h.hexdigest()==r.membership_key
    if len(scored)==2*6*18:
        direct=summary[summary.reference.eq('probcover')]
        assert direct[direct.regime.eq('symmetric')].complete.all()
        (OUT/'audit.json').write_text(json.dumps(dict(candidate_evaluations=len(scored),native=int(scored.metric.eq('mlp').sum()),
          nearest=int(scored.metric.eq('one_nn').sum()),trajectories=12,unit_replay=1400,
          full_three_native_symmetric_cells=summary[(summary.reference=='strongest_three')&(summary.method=='assignment_pc')&(summary.metric=='mlp')&(summary.regime=='symmetric')].cells.tolist()),indent=2)+'\n')
    lines=['# Separate solo-learn BYOL ProbCover validation','',
          'Both ordinary query weights use the same certified 45,000-image BYOL reconstruction and original ProbCover. The raw parent, MaxHerding and full-pool classifier U-Herding have their own numeric readout on this bank. Each reference result enters only after its exact noise vector and budget match. [Design](../RECOVERED_BYOL.md)','',
          f'This additional reconstruction has {len(scored)}/216 planned candidate and independent-row scores. '
          'It is separate from the 78 original decisions. Dashes indicate unavailable pairs.','',
          '| Condition | Evaluator | vs ProbCover | vs independent rows | vs strongest three |','|---|---|---:|---:|---:|']
    for c in ['clean','symmetric','cifar100n']:
        for metric in ['mlp','one_nn']:
            g=summary[(summary.regime==c)&(summary.metric==metric)&(summary.method=='assignment_pc')]
            def fmt(ref):
                v=g[g.reference==ref]
                if not len(v):return '—'
                a=v.iloc[0];return f'{a.wins}/{a.cells}, {a.mean_pp:+.2f}'+('' if a.complete else f' ({a.cells}/{a.expected} available)')
            lines.append('| '+' | '.join([c,metric,fmt('probcover'),fmt('independent_rows'),fmt('strongest_three')])+' |')
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':run()

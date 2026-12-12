"""Each candidate's own labels and exact native U replay, plus published controls."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parent
PAPERS=['maxherding','uherding','probcover','released_uherding','pc_calibrated','typiclust','npc_original','weighted_npc_original']
KEY=['bank','condition','budget','seed','annotation_sha256']
ARMS=['paired_u','peer_signed','peer_rescue']


def aggregate():
    counts=list(ROOT.glob('*/counts/*.csv'))
    if not counts:return
    nearest=pd.concat(pd.read_csv(f) for f in counts)
    native=pd.concat(pd.read_csv(f) for f in sorted(ROOT.glob('*/native/*.csv')))
    join=KEY+['method','membership_key','test_count']
    assert not native.duplicated(join).any() and not nearest.duplicated(join).any()
    candidate=nearest.merge(native[join+['mlp']],on=join,how='left',validate='one_to_one')
    controls=pd.read_csv(ROOT.parents[1]/'graph_variance_weight_20261211/accuracy.csv')
    grouped=[];audit=[]
    for (bank,condition),block in candidate.groupby(['bank','condition']):
        assert set(block.method)==set(ARMS) and len(block)==42
        t=json.loads((ROOT/bank/'evaluation/orders'/condition/'paired_u.json').read_text())
        assert len(t)==13
        old=controls[(controls.bank==bank)&(controls.condition==condition)&(controls.method=='uherding')]
        u=block[block.method.eq('paired_u')].merge(old[KEY+['membership_key','mlp']],on=KEY,suffixes=('','_old'),validate='one_to_one')
        audit.append(dict(bank=bank,condition=condition,identical_ordered_prefixes=sum(x['matched_archive_prefix'] for x in t),
            identical_memberships=(u.membership_key==u.membership_key_old).sum(),budgets=len(u),
            min_next_batch_overlap=min(x['original_next_batch_overlap'] for x in t),
            max_native_accuracy_gap_pp=(u.mlp-u.mlp_old).abs().max()))
    for metric in ('mlp','one_nn'):
        controls_panel=controls[controls.method.isin(PAPERS)].pivot(index=KEY,columns='method',values=metric)
        cand=candidate.pivot(index=KEY,columns='method',values=metric)
        panel=cand.join(controls_panel)
        assert panel.index.is_unique
        for name in ('peer_signed','peer_rescue'):
            for ref,members in {**{k:[k] for k in [*PAPERS,*ARMS] if k!=name},'best_three':PAPERS[:3],'best_eight':PAPERS}.items():
                available=panel[[name,*members]].dropna()
                if available.empty:continue
                vals=available[members];diff=available[name]-vals.max(axis=1)
                grouped.append(pd.DataFrame(dict(candidate_accuracy=available[name],reference_accuracy=vals.max(axis=1),
                    delta_pp=diff.round(6),winning_reference=vals.idxmax(axis=1))).reset_index().assign(candidate=name,reference=ref,metric=metric))
    pairs=pd.concat(grouped,ignore_index=True)
    pairs.to_csv(ROOT/'paired.csv',index=False,float_format='%.6f')
    pd.DataFrame(audit).to_csv(ROOT/'replay.csv',index=False,float_format='%.6f')
    pairs['family']=pairs.condition.str.replace(r'^(a?sym)\d+$',r'\1',regex=True)
    summary=pairs.groupby(['bank','metric','family','candidate','reference']).delta_pp.agg(
        cells='size',wins=lambda x:(x>0).sum(),mean_pp='mean').reset_index()
    summary.to_csv(ROOT/'summary.csv',index=False,float_format='%.6f')
    print(len(audit),'completed label conditions;',len(nearest),'1NN;',candidate.mlp.count(),'native checkpoints')


if __name__=='__main__':aggregate()

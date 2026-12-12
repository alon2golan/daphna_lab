from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'prototype_prior_diffusion_20261212'
KEY=['bank','draw','condition','budget','seed','annotation_sha256']
VARIANTS=['posterior','seed_only','mean_only','uniform']


def publish():
    raw=pd.concat(pd.read_csv(f) for f in sorted(ROOT.glob('*/accuracy.csv')))
    assert not raw.duplicated(KEY).any()
    assert ((raw.parent-raw.archived_parent).abs() <= 100/raw.test_count + 1e-6).all()
    orig=pd.read_csv(OLD/'original/paired.csv')
    orig=orig[orig.candidate.eq('global_prior')&orig.reference.eq('full_external')].assign(draw=0)
    # The independent bank has a different, explicitly named panel of frozen controls.
    fresh=pd.read_csv(OLD/'paired.csv')
    fresh=fresh[fresh.candidate.eq('primary')&fresh.reference.eq('full_external')].assign(bank='fresh_simclr')
    external=pd.concat([orig[KEY+['reference_accuracy','winning_reference']],fresh[KEY+['reference_accuracy','winning_reference']]])
    data=raw.merge(external,on=KEY,how='left',validate='one_to_one')
    pieces=[]
    for name in VARIANTS:
        for ref in ['parent','external',*[x for x in VARIANTS if x!=name]]:
            part=data[KEY].copy()
            part['candidate_accuracy']=data[name]
            part['reference_accuracy']=data.reference_accuracy if ref=='external' else data[ref]
            part['winning_reference']=data.winning_reference if ref=='external' else ref
            part=part.dropna(subset=['candidate_accuracy','reference_accuracy'])
            part['delta_pp']=(part.candidate_accuracy-part.reference_accuracy).round(6)
            pieces.append(part.assign(candidate=name,reference=ref))
    pairs=pd.concat(pieces,ignore_index=True)
    def save(name,frame):
        path=ROOT/name;temp=path.with_suffix('.pending');frame.to_csv(temp,index=False,float_format='%.6f');temp.replace(path)
    save('paired.csv',pairs)
    both=pd.concat([pairs.assign(regime=pairs.condition),pairs[pairs.condition.str.startswith(('sym','asym'))].assign(
        regime=lambda s:s.condition.str.replace(r'\d+$','',regex=True))])
    summary=both.groupby(['bank','regime','candidate','reference']).delta_pp.agg(cells='size',wins=lambda x:(x>0).sum(),mean_pp='mean').reset_index()
    save('summary.csv',summary)
    print(data.groupby('bank').posterior.count().to_string())


if __name__=='__main__':publish()

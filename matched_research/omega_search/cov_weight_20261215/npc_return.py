"""Describe which regions the released NPC revisits. No influence on acquisition or AUM."""
from pathlib import Path
import numpy as np
import pandas as pd
from pilot import validated, HERE, digest, metadata

STAGE=Path('/private/tmp/cov-ref-npc-20261215/npc_region_agreement_20261212')


def run():
    archive=pd.read_csv(HERE.parent/'npc_region_agreement_20261212/accuracy.csv')
    table=archive[archive.method=='paired_npc'].set_index(['bank','condition','budget'])
    data=[]
    for bank in ('byol','simclr','imagenet50'):
        _,_,g,eligible,observed,_,_=validated(bank)
        for case,y in observed.items():
            base=STAGE/bank/'unit'/('npc_reference' if bank=='imagenet50' else 'runs')/case/'npc/fits'
            previous=np.array([],int)
            rejected=np.array([],int)
            for b in range(100,1401,100):
                p=base/f'{b:05d}'/'fit_inputs.npz'
                row=table.loc[(bank,case,b)]
                assert digest(p)==row.fit_sha256 and metadata(bank)['annotations'][case][1]==row.annotation_sha256
                with np.load(p) as a:
                    ids,labels,keep=a['acquired_indices'],a['observed_labels'],a['base_keep']
                np.testing.assert_array_equal(ids[:-100],previous)
                np.testing.assert_array_equal(labels,y[ids])
                assert len(np.unique(ids))==b and keep.sum()==row.kept and keep.dtype==np.bool_
                latest=ids[-100:]
                votes=np.bincount(g[rejected].indices,minlength=len(y))
                current_votes=votes[latest]
                touched=(g[latest] @ (votes>0).astype(float))/g[latest].getnnz(axis=1)
                for t in (0,1,2):
                    group=(current_votes==t) if t<2 else (current_votes>=2)
                    data.append(dict(bank=bank,condition=case,budget=b,rejected_balls=t,
                        selected=int(group.sum()),retained=int(keep[-100:][group].sum()),
                        sum_fraction_revisited=touched[group].sum(),
                        known_correct_afterward=int((labels[-100:][group]==observed['clean'][latest[group]]).sum())))
                previous,rejected=ids,ids[~keep]
    q=pd.DataFrame(data)
    q.to_csv(HERE/'npc_return.csv',index=False,float_format='%.6f')
    print(len(q),len(table))
    s=q[(q.budget>100)&q.condition.str.startswith('sym')].groupby(['bank','rejected_balls']).sum(numeric_only=True)
    print(s.assign(retention=s.retained/s.selected,clean=s.known_correct_afterward/s.selected,overlap=s.sum_fraction_revisited/s.selected).round(3).to_string())


if __name__=='__main__':run()

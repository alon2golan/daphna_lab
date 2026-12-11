"""Score independently acquired NPC members and their prespecified lower envelope."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import report as primary

BASE=['npc_simple','weighted_npc_simple','npc_retained_one_nn','weighted_npc_retained_one_nn',
      'probcover_acquired_one_nn','maxherding_acquired_one_nn','uherding_acquired_one_nn']


def run():
    records=[]
    for bank in ('byol','simclr','imagenet50'):
        f=ROOT/bank/'accuracy.csv'
        if not f.exists():continue
        raw=pd.read_csv(f)
        official=pd.read_csv(ROOT.parent/bank/'accuracy.csv');raw_primary,controls=primary.controls(bank,official)
        published=[x for x in [*primary.NATIVE,*primary.OPTIONAL,'npc_original','weighted_npc_original','simple','one_nn_kept'] if x in controls]
        for sample,part in raw.groupby('sample'):
            table=part.pivot(index=primary.KEY,columns='method',values='macro')
            assert table.notna().all().all() and len(table)==len(raw_primary)
            if sample=='official_test':
                np.testing.assert_allclose(table.npc_local,raw_primary.local.reindex(table.index),atol=1e-7,rtol=0)
                chosen=controls.loc[table.index,published]
                refs={'best_available':chosen,'best_across_acquisitions':pd.concat([chosen,table[BASE[:4]]],axis=1)}
            else:
                refs={'best_heldout_readouts':table[BASE]}
            for name in ['npc_global','weighted_npc_global',*BASE]:refs[name]=table[[name]]
            candidates={'npc_local':table.npc_local,'weighted_npc_local':table.weighted_npc_local,
                'min_npc_weighted':table[['npc_local','weighted_npc_local']].min(axis=1)}
            for name,arm in candidates.items():
                for ref,options in refs.items():
                    ref_acc=options.max(axis=1)
                    same=((name=='npc_local' and ref.startswith('npc_')) or (name=='weighted_npc_local' and ref.startswith('weighted_npc_')))
                    comp='strongest_available' if ref.startswith('best_') else ('same_retained' if same else 'end_to_end')
                    records.append(pd.DataFrame(dict(candidate_accuracy=arm,reference_accuracy=ref_acc,winning_reference=options.idxmax(axis=1),
                        delta_pp=(arm-ref_acc).round(6))).reset_index().assign(sample=sample,bank=bank,candidate=name,reference=ref,comparison=comp))
    out=pd.concat(records,ignore_index=True)
    columns=['sample','bank','candidate','reference','comparison',*primary.KEY,'candidate_accuracy','reference_accuracy','winning_reference','delta_pp']
    out[columns].to_csv(ROOT/'paired.csv',index=False,float_format='%.6f')
    tables=[]
    for scope,b in [('100_1400',14),('100_400',4)]:
        subset=out if b==14 else out[out.budget.le(400)]
        s=subset.groupby(['sample','bank','candidate','reference','comparison','condition']).delta_pp.agg(budgets='size',wins=lambda x:x.gt(0).sum(),
            ties=lambda x:x.eq(0).sum(),mean_pp='mean').reset_index();assert s.budgets.eq(b).all()
        s['scope']=scope;s['passed']=s.wins.ge(12)&s.mean_pp.round(6).ge(.50) if b==14 else pd.NA;tables.append(s)
    stats=pd.concat(tables,ignore_index=True)
    stats.to_csv(ROOT/'summary.csv',index=False,float_format='%.6f')
    index=stats[stats.candidate.eq('min_npc_weighted')&stats.scope.eq('100_1400')].set_index(['bank','condition','sample','reference'])
    lines=['# NPC and weighted NPC prototype family','',
        'The family accuracy is the lower of the two portable local-prototype accuracies at each budget, each using the observations retained by its own original NPC/AUM acquisition. Original NPC predictions reproduced their primary hashes at every checkpoint. These two CIFAR banks qualified for this stage. ImageNet50 missed the original promotion rule.','',
        'Numbers show mean accuracy gain in percentage points and strict wins across 14 budgets. The first column uses the same strongest available official-test controls as the primary study. The second also allows retained-set 1NN and SimpleShot from both acquisitions. The third uses macro accuracy on 5,000 clean images excluded from the eligible pool, AUM, 13-neighbor geometry and prototypes. On those images the strongest comparator is recomputed from the registered SimpleShot/1NN readouts and three all-purchase acquisition-specific 1NN controls.','',
        '| Bank / condition | Official test vs strongest | Official test including both readout controls | Held-out images vs available readouts |','|---|---:|---:|---:|']
    for bank in ('byol','simclr','imagenet50'):
        for c in ('clean','sym20','sym30','sym40','sym50','cifar100n'):
            refs=[('official_test','best_available'),('official_test','best_across_acquisitions'),('heldout_train','best_heldout_readouts')]
            if (bank,c,*refs[0]) not in index.index:continue
            values=[index.loc[(bank,c,*ref)] for ref in refs]
            lines.append('| '+f'{bank} / {c} | '+' | '.join(f'{r.mean_pp:+.2f} ({int(r.wins)}/14)' for r in values)+' |')
    lines+=['','The separate held-out images come from the original training split and share the same annotation draws. Some archived native end-to-end classifiers used this split for validation. Their official-test accuracies cannot serve as held-out accuracy, and the released NPC snapshots contain the initial fit state. Only matched predictions on the actual assessment images enter the held-out column. The original official-test comparisons include all available native controls. `paired.csv` and `summary.csv` retain both individual members, their minimum and each reference.','']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines))


if __name__=='__main__':run()

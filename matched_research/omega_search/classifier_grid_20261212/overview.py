"""Condense measured results without treating correlated budgets as independent tests."""
from pathlib import Path
import pandas as pd
from combine import HEADS, ROOT, UI, save

BANKS={'byol':'CIFAR-100 BYOL','simclr':'CIFAR-100 SimCLR','barlow':'CIFAR-100 Barlow Twins',
       'moco':'CIFAR-100 MoCo','imagenet50':'ImageNet50 BYOL','stl10':'STL-10 SimCLR','tinyimagenet':'Tiny ImageNet BYOL'}
TITLES={'clean':'Clean labels','sym':'Symmetric noise 20–50%', 'asym':'Asymmetric noise 20–50%', 'cifar100n':'CIFAR-100N human annotations'}


def describe():
    df=pd.read_csv(UI/'classifier_scores.csv')
    prior=df[df.method.isin(['npc','pc_calibrated','maxherding','uherding']) & (df.budget<=1400)].copy()
    prior['regime']=prior.condition.str.replace(r'^(a?sym)\d+$',r'\1',regex=True)
    results=[]
    for by in (['regime','bank'],['regime','bank','method'],['regime','bank','condition','method']):
        for key,g in prior.groupby(by):
            desc=dict(zip(by,key))
            for head,ref,columns in [('local','global',['global']),('local','mlp',['mlp']),
                                    ('local','best_standard',['one_nn','five_nn','mlp']),
                                    ('global','best_standard',['one_nn','five_nn','mlp'])]:
                q=g.dropna(subset=[head,*columns])
                delta=(q[head]-q[columns].max(axis=1)).round(6)
                results.append(dict(**desc,head=head,ref=ref,n=len(q),possible=len(g),
                    wins=delta.gt(0).sum(),ties=delta.eq(0).sum(),mean_pp=delta.mean()))
    out=pd.DataFrame(results)
    save(out,ROOT/'breakdown.csv')
    header="""# Same labeled images, five classifiers

[Open the Streamlit comparison](http://127.0.0.1:18510/classifier-comparison) · [Read the novelty assessment](prior/NOVELTY.md) · [Exact data by budget](../../../vast_herding_dashboard_20261120/classifier_scores.csv) · [All matched contrasts](breakdown.csv)

These are downstream prediction results. Within each acquisition, the input labels and their order are identical for every classifier. The primary summary uses the training-purity radius for ordinary ProbCover, original NPC's own retained set, MaxHerding, and classifier U-Herding. NPC does not have an archived trajectory on the two supplementary datasets. Historical and test-tuned ProbCover settings are separate in the app.

Entries show strict wins out of paired measurements and the mean test accuracy difference in percentage points. At each budget, the strongest standard classifier is the highest of cosine 1NN, unweighted cosine 5NN and the original 300-epoch MLP for that exact label set. A comparison against this maximum requires all three results. The individual local versus global contrast needs just those two. An asterisk indicates incomplete pairs. Every budget from 100 through 1,400 has equal weight. Counts are descriptive. The budgets share observations and the same test set.

"""
    parts=[header]
    keys=[('local','global'),('local','mlp'),('local','best_standard'),('global','best_standard')]
    for regime,name in TITLES.items():
        block=out[out.regime.eq(regime)&out.method.isna()]
        parts.extend([f'## {name}\n','| Dataset and encoder | Local vs global | Local vs MLP | Local vs strongest standard | Global vs strongest standard |',
                      '|---|---:|---:|---:|---:|'])
        for b,label in BANKS.items():
            a=block[block.bank.eq(b)]
            if not len(a):
                continue
            cells=[]
            for head,ref in keys:
                r=a[(a['head']==head)&(a.ref==ref)].iloc[0]
                cells.append(f'{r.wins}/{r.n}, {r.mean_pp:+.2f}'+('⁎' if r.n<r.possible else '') if r.n else 'Pending')
            parts.append('| '+' | '.join([label]+cells)+' |')
        parts.append('')
    parts.extend(['## Measured coverage\n',
                  f'Across all budgets and radius choices there are {len(df):,} rows. The MLP has {df.mlp.count():,} measurements and {len(df.dropna(subset=HEADS)):,} rows have all five readouts. Eight rows cannot support strict 5NN. See [coverage](coverage.csv) and [retained counts](npc/strict_5nn_exclusions.csv).',
                  '', 'CIFAR-100 uses seed zero and the four encoders. The official CIFAR-100N fine-label vector is fixed in original training order. The full clean training vector is checked before eligible rows are applied. The CIFAR test set stays clean. ImageNet50 uses BYOL and seed zero. The two supplementary datasets have clean and symmetric histories only. STL-10 has two synthetic draws. Tiny ImageNet uses the official validation set as the clean assessment set. Only STL-10 uses the fixed final MLP epoch. The other banks use a disjoint clean validation split for MLP checkpoint selection.',
                  '', 'At 1,600 labels on ImageNet50 under 50% asymmetric noise, the original NPC AUM mask kept zero observations. Its last valid history ends at 1,500 labels. The original NPC linear classifier is shown separately in the app table.'])
    (ROOT/'RESULTS.md').write_text('\n'.join(parts)+'\n')


if __name__=='__main__':
    describe()

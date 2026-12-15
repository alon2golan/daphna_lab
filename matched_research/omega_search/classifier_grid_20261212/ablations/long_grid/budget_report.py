"""Readable summary of the budget analysis. No classifier training or test-driven selection."""
from regimes import *
from variants import params,TEN
from common import read
import re
def name(k):
    if k=='within':return 'Within class'
    if k.startswith('fusion'):
        a,b=k[6:].split('_b')
        return ('Half' if b=='0' else 'Blend '+b)+('' if a=='0.4' else ' (α='+a+')')
    if k.startswith('greg'):return 'Global '+k[4:].replace('_a',' / ')
    if k.startswith(('normoff','joint')):
        n,l,a=re.findall(r'[\d.]+',k)
        return f'Local {n} / {l} / {a}'+(' unnormalized' if k.startswith('normoff') else '')
    if k.startswith(('k','reg')) and '_a' in k:
        n,l,a=params(k)
        return f'Local {n} / {l:g} / {a:g}' if n else f'Global {l:g} / {a:g}'
    return k

def build():
    p=dict(np.load(UI/'neighbour_extended.npz'))
    rows=[]
    add=rows.append
    add('# Which classifier wins as the budget grows?\n')
    add(f'Compared {len(p["keys"])} classifiers on the same labeled images at 36 checkpoints. These are inference changes. The acquisition order never changes between classifiers.\n')
    add('The literature uses different definitions. [U-Herding, Fig. 4a](https://arxiv.org/pdf/2412.20644#page=9) groups supervised CIFAR-100 results by total labels. [BoSS, Appendix G](https://openreview.net/pdf?id=qTs6spvhOS#page=22) splits the curve by query cycle. [NPC, §4](https://arxiv.org/pdf/2504.04506#page=6) reports expected clean labels per class. The [IJCV benchmark](https://link.springer.com/article/10.1007/s11263-025-02372-z) includes up to 4,000 CIFAR-100 labels in its low-budget setting.\n')
    add('We use U-Herding’s low and mid endpoints of 2,000 and 6,000 for both datasets. Their CIFAR-100 high-budget plot goes up to 16,000. We stop at 10,000. The grid increases by 100 through 2,000 and by 500 thereafter. Every checkpoint appears once. The three ranges contain 20, eight and eight checkpoints.\n')
    add('## Reading the results\n')
    add('Each row selects the highest validation mean. Accuracy and gains use clean test targets. The observed peak describes the test ranking after the fact. Δ is in percentage points above the better original Local or Global at each bank, selector, rate and budget. A win beats both. The final column counts classifiers within 0.10 pp of the peak. All checkpoints are correlated.\n')
    add('Local settings are k / shrinkage λ / exponent α. Global shows λ / α. For covariance D and mean eigenvalue τ, the transform is $((1-λ)D+λτ I)^{-α}$. Normalize transformed features and compare with unit class means.\n')
    add('Within class replaces the covariance inputs with the differences between each labeled image and its observed class mean, using only the labeled set. It keeps the original quarter power and full training-pool mean.\n')
    add('Blend β combines cosine scores from Local 13 / 0.75 / 1.25 and Global 0 / 0.4. For B labels and C classes, use $r=B/(B+βC)$ and score $(1-r)s_L+r s_G$. A larger β keeps more Local weight. Half fixes r at 0.5.\n')
    active=pd.read_csv(ROOT/'active_only.csv')
    data=pd.read_csv(ROOT/'budget_winners.csv')
    label=dict(clean='Clean',sym='Symmetric 20–50%',human='CIFAR-100N')
    for title,df in [('MaxHerding and ProbCover',active),('Including Random',data[data.scheme=='paper']),('Earlier cutoffs including Random',data[data.scheme=='early'])]:
        add('## '+title+'\n')
        add('| Labels | Budget | Validation pick | Accuracy | Δ | Wins | Test peak | Accuracy | Within 0.10 |')
        add('|---|---|---|---:|---:|---:|---|---:|---:|')
        for r in df[df.case.isin(label)].itertuples():
            add(f'| {label[r.case]} | {r.band} | {name(r.choice)} | {r.accuracy:.3f}% | {r.gain:+.3f} | {r.wins}/{r.pairs} | {name(r.peak)} | {r.maximum:.3f}% | {r.within_01} |')
        add('')
        for c,title in label.items():
            tmp=df[df.case==c]
            add(f'- {title} gains {tmp.gain_vs_fixed.mean():+.3f} pp from separate choices versus {name(tmp.fixed.iloc[0])} throughout, averaging the three ranges equally.')
        add('')
    add('## Where the active-learning result holds\n')
    add('Fix each validation choice from the first table and split its test gain by feature bank and acquisition method. The final column uses the same choice on both repeat draws. All entries are percentage points above the better original at each matched point.\n')
    add('| Labels | Range | CIFAR-100 BYOL | CIFAR-100 SimCLR | ImageNet50 BYOL | MaxHerding | ProbCover | Repeats |')
    add('|---|---|---:|---:|---:|---:|---:|---:|')
    rep=pd.read_csv(ROOT/'budget_repeats.csv')
    for c,title in label.items():
        vals=score(p,0,c)
        for rec,s in zip(active[active.case==c].itertuples(),bands((2000,6000)).values()):
            gain=(vals[rec.choice]-np.maximum(vals[L],vals[G]))[:,1:,...,s]
            banks=[f'{v:+.3f}' for v in gain.mean((1,2,3))]
            if len(banks)==2:banks.append('—')
            bank_and_method=banks+[f'{v:+.3f}' for v in gain.mean((0,2,3))]
            match=rep[rep.scope.eq('AL')&rep.case.eq(c)&rep.tier.eq(rec.tier)]
            last=f'{match.gain.item():+.3f}' if len(match) else 'fixed'
            add('| '+title+' | '+rec.tier+' | '+' | '.join([*bank_and_method,last])+' |')
    add('')
    add('## One change to each of the ten original leaders\n')
    add('Use the previously locked refinement for each parent. Entries show the test gain in pp against that parent within each range, including Random.\n')
    add('| Starting Local | Refinement | Clean low | Mid | High | Symmetric low | Mid | High | Human low | Mid | High |')
    add('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    test=[score(p,0,c) for c in label]
    for parent in TEN:
        k=read(ROOT/'winners.json')['parent'][parent]
        vals=[(t[k]-t[parent])[...,s].mean() for t in test for s in bands((2000,6000)).values()]
        add('| '+name(parent)+' | '+name(k)+' | '+' | '.join(f'{g:+.3f}' for g in vals)+' |')
    add('')
    add('## Verification\n')
    add('The [independent double-precision check](replay_within.csv) reproduced 79 of 80 middle-budget correct counts exactly. For clean CIFAR-100 BYOL with MaxHerding at 3,500 it gave 6,494 instead of 6,495 correct out of 10,000. The rounded mean gain and every paired win are unchanged. Clean and human active-learning conditions have fixed labels and selections. Reusing those conditions does not supply independent evidence.\n')
    add('## Robustness\n')
    add('CIFAR-100 BYOL, CIFAR-100 SimCLR and ImageNet50 BYOL receive equal weight. The human condition only covers the two CIFAR banks. Symmetric noise averages 20, 30, 40 and 50%. Random averages ten shuffles per draw. The two additional draws change random orders and synthetic corruptions. They reuse the clean and human labels. The original ProbCover radii were selected with test feedback. ImageNet50 used a deterministic tie rule after full coverage at 9,047 labels.\n')
    add('We also selected the settings on one dataset and tested on the other. Separate choices per band did not reliably transfer. The validation sweeps are exploratory, and an independently confirmed state-of-the-art claim would require new data.\n')
    add('[Active learning only](active_only.csv) · [All rates and ranges](budget_winners.csv) · [Feature banks and selectors](budget_transfer.csv) · [Two extra draws](budget_repeats.csv) · [Fixed settings](against_fixed.csv) · [20 and 60 labels per class](per_class.csv) · [Selection on the other dataset](budget_holdout.csv)\n')
    (ROOT/'BUDGETS.md').write_text('\n'.join(rows).rstrip()+'\n')
if __name__=='__main__':build()

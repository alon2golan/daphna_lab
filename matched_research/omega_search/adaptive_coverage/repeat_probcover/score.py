"""Exact native pairings for the direct ProbCover study."""
from pathlib import Path

import pandas as pd

HERE=Path(__file__).resolve().parent
OMEGA=HERE.parents[1]
METHODS=('repeat_probcover','fixed_repeat_probcover')
CONTROL=('probcover','additive_probcover')
HERD=('maxherding','uherding','bootstrap','js')
CASES=('clean','cifar100n','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50')


def compare(metric, candidate, baseline, extra):
    methods=(*METHODS,'error_repeat_probcover') if 'error_repeat_probcover' in set(candidate.method) else METHODS
    native=pd.concat([candidate,baseline[baseline.method.isin(CONTROL)]],ignore_index=True)
    if (native.query('budget == 100').groupby('condition').membership_key.nunique().ne(1).any()
            or native.groupby('condition').annotation_sha256.nunique().ne(1).any()):
        raise ValueError('ProbCover pairings have different warm starts or annotations')
    data=pd.concat([native,extra[extra.method.isin(HERD)]],ignore_index=True)
    key=['method','condition','budget']
    expected=pd.MultiIndex.from_product([[*methods,*CONTROL,*HERD],CASES,range(100,2001,100)],names=key)
    if (not data.set_index(key).index.sort_values().equals(expected.sort_values()) or data[metric].isna().any()
            or data.groupby('condition').annotation_sha256.nunique().ne(1).any() or not data.seed.eq(0).all()):
        raise ValueError('Incomplete or unmatched native grid')
    wide=data.query('budget>=400').pivot(index=['condition','budget'],columns='method',values=metric)
    c=wide.index.get_level_values('condition')
    subsets={v:wide[c==v] for v in CASES}
    subsets.update(all_symmetric=wide[c.str.startswith('sym')],all_asymmetric=wide[c.str.startswith('asym')],overall=wide)
    result=[]
    for method in methods:
        refs=[*CONTROL,*HERD]
        if method=='error_repeat_probcover':
            refs.extend(METHODS)
        elif method==METHODS[0]:
            refs.append(METHODS[1])
        for domain,g in subsets.items():
            for ref in refs:
                delta=(g[method]-g[ref]).round(4)
                result.append(dict(method=method,metric=metric,domain=domain,reference=ref,mean_pp=delta.mean(),
                                   n=len(delta),wins=int(delta.gt(0).sum()),ties=int(delta.eq(0).sum())))
    return pd.DataFrame(result)


if __name__=='__main__':
    pc=pd.read_csv(OMEGA/'all_label/probcover_native.csv')
    herd=pd.read_csv(OMEGA/'results/accuracy.csv')
    nn=pd.read_csv(HERE/'one_nn.csv')
    if (HERE/'corrected_one_nn.csv').is_file():
        combined=pd.concat([nn,pd.read_csv(HERE/'corrected_one_nn.csv')],ignore_index=True)
        compare('one_nn',combined,pc,herd).query('method=="error_repeat_probcover"').to_csv(HERE/'corrected_one_nn_summary.csv',index=False,float_format='%.5f')
    if (HERE/'accuracy.csv').is_file() and len(pd.read_csv(HERE/'accuracy.csv'))==400:
        own=pd.read_csv(HERE/'accuracy.csv')
        if (HERE/'corrected_accuracy.csv').is_file() and len(pd.read_csv(HERE/'corrected_accuracy.csv'))==200:
            combined=pd.concat([own,pd.read_csv(HERE/'corrected_accuracy.csv')],ignore_index=True)
            corrected=pd.concat([compare(k,combined,pc,herd) for k in ('mlp','one_nn')],ignore_index=True)
            corrected.query('method=="error_repeat_probcover"').to_csv(HERE/'corrected_summary.csv',index=False,float_format='%.5f')
        out=pd.concat([compare(k,own,pc,herd) for k in ('mlp','one_nn')],ignore_index=True)
        dest=HERE/'summary.csv'
    else:
        out=compare('one_nn',pd.read_csv(HERE/'one_nn.csv'),pc,herd)
        dest=HERE/'one_nn_summary.csv'
    out.to_csv(dest,index=False,float_format='%.5f')

"""Shared-test-image intervals for the gate versus the better component at each cell."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
FOUR=(100,400,800,1400)


def main():
    data=pd.read_csv(ROOT/'accuracy.csv');out=[]
    for bank,cells in data.groupby('bank'):
        n=cells.test_count.unique().item()
        # The official test rows are the same in all headers; CIs resample images, not budgets.
        truth_file=ROOT/'test_targets'/('imagenet50.npy' if bank=='imagenet50' else 'cifar100.npy')
        if not truth_file.exists():continue
        truth=np.load(truth_file);assert len(truth)==n
        values={}; row_groups=[]
        for r in cells.to_dict('records'):
            file=ROOT/'runs'/bank/'test_hits'/f"{r['condition']}-{r['budget']}.npz"
            if not file.is_file():continue
            with np.load(file) as h:
                hits={k:np.unpackbits(h[k],count=n).astype(np.int8) for k in h.files}
            for name,hit in hits.items():np.testing.assert_allclose(100*hit.mean(),r[name],atol=1e-6,rtol=0)
            components=['local','diffusion'];registered=[*components,'global','zero_gate','constant_gate','local_post_blend','global_cs_matched','global_cs_published','local_cs_matched','local_cs_published','global_prior','local_prior']
            for ref,pool in [('best_component',components),('registered_non_native',registered)]:
                top=max(pool,key=lambda m:r[m]);values[r['condition'],r['budget'],ref]=hits['gate']-hits[top]
        for scope,budgets in [('four',FOUR),('fourteen',tuple(range(100,1401,100)))]:
            for noise,cases in [('clean',['clean']),('symmetric',[f'sym{k}' for k in (20,30,40,50)]),('asymmetric',[f'asym{k}' for k in (20,30,40,50)]),('cifar100n',['cifar100n'])]:
                for ref in ('best_component','registered_non_native'):
                    keys=[(c,b,ref) for c in cases for b in budgets]
                    if all(k in values for k in keys):row_groups.append((scope,noise,ref,len(keys),np.mean([values[k] for k in keys],axis=0)))
        if not row_groups:continue
        raw=np.stack([group[-1] for group in row_groups],axis=1);rng=np.random.default_rng(2026121241)
        samples=np.zeros((5000,len(row_groups)))
        for y in np.unique(truth):
            block=raw[truth==y];weights=rng.multinomial(len(block),np.full(len(block),1/len(block)),size=len(samples));samples+=weights@block
        bounds=np.quantile(samples*100/n,[.025,.975],axis=0)
        for i,(scope,noise,ref,count,_) in enumerate(row_groups):
            out.append(dict(bank=bank,scope=scope,regime=noise,reference=ref,cells=count,test_images=n,bootstrap=5000,
                            mean_pp=100*raw[:,i].mean(),lo95_pp=bounds[0,i],hi95_pp=bounds[1,i]))
    pd.DataFrame(out).to_csv(ROOT/'test_intervals.csv',index=False,float_format='%.6f')

if __name__=='__main__':main()

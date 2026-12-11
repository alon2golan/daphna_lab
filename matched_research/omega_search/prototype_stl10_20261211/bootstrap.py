"""Class-stratified paired bootstrap of frozen predictions on the official STL test set."""
import csv
from pathlib import Path
import numpy as np
from score import data,obs,order,ROOT,B,t,save

RATES=(20,30,40,50)
DRAWS=(21,22)
REPLICATES=10000
SEED=20261211


def statistic(weights,truth):
    """Each replicate's same within-class resample is shared across every contrast."""
    labels=np.unique(truth)
    rng=np.random.default_rng(SEED)
    out=np.empty((REPLICATES,weights.shape[1]))
    for lo in range(0,REPLICATES,100):
        n=min(100,REPLICATES-lo)
        values=np.zeros((n,weights.shape[1]))
        for label in labels:
            ids=np.flatnonzero(truth==label)
            multiplicity=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=n)
            values+=multiplicity@weights[ids]
        out[lo:lo+n]=values*(100/len(truth))
    return out


def run():
    x,test,y=[data(v) for v in ("train_features","test_features","test_targets")]
    np.testing.assert_array_equal(np.bincount(y),np.full(10,800))
    f=t.original(False);maps=f["feature_banks"](x,test,t.neighbors(x))
    with (ROOT/"all_paired.csv").open() as h:
        original={(r["condition"],int(r["noise_draw"]),int(r["budget"]),r["reference"]):float(r["delta_pp"])
                  for r in csv.DictReader(h) if r["reference"] in ("simple","global")}
    raw={}
    for rate in RATES:
        acc={k:np.zeros(len(y),np.int16) for k in ("simple","global")}
        for draw in DRAWS:
            case=f"sym{rate}_draw{draw}";obs_y=obs(case);h=order("maxherding",case)
            for b in B:
                ids=h[:b];label=obs_y[ids]
                local=f["predict"](*maps["local"],ids,label)==y
                for ref in acc:
                    pred=f["predict"](*maps[ref],ids,label,euclidean=ref=="simple")==y
                    paired=local.astype(np.int8)-pred.astype(np.int8)
                    np.testing.assert_allclose(100*paired.mean(),original[f"sym{rate}",draw,b,ref],rtol=0,atol=1e-6)
                    acc[ref]+=paired
        raw[rate]={k:v.astype(np.float64)/(len(B)*len(DRAWS)) for k,v in acc.items()}
    groups=[*(("sym"+str(r),[r]) for r in RATES),("sym20_to_40",[20,30,40]),("sym20_to_50",list(RATES))]
    specs=[(scope,rates,ref) for scope,rates in groups for ref in ("simple","global")]
    effect=np.stack([np.mean([raw[rate][ref] for rate in rates],axis=0) for _,rates,ref in specs],axis=1)
    draws=statistic(effect,y); out=[]
    for j,(scope,rates,ref) in enumerate(specs):
        point=100*effect[:,j].mean()
        lo,hi=np.quantile(draws[:,j],[.025,.975])
        out.append(dict(bank="stl10",sample="official_test",scope=scope,reference=ref,images=len(y),classes=10,
                        budgets=14,noise_draws=2,rates=len(rates),matched_cells=28*len(rates),mean_pp=round(point,6),
                        percentile_2p5=round(lo,6),percentile_97p5=round(hi,6),replicates=REPLICATES,bootstrap_seed=SEED))
    save(ROOT/"bootstrap.csv",out)


if __name__=="__main__":run()

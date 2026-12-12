"""Compare all official predictions against the local 1NN implementation and inspect close ties."""
import json

import numpy as np
import pandas as pd

from collect import ROOT, source, score, nearest, JOIN, write, METHODS


def check(bank):
    home=ROOT/bank
    pred=source.CACHE/(ROOT.name+"_predictions")/bank/"evaluation/one_nn_predictions"
    local=score(bank)
    remote=pd.read_csv(home/"candidate_nn.csv")
    merged=remote.merge(local,on=JOIN,validate="one_to_one")
    assert len(merged)==len(remote)==len(local)
    x,_,_,_,labels,test,truth=source.validated(bank)
    n=nearest()
    checks=[]
    for m in METHODS:
        with np.load(home/"orders"/(m+".npz")) as order:
            history=order["local"]
        local_assignment=n(x,test,history)
        for c,y in labels.items():
            with np.load(pred/c/(m+".npz")) as h:
                output=h["predictions"]
                np.testing.assert_array_equal(h["budgets"],np.arange(100,1401,100))
            measured=100*(output==truth).mean(1)
            group=remote[(remote.method==m)&(remote.condition==c)].sort_values("budget")
            np.testing.assert_allclose(measured,group.one_nn,rtol=0,atol=1e-6)
            changed=np.where(output!=y[local_assignment])
            for step,row in zip(*changed):
                budget=(step+1)*100
                selected=history[:budget]
                z=x[selected].astype(float)
                query=test[row].astype(float)
                similarities=(z@query)/(np.linalg.norm(z,axis=1)*np.linalg.norm(query))
                first,second,third=np.argsort(similarities)[-3:][::-1]
                assert local_assignment[step,row] in selected[[first,second]]
                assert output[step,row] in y[selected[[first,second]]]
                # Require the two contenders to be separated from every other
                # point, and their gap to be below twice the standard gamma_d
                # sequential dot-product roundoff bound for unit operands.
                eps=z.shape[1]*np.finfo(np.float32).eps/2
                gap=float(similarities[first]-similarities[second])
                margin=float(similarities[second]-similarities[third])
                assert 1000*gap<margin and gap<2*eps/(1-eps) and m!="unit_tuned"
                checks.append(dict(bank=bank,method=m,condition=c,budget=budget,
                    test_index=row,cosine_gap=gap,third_gap=margin,changes_score=int((output[step,row]==truth[row]) !=
                    (y[local_assignment[step,row]]==truth[row]))))
    maxima=(merged.one_nn_x-merged.one_nn_y).abs().max()
    assert maxima <= 100/len(test)+1e-6
    certificate=dict(bank=bank,paired=len(remote), max_gap_pp=float(maxima),
        local_sha256=source.digest(home/"local_nn.csv"),remote_sha256=source.digest(home/"candidate_nn.csv"),
        differences=len(checks),affected_images=len(set(r["test_index"] for r in checks)),
        feature_dimension=x.shape[1],max_cosine_gap=max((r["cosine_gap"] for r in checks), default=0))
    (home/"prediction_check.json").write_text(json.dumps(certificate,indent=2)+"\n")
    print(certificate)
    return checks


if __name__=="__main__":
    rows=check("byol")+check("imagenet50")
    pd.DataFrame(rows).to_csv(ROOT/"near_ties.csv",index=False,float_format="%.12g")

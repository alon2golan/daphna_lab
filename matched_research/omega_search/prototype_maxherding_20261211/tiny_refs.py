"""Score the actual Tiny ImageNet galleries on exactly the same test and held-out images."""
import csv
import numpy as np

from maxhead import ROOT,TINY,P,t,accuracy,write_csv,membership,tiny


def run():
    from exploratory_nn import neighbors
    x,test,splits,eligible,raw,observed,hashes=tiny()
    audit=t.read(TINY/'manifest.json');assert audit['noise_stream']==[0,1]
    with (TINY/'full_paired.csv').open() as f:records=list(csv.DictReader(f))
    old={(r['sample'],r['condition'],r['reference'],int(r['budget'])):float(r['control']) for r in records}
    out=[]; cache={}
    for c,y in observed.items():
        for m in ['maxherding','probcover','pc_calibrated','released_typiclust','uherding_'+c]:
            with np.load(TINY/'orders'/f'{m}.npz') as f:
                local=f['local'];np.testing.assert_array_equal(eligible[local],f['rows']);assert len(np.unique(local))==len(local)==1400
                if m.startswith('uherding_'):np.testing.assert_array_equal(f['known'],y[local])
            if m not in cache:cache[m]=neighbors(x,test,local)
            labels=y[cache[m]]
            for split,(sl,truth) in splits.items():
                name='official_validation' if split=='official_test' else 'heldout_train'
                if (name,c,m,100) not in old:
                    names={r[0] for r in old if r[0]!='official_validation'}
                    assert split=='heldout_train' and len(names)==1;name=names.pop()
                for i,b in enumerate(t.BUDGETS):
                    micro,macro=accuracy(labels[i,sl],truth);assert abs(micro-old[name,c,m,b])<.0100001
                    out.append(dict(sample=split,bank='tinyimagenet',condition=c,budget=b,seed=0,annotation_sha256=hashes[c],
                        method=m.split('_')[0] if m.startswith('uherding_') else m,one_nn=macro,one_nn_overall=micro,
                        membership_key=membership(eligible[local[:b]],y[local[:b]])))
    write_csv(ROOT/'tinyimagenet'/'references.csv',out)


if __name__=='__main__':run()

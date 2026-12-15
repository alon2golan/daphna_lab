"""Audit ordered selections and annotation identities against the aligned local feature cache."""
import sys
from common import *
import pandas as pd
sys.path.insert(0,str(ROOT.parents[1]))
from core import validated,local,membership
from variants import TEN
from assemble import UI,ALL
def check():
    measured=pd.read_csv(UI/'classifier_long.csv')
    short=[]
    summary=[]
    for b in BANKS:
        _,_,_,el,labels,_,truth=validated(b)
        info=read(ROOT.parent/f'{b}.json')
        prev=np.load(ROOT.parent/f'{b}.npz')['orders']
        methods=['maxherding','probcover']
        for i,n in enumerate(methods):
            a=get(b,n)
            np.testing.assert_array_equal(a[:2000],prev[10+i])
            assert len(np.unique(a))==len(a)==10000 and a.min()>=0 and a.max()<len(el)
        for draw in (0,1,2):
            ix=[np.random.default_rng(s+10*draw).permutation(len(el))[:10000] for s in range(10)]
            if not draw:np.testing.assert_array_equal(np.stack(ix)[:,:2000],prev[:10])
            ix=np.stack([*ix,get(b,'maxherding'),get(b,'probcover')]).astype('int64')
            sig=hashlib.sha256(ix.tobytes()).hexdigest()
            nfiles=0
            for f in (ROOT/'results'/b).glob('*.npz'):
                with np.load(f) as data:log=json.loads(str(data['info']))
                if log['draw']!=draw:continue
                assert log['order_sha']==sig and log['test']==len(truth)
                nfiles+=1
            summary.append(dict(bank=b,draw=draw,order_sha256=sig,verified_files=nfiles))
        for r in measured[measured.bank.eq(b)].itertuples():
            if r.method=='random':ids=np.random.default_rng(0).permutation(len(el))[:r.budget]
            elif r.method=='npc':
                with np.load(history(b,f'npc_{r.condition}_{r.budget}')) as h:
                    ids=h['ids']
                    np.testing.assert_array_equal(h['acquired'][h['mask']],ids)
            elif r.method=='uherding':
                ids=get(b,'uherding_'+r.condition)[:r.budget]
                np.testing.assert_array_equal(ids[:2000],np.load(ROOT/f'{b}_initial.npz')[r.condition])
            else:ids=get(b,r.method)[:r.budget]
            assert len(ids)==r.fitted_count
            assert r.membership_key==membership(el[ids],labels[r.condition][ids])
            assert r.annotation_sha256==info['annotations'][r.condition][1]
            if r.condition in info['cases'] and r.method in [*methods,'random']:
                short.append((r.bank,r.method,r.condition,r.budget,r.local,r._asdict().get('one_nn')))
    pd.DataFrame(summary).to_csv(ROOT/'input_checks.csv',index=False)
    print('Verified',len(measured),'panel memberships and',sum(v['verified_files'] for v in summary),'score files.')
if __name__=='__main__':check()

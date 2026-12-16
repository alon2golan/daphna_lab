"""Make the support a selected image contributes independent of its graph degree."""
import hashlib
import sys

import numpy as np
import pandas as pd

from angular import HERE,inputs,make_kernel,sha,BANKS,EXTRA,pilot,immediate,cases,validation
from class_report import KEY,comparisons,stats
from direction_density import normalizer
from transfer_cpu_report import PAIR

ALL=[*BANKS,*EXTRA]
NEW=['source','balanced','projected']
CONTROLS=['now3','density3']
RULES=CONTROLS+NEW


def product(z,v):
    """(Z Z.T)**2 times v, with the square taken elementwise."""
    gram=z.T@(v[:,None]*z)
    return np.einsum('ij,ij->i',z@gram,z)


def factor(z,rule):
    z=np.ascontiguousarray(z,dtype=np.float64)
    n,c=z.shape
    h=n/c
    if rule=='now3':return z,None,None
    if rule=='density3':return z,None,normalizer(z)
    if rule=='source':
        return z,h/product(z,np.ones(n)),None
    if rule=='balanced':
        w=np.ones(n)
        for _ in range(100):
            mass=w*product(z,w)
            if np.max(np.abs(mass/h-1))<1.e-9:
                return z*np.sqrt(w[:,None]),None,None
            w*=np.sqrt(h/mass)
        raise ValueError('Support scaling failed to converge')
    if rule=='projected':
        u,r=np.linalg.qr(z,mode='reduced')
        assert np.linalg.matrix_rank(r)==c
        return np.ascontiguousarray(u),h/np.einsum('ij,ij->i',u,u),None
    raise ValueError(rule)


def generate(b):
    assert b in ALL
    x,_,_,_,y,ball,_,near,z,_=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    k=make_kernel(b,x,ball,near,z)
    prior={'now3':np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar'],
           'density3':np.load(HERE/f'density_orders_{b}.npz')['density3_scalar']}
    paths={}
    details=[]
    for m in RULES:
        basis,source,den=factor(z,m)
        n,c=basis.shape
        mass=product(basis,np.ones(n) if den is None else 1/den)*(c/n)
        if source is not None:mass*=source
        if m in NEW:np.testing.assert_allclose(mass,1,rtol=1.e-8,atol=1.e-10)
        a=immediate(k,basis,normalizer=den,source_scale=source)
        assert a[0]==prior['now3'][0] and len(a)==len(np.unique(a))==2000
        if m in prior:np.testing.assert_array_equal(a,prior[m])
        paths[m]=a
        changes=len(np.setdiff1d(a[:1400],prior['now3'][:1400]))
        details.append(dict(bank=b,method=m,order_digest=sha(a),p10=np.quantile(mass,.1),
                            p90=np.quantile(mass,.9),mean=mass.mean(),selected_mean=mass[a[:1400]].mean(),
                            changed=changes))
        print(b,m,changes,np.round([mass.min(),mass.mean(),mass.max()],3),flush=True)
    np.savez_compressed(HERE/f'mass_balance_{b}.npz',**paths)
    pd.DataFrame(details).to_csv(HERE/f'mass_balance_{b}.csv',index=False,float_format='%.12f')


def lock():
    t=pd.concat([pd.read_csv(HERE/f'mass_balance_{b}.csv') for b in ALL],ignore_index=True)
    assert len(t)==25 and not t.duplicated(['bank','method']).any()
    for a in t.itertuples():
        order=np.load(HERE/f'mass_balance_{a.bank}.npz')[a.method]
        assert sha(order)==a.order_digest and len(np.unique(order))==len(order)==2000
        assert a.method=='now3' or a.changed>0
    blob=t.to_csv(index=False,float_format='%.12f').encode()
    path=HERE/'mass_balance_lock.csv'
    if path.exists():assert path.read_bytes()==blob
    else:path.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


def history(b,m):
    pins=pd.read_csv(HERE/'mass_balance_lock.csv')
    a=np.load(HERE/f'mass_balance_{b}.npz')[m]
    assert pins[pins.bank.eq(b)&pins.method.eq(m)].order_digest.item()==sha(a)
    return a


class Screen:
    """Use a single scoring and model-selection protocol for both experiments."""
    def __init__(self,stem,new,history):
        self.stem,self.new,self.history=stem,new,history

    def score_bank(self,b,valid):
        x,test,truth,e,y,_,_,_,_,ann=inputs(b)
        assert b=='imagenet50' or 'cifar100n' in y
        if valid:test,truth=validation(b,e)
        base=self.history(b,'now3')
        rows=[]
        for m in [*CONTROLS,*self.new]:
            ids=self.history(b,m)
            sim=test@x[ids].T
            for n in range(100,1401 if valid else 2001,100):
                a=ids[:n]
                near=a[sim[:,:n].argmax(1)]
                changes=len(np.setdiff1d(a,base[:n]))
                for c in cases(b) if valid else y:
                    rows.append(dict(bank=b,condition=c,budget=n,seed=0,method=m,changed=changes,
                          annotation_sha256=ann[c][1],membership_key=pilot.membership(e[a],y[c][a]),
                          one_nn=100*np.mean(y[c][near]==truth)))
        return rows


    def validation_order(self,t):
        a=t[t.condition.eq('clean')&t.bank.isin(BANKS)].pivot(index=KEY,columns='method',values='one_nn')
        assert len(a)==42 and a.notna().all().all()
        by_bank=a[self.new].sub(a.now3,axis=0).groupby(level='bank').mean()
        rank=sorted(self.new,key=lambda m:(-by_bank[m].min(),-by_bank[m].mean(),self.new.index(m)))
        print('Validation gain vs Immediate discount',by_bank.round(3).to_string(),rank)
        return rank[0]


    def choice(self):
        t=pd.read_csv(HERE/f'{self.stem}_validation.csv')
        name=self.validation_order(t)
        assert name==(HERE/f'{self.stem}_choice.txt').read_text().strip()
        return name


    def run(self,valid):
        t=pd.DataFrame([row for b in ALL for row in self.score_bank(b,valid)])
        assert len(t)==(630 if valid else 4900)
        assert t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
        if valid:
            out=t.to_csv(index=False,float_format='%.7f').encode()
            p=HERE/f'{self.stem}_validation.csv'
            if p.exists():assert p.read_bytes()==out
            else:p.write_bytes(out)
            name=self.validation_order(pd.read_csv(p))
            lock=HERE/f'{self.stem}_choice.txt'
            if lock.exists():assert name==lock.read_text().strip()
            else:lock.write_text(name+'\n')
            return
        self.choice()
        val=pd.read_csv(HERE/f'{self.stem}_validation.csv')
        assert len(t.merge(val,on=PAIR,validate='one_to_one'))==630
        for file,m in [('immediate','now3'),('density','density3')]:
            ref=pd.read_csv(HERE/f'{file}_raw.csv')
            ref=ref[ref.geometry.eq(m)&ref.method.eq('scalar')].assign(method=m)
            check=t.merge(ref,on=PAIR,validate='one_to_one')
            assert len(check)==980
            np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1.e-6)
        s=t.pivot(index=KEY,columns='method',values='one_nn').reset_index()
        names=['maxherding','uherding','published','fine_pc','originals','with_npc','budget_oracle','extended']
        s=s.merge(comparisons()[KEY+names],on=KEY,validate='one_to_one')
        previous=pd.read_csv(HERE/'overlap_parts_trials.csv').query("method=='positive'")
        poisson=pd.concat([pd.read_csv(HERE/f'{k}_trials.csv') for k in ['cover_chance','chance_transfer']])
        poisson=poisson[poisson.kernel.eq('shared')&poisson.method.eq('poisson')]
        unit=pd.read_csv(HERE/'immediate_raw.csv').query("geometry=='now3' and method=='directed'")
        for k,f in [('unit',unit),('positive',previous),('poisson',poisson)]:
            s=s.merge(f[KEY+['one_nn']].rename(columns={'one_nn':k}),on=KEY,validate='one_to_one')
        assert len(s)==980
        refs=CONTROLS.copy()
        if self.stem!='mass_balance':
            earlier=pd.read_csv(HERE/'mass_balance_trials.csv').query("method=='source'")
            s=s.merge(earlier[KEY+['one_nn']].rename(columns={'one_nn':'source'}),on=KEY,validate='one_to_one')
            assert len(s)==980
            refs.append('source')
        report=pd.DataFrame(stats(s,'1NN',self.new,[*refs,'unit','positive','poisson',*names],[1400,2000]))
        t.to_csv(HERE/f'{self.stem}_trials.csv',index=False,float_format='%.7f')
        report.to_csv(HERE/f'{self.stem}_summary.csv',index=False,float_format='%.7f')
        print(report.query('limit==1400 and condition=="clean" and reference in ["now3","originals"]').pivot(
              index=['method','bank'],columns='reference',values=['wins','mean_pp']).round(3).to_string())


    def fit(self,b,shard=0,total=1):
        import local_check
        local_check.torch.set_num_threads(1)
        m=self.choice()
        a=self.history(b,m)
        local_check.run(b,cases(b),[f'{self.stem}_{m}_{shard}'],list(range(100,1401,100))[shard::total],
                        external=lambda bank,c,tag,n,e,v:a[:n])


    def report(self):
        m=self.choice()
        fits=pd.concat([pd.read_csv(p) for b in BANKS for p in (HERE/b/'human_cpu').glob(f'*_{self.stem}_{m}_*.csv')])
        fits['method']=m
        t=pd.read_csv(HERE/f'{self.stem}_trials.csv')
        net=fits.merge(t[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
        assert len(net)==len(fits)==70 and net.cpu_mlp.between(0,100).all()
        net.to_csv(HERE/f'{self.stem}_mlp.csv',index=False,float_format='%.7f')
        old=pd.read_csv(HERE/'consensus_readouts.csv')
        poisson=pd.read_csv(HERE/'cover_chance_mlp.csv')
        q=pd.concat([net,old,poisson]).pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
        from vote_report import add_radius
        q['originals']=q[['maxherding','uherding','fine_pc','published','pc']].max(axis=1)
        q=add_radius(q,'cpu_mlp')
        q['unit']=q.mix_unit
        refs=[]
        if self.stem!='mass_balance':
            earlier=pd.read_csv(HERE/'mass_balance_mlp.csv')
            q=q.merge(earlier[KEY+['cpu_mlp']].rename(columns={'cpu_mlp':'source'}),on=KEY,validate='one_to_one')
            assert len(q)==70 and earlier.method.eq('source').all()
            refs.append('source')
        s=pd.DataFrame(stats(q,'MLP',[m],[*refs,'positive','originals','now3','maxherding','fine_pc','uherding',
                                                    'published','unit','poisson'],[1400]))
        s.to_csv(HERE/f'{self.stem}_mlp_summary.csv',index=False,float_format='%.7f')
        print(s[s.reference.isin(['originals','positive','unit','now3'])].pivot(index=['condition','bank'],columns='reference',
                                                            values=['wins','mean_pp']).round(3).to_string())


screen=Screen('mass_balance',NEW,history)

if __name__=='__main__':
    task=sys.argv[1]
    if task=='lock':lock()
    elif task=='valid':screen.run(True)
    elif task=='test':screen.run(False)
    elif task=='mlp':screen.report()
    elif task=='fit':screen.fit(sys.argv[2],*map(int,sys.argv[3:]))
    else:generate(task)

"""Prespecified interpolation study. No leaderboard or test scores are inputs."""
from itertools import product
import json
import hashlib
from pathlib import Path

HOME=Path(__file__).resolve().parent
BANKS=('byol','simclr','imagenet50')
BUDGETS=list(range(100,2001,100))
BETAS=(30,45,60,90,120)
GLOBAL=(.4,.3,.325,.35,.375)
RHO=(.0025,.005,.01)
LOCALS=((13,.75,1.25),(50,.5,.75),(100,.5,.75))
GRID=tuple(product((25,50,75),(.5,.625,.75),(.75,1,1.125,1.25)))
ORIGINAL=('local13','global','reg13','reg50','reg100','global04')
CASES=('clean','sym20','sym30','sym40','sym50','cifar100n')


def settings():
    for (k,l,a),g,b in product(LOCALS,GLOBAL,BETAS):
        yield f'blend{k}_g{g:g}_b{b}',dict(family='A' if g==.4 else 'C',k=k,lam=l,alpha=a,g=g,beta=b)
    for k,l,a in GRID:
        yield f'local{k}_l{l:g}_a{a:g}',dict(family='B',k=k,lam=l,alpha=a)
    for (k,l,a),rho in product(LOCALS,RHO):
        params=dict(family='D',k=k,lam=l,alpha=a,rho=rho)
        yield f'local{k}_r{rho:g}',dict(**params,side='local')
        for b,side in product((30,60),('local','global','both')):
            yield f'blend{k}_b{b}_{side}_r{rho:g}',dict(**params,side=side,g=.4,beta=b)


ALL=dict(settings())
ARCHIVE={f'blend13_g0.4_b{b}':f'fusion0.4_b{b}' for b in (30,60,120)}
ARCHIVE.update({f'local50_l{l:g}_a{a:g}':f'joint50_l{l:g}_a{a:g}' for l,a in ((.5,.75),(.5,1),(.75,1))})
assert [sum(v['family']==f for v in ALL.values()) for f in 'ABCD']==[15,36,60,63]
assert set(ARCHIVE)<=ALL.keys()
PROTOCOL=dict(settings=ALL,anchors=ORIGINAL,budgets=BUDGETS,orders='random 0-9, MaxHerding, ProbCover',
              cases=CASES,D_cases=['clean','cifar100n'],test_draws=[0,1,2],
              joint='mean(clean, mean(sym20..sym50)), equal banks, selectors, budgets',
              human='report separately, never select',ties='lexicographic')
PIN=hashlib.sha256(json.dumps(PROTOCOL,sort_keys=True).encode()).hexdigest()


def expected(family):
    return {k for k,v in ALL.items() if v['family']==family}


if __name__=='__main__':
    print(json.dumps(dict(pin=PIN,**PROTOCOL),indent=2))

"""Produce the scoped research tables only from checked, paired measurements."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
names={'byol':'CIFAR-100 BYOL','simclr':'CIFAR-100 SimCLR','imagenet50':'ImageNet50 BYOL',
       'barlow':'CIFAR-100 Barlow Twins','moco':'CIFAR-100 MoCo'}
methods={'count':'Count variance','effective':'Effective graph votes','feature':'Feature votes',
         'ridge':'Ridge votes','times':'Feature votes with discount','boost':'Bounded boost','added':'Added evidence'}

def display(wins,n,delta):
    return f'{int(wins)}/{int(n)} {delta:+.2f}'.replace('-','−')

def generate():
    t=pd.read_csv(ROOT/'evidence_summary.csv')
    t=t[t.limit.eq(1400)]
    lines=[]
    def text(s):lines.append(s)
    def value(b,c,m,metric,ref='originals'):
        u=t[t.bank.eq(b)&t.condition.str.startswith(c)&t.method.eq(m)&t.metric.eq(metric)&t.reference.eq(ref)]
        if not len(u):return '—'
        return display(u.wins.sum(),u.n.sum(),np.average(u.mean_pp,weights=u.n))
    def row(cells):text('| '+' | '.join(cells)+' |')
    def head(cells):
        row(cells)
        row(['---']+['---:']*(len(cells)-1))
    text('Strict wins / paired budgets and mean accuracy change in percentage points. Every mean includes losses and ties. A dash indicates an unmeasured comparison.\n')
    text('### Clean feature votes with discount\n')
    head(['Bank','1NN vs. three','MLP vs. three','1NN vs. batch','MLP vs. batch','1NN vs. extended'])
    for b in names:
        def v(metric,r):return value(b,'clean','times',metric,r)
        row([names[b],v('1NN','originals'),v('MLP','originals'),v('1NN','scalar'),v('MLP','scalar'),v('1NN','extended')])
    text('\n### All clean pilot weights, 1NN vs. three\n')
    head(['Weight','BYOL','SimCLR','ImageNet50','Barlow Twins','MoCo'])
    for m,label in methods.items():row([label]+[value(b,'clean',m,'1NN') for b in names])
    text('\n### Symmetric noise, feature votes with discount vs. three\n')
    head(['Bank','1NN 20%','1NN 30%','1NN 40%','1NN 50%','MLP 20%','MLP 50%'])
    for b in names:
        row([names[b]]+[value(b,'sym'+str(i),'times','1NN') for i in [20,30,40,50]]+
                         [value(b,'sym'+str(i),'times','MLP screen') for i in [20,50]])
    text('\nThe MLP screen has only three budgets at each endpoint rate. Read the 20% and 50% figures separately.\n')
    text('### Other labels, feature votes with discount vs. three\n')
    head(['Bank','Asymmetric 20–50%, 1NN','CIFAR-100N, 1NN','CIFAR-100N, MLP'])
    for b in names:
        row([names[b],value(b,'asym','times','1NN'),value(b,'cifar100n','times','1NN'),value(b,'cifar100n','times','MLP')])
    text('\n### Clean direct transfers, 1NN vs. each original selector\n')
    head(['Bank','Feature votes on MaxHerding','With discount on MaxHerding','Feature votes on PC','With discount on PC'])
    raw=pd.concat([pd.read_csv(ROOT/f'{f}_trials.csv') for f in ('direct','evidence_direct','evidence_product')])
    base=raw.query('condition=="clean" and budget<=1400').pivot(index=['bank','kernel','budget'],columns='method',values='one_nn')
    for b in names:
        out=[names[b]]
        for k in ['mh','pc']:
            if k not in base.loc[b].index.get_level_values('kernel'):
                out+=['—','—']
                continue
            u=base.loc[b,k]
            for m in ['feature','times']:
                d=(u[m]-u.unit).round(6)
                assert len(d)==14 and d.notna().all()
                out.append(display(d.gt(0).sum(),len(d),d.mean()))
        row(out)
    return '\n'.join(lines)

if __name__=='__main__':
    path=ROOT/'EVIDENCE_RESULTS.md'
    content=path.read_text()
    start,end='<!-- measured -->','<!-- end measured -->'
    prefix,rest=content.split(start)
    _,tail=rest.split(end)
    path.write_text(prefix+start+'\n\n'+generate()+'\n\n'+end+tail)

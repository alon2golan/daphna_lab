"""Reuse the published code with only budget and slice bounds generalized."""
from pathlib import Path
P=Path(__file__).resolve().parent
def source(file):return (P.parent/(file+'.py')).read_text().split("if __name__")[0]
def save(file,s):
    (P/('budget_'+file+'.py')).write_text(s.rstrip()+'\n')
s=source('alternatives')
s='from engine import *\n\n'+s[s.index('def base'):s.index('def intrinsic')]+s[s.index('def knn'):]
s=s.replace('range(100,2001,100)','t.budgets').replace('t.C,20,2','t.C,t.B,2')
s=s.replace('            cand=torch.cat([best,sim[:,b-100:b]],1)','            left=t.budgets[j-1] if j else 0\n            cand=torch.cat([best,sim[:,left:b]],1)').replace('torch.arange(b-100,b','torch.arange(left,b')
save('alt',s)
save('pool',source('pool').replace('range(100,2001,100)','t.budgets'))
s=source('repeat')
save('repeat','from engine import *\nfrom alternatives import base\n\ndef grid(t,i):\n'+s[s.index('    ev=base(t)'):s.index('    t.save()')])

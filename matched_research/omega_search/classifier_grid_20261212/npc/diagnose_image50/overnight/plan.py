"""New arms reuse the fixed seed-0 BYOL annotation vectors and released code."""
from pathlib import Path

HERE=Path(__file__).resolve().parent
CONDITIONS=('sym50','sym40','sym30','sym20','clean')
# Filter, radius, noise dropout during selection, fake-class percentile.
REFERENCE=('aum',.65,False,80)
ARMS={'cv65':('cv',.65,False,80),
      'drop65':('aum',.65,True,80),
      'median65':('aum',.65,False,50),
      'aum85':('aum',.85,False,80),
      'cv85':('cv',.85,False,80)}
TASKS=[(arm,c) for arm in ARMS for c in CONDITIONS]
BUDGETS=tuple(range(100,2001,100))+tuple(range(2500,10001,500))


def settings(cli,arm,path):
    args=list(cli)
    filt,radius,drop,pct=ARMS[arm]
    for flag,val in [('--budget','100'),('--initial_budget_size','0'),('--seed','0'),
                     ('--max_epoch','500'),('--lnl','aum'),('--al','npc'),
                     ('--initial_delta','0.65'),('--delta_policy','constant'),
                     ('--noise_mom_coeff','0')]:
        assert args[args.index(flag)+1]==val
    assert '--use_noise_dropout' not in args and '--use_linear_model' in args
    args[args.index('--cfg')+1]=str(path)
    args[args.index('--lnl')+1]=filt
    args[args.index('--initial_delta')+1]=str(radius)
    args[args.index('--num_episodes')+1]='100'
    if drop:
        args.append('--use_noise_dropout')
    return args

"""Refresh the research note directly from the row-matched results."""
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent

def main():
    s=pd.read_csv(ROOT/'summary.csv');o=pd.read_csv(ROOT/'original/summary.csv');a=pd.read_csv(ROOT/'original/accuracy.csv')
    dec=json.loads((ROOT/'decision.json').read_text())
    def cell(f,method,ref,regime,**filter_by):
        x=f[f.candidate.eq(method)&f.reference.eq(ref)&f.regime.eq(regime)]
        for key,val in filter_by.items():x=x[x[key].eq(val)]
        if len(x)!=1:return 'pending'
        r=x.iloc[0]
        return f'{int(r.wins)}/{int(r.comparisons)}, {r.mean_pp:+.2f}' + ('' if r.complete else ' (partial)')
    text=['# One virtual prototype observation in graph diffusion','','A class-specific prototype contributes the mass of one extra labeled image to the source of the unchanged Iscen diffusion classifier. Its weight is $1/(n_c+1)$. All results keep the MaxHerding labeled images, observed labels, graph and clean evaluation fixed. See [the protocol](PROTOCOL.md).','',
          '**Decision.** ' + ('The preregistered global prior cannot pass in clean, symmetric or asymmetric conditions. In every individual setting a subset of the registered controls already rules it out.' if dec['cannot_pass_even_if_missing_controls_are_weaker'] else 'The registered gate is being evaluated.'), '',
          '## Independent SimCLR reconstruction','','Each entry gives strict wins/comparisons and mean paired gain in percentage points. The four checkpoints have 100, 400, 800 and 1,400 labeled images. A stronger control is chosen separately at each checkpoint.', '',
          '| Condition | Global prior vs original diffusion | vs previous external methods | vs all including published C&S |','|---|---:|---:|---:|']
    for name in ('clean','sym20','sym30','sym40','sym50','symmetric','asym20','asym30','asym40','asym50','asymmetric','cifar100n'):
        text.append('| '+' | '.join([name,*[cell(s,'primary',r,name,scope='four') for r in ('diffusion','previous_external','full_external')]])+' |')
    text+=['','All-budget readouts cover the 14 checkpoints from 100 to 1,400. The genuine stock MLP references exist at the four checkpoints above. [Every control, ablation and setting](summary.csv) · [Paired cells](paired.csv).', '',
           '## Original Phoenix banks','','Each bank uses its original feature rows, selection order and archived noise draw. The symmetric column pools the four budgets and four separate rates. The external panel includes original methods, stronger native classifiers and both registered Correct & Smooth configurations applied to both heads. Both specified heads were tested on every bank.', '',
           '| Bank | Global prior vs diffusion | Local prior vs diffusion | Global prior vs strongest external | Local prior vs strongest external |','|---|---:|---:|---:|---:|']
    for bank in ('byol','simclr','imagenet50'):
        text.append('| '+' | '.join([bank,*[cell(o,m,r,'symmetric',bank=bank) for m,r in [('global_prior','diffusion'),('local_prior','diffusion'),('global_prior','full_external'),('local_prior','full_external')]]])+' |')
    text+=['','The published-parameter C&S control with the frozen global prototype is strongest on original SimCLR. Compared with the previous per-budget ceiling including both standalone heads and diffusion, its symmetric-noise gains are below.', '', '| Bank | Wins | Mean gain |','|---|---:|---:|']
    for bank in ('byol','simclr','imagenet50'):
        q=a[a.bank.eq(bank)&a.condition.str.startswith('sym')]; g=q.global_cs_published-q[['archived_external','local','global','diffusion']].max(axis=1)
        text.append(f'| {bank} | {(g>1e-6).sum()}/{len(g)} | {g.mean():+.2f} pp |')
    text+=['',f'All {len(a)} original-bank checkpoint records reproduced their archived diffusion accuracy within {max((a.archived_diffusion-a.diffusion).abs()):.4f} pp. [Original matched scores](original/accuracy.csv) · [Original summaries](original/summary.csv) · [Original exploratory protocol](ORIGINAL_PROTOCOL.md).', '', 'The graph-prior idea and diffusion of a general source precede this study. The one-observation count rule is the tested contribution. The positive result against standard diffusion alone does not establish superiority over the strongest classifiers. Independent synthetic noise comes from one fixed draw in the fresh bank. Budget checkpoints share labeled examples, so their win counts are descriptive. Clean official test images supplied scores only.']
    path=ROOT/'RESULTS.md';pending=path.with_suffix('.pending');pending.write_text('\n'.join(text)+'\n');pending.replace(path)

if __name__=='__main__':main()

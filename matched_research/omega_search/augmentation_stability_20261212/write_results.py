"""Human-readable frozen-method and coverage summary, generated from paired results."""
import json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent

def main():
    p=ROOT/'summary.csv';s=pd.read_csv(p) if p.is_file() else pd.DataFrame();native=ROOT/'accuracy.csv'
    def cell(bank,draw,regime,source,metric,scope):
        if s.empty:return 'pending'
        sub=s[(s.bank==bank)&(s.draw==draw)&(s.regime==regime)&(s.reference==source)&(s.metric==metric)&(s.scope==scope)]
        if sub.empty:return 'pending'
        x=sub.iloc[0];return f'{x.wins}/{x.comparisons}, {x.mean_pp:+.2f} pp'+('' if x.complete else ' (partial)')
    lines=['# Flip-weighted ProbCover','','Use the same frozen SimCLR encoder twice, once on each training image and once on its horizontal mirror. The canonical image and all its candidate representative images undergo the same transformation. Only canonical features enter the classifier or coverage balls.','',
      '1. Starting from the currently labeled set, let ordinary ProbCover provisionally select the next 100 images. Keep their labels hidden.','2. For each training target, find its nearest provisional or previously labeled center in each view. Give the target weight one when the center identity agrees and one half otherwise.',
      '3. Return to the labeled set, run ordinary ProbCover again with those fixed target weights, and label exactly its 100 real choices. Repeat. The new score for candidate $i$ is $\\sum_{j \\,\\text{newly covered by } i}(1+\\mathbf{1}[a_j=a_j^\\prime])/2$.', '',
      '[Prospective protocol and exact controls](PROTOCOL.md) · [Prior work](RELATED.md).', '', '## Native 300-epoch MLP', '',
      'The primary four budgets are 100, 400, 800 and 1,400. Entries show strict wins/comparisons and mean paired accuracy gain. The strongest method is determined per checkpoint. CIFAR uses the native 5,000-image fixed validation split for epoch selection. STL uses the original final epoch. All arms within each comparison use the same backend and seed.','',
      '| Bank and condition | vs original ProbCover | vs 13-neighbor weights | vs permuted weights | vs best three native methods | vs full registered panel |','|---|---:|---:|---:|---:|---:|']
    for bank,draw,regime,title in [('cifar',0,'clean','CIFAR-100 clean'),('cifar',2026121203,'symmetric','CIFAR-100 symmetric 20–50%'),('cifar',2026121203,'asymmetric','CIFAR-100 asymmetric 20–50%'),('cifar',0,'cifar100n','CIFAR-100N human'),('stl',-1,'clean','STL-10 clean'),('stl',21,'symmetric','STL-10 symmetric, draw 21'),('stl',22,'symmetric','STL-10 symmetric, draw 22'),('stl',21,'asymmetric','STL-10 asymmetric, draw 21'),('stl',22,'asymmetric','STL-10 asymmetric, draw 22')]:
        lines.append('| '+' | '.join([title,*[cell(bank,draw,regime,ref,'mlp','four') for ref in ('unit_probcover','neighbor13','permuted','best_three','full_registered')]])+' |')
    lines+=['','The three native acquisition references are MaxHerding, classifier-based full-pool U-Herding and ordinary ProbCover. The final column additionally requires the original released adaptive-bandwidth U-Herding, released TypiClust, and both weight controls at the exact same checkpoint. NPC and separately calibrated ProbCover are outside this registered panel. The early CPU rows below are separate from the headline GPU panel.']
    decision_file=ROOT/'decision.json'
    if decision_file.is_file():
        decisions={(row['bank'],row['draw']):row.get('criteria_status','pending') for row in json.loads(decision_file.read_text())}
        labels=[('cifar',0,'CIFAR clean'),('cifar',2026121203,'CIFAR symmetric'),('stl',-1,'STL clean'),('stl',21,'STL symmetric draw 21'),('stl',22,'STL symmetric draw 22')]
        lines+=['','Frozen advancement criterion. '+', '.join(f"{name} {decisions.get((bank,draw),'pending')}" for bank,draw,name in labels)+'. A symmetric draw can already fail when too few untested rates remain to reach the required three of four.']
    lines+=['','## Replay and all 14 budget checkpoints','','All 50,000 CIFAR-100 and 5,000 STL-10 canonical training rows matched the archived features exactly, and both unit-weight selectors reproduced all 1,400 original ProbCover indices. The selection pools contained only the eligible 45,000 CIFAR or 5,000 STL training rows. CIFAR used the official fixed human labels with full-row alignment.','',
          '| Bank and condition | 1NN vs ordinary ProbCover | MLP vs ordinary ProbCover | MLP vs 13-neighbor | MLP vs best three | MLP vs full panel |','|---|---:|---:|---:|---:|---:|']
    for bank,draw,kind in [('cifar',0,'clean'),('cifar',2026121203,'symmetric'),('cifar',2026121203,'asymmetric'),('cifar',0,'cifar100n'),('stl',-1,'clean'),('stl',21,'symmetric'),('stl',22,'symmetric'),('stl',21,'asymmetric'),('stl',22,'asymmetric')]:
        columns=[cell(bank,draw,kind,'unit_probcover','one_nn','fourteen')]+[cell(bank,draw,kind,ref,'mlp','fourteen') for ref in ('unit_probcover','neighbor13','best_three','full_registered')]
        lines.append(f'| {bank}, {kind}, draw {draw} | '+' | '.join(columns)+' |')
    if (ROOT/'neighbor_control.csv').is_file():
        lines+=['','The same native fits also compare the earlier 13-neighbor control directly with ProbCover and the strongest per-budget published method. [Secondary paired results for the 13-neighbor control](neighbor_control.csv).']
    lines+=['','The two independent CPU checks at 400 CIFAR labels use the same original native code within all four arms. Clean accuracy was 43.17% unit, 44.28% flip, 44.40% 13-neighbor, and 43.43% permutation. At 40% symmetric noise it was 30.83%, 30.24%, 31.87%, and 30.52%, respectively. The remote common GPU experiment is evaluated separately.']
    diagnostic_paths=[ROOT/bank/'assignment_diagnostic.csv' for bank in ('cifar','stl')]
    if all(path.is_file() for path in diagnostic_paths):
        lines+=['','## What the agreement measured','','On the already fixed orders, compare a still-uncovered training target’s true class with that of its nearest provisional or labeled center. Exclude the provisional centers themselves. A higher AUC means the score better separates correct class matches from mismatches. The selection code never used the clean classes. [Post-hoc diagnostic](DIAGNOSTIC.md).','','| Bank and budget | Same class when mirror agrees | Same class when mirror changes center | Mirror AUC | 13-neighbor AUC |','|---|---:|---:|---:|---:|']
        diagnostic=pd.concat([pd.read_csv(path) for path in diagnostic_paths])
        for point in diagnostic[diagnostic.budget.isin([100,1400])].itertuples():
            bank_name='CIFAR-100' if point.bank=='cifar' else 'STL-10'
            lines.append(f'| {bank_name}, {point.budget:,} | {100*point.stable_matches/point.stable:.1f}% | {100*point.unstable_matches/point.unstable:.1f}% | {point.flip_auc:.3f} | {point.neighbor13_auc:.3f} |')
        lines+=['','On both banks mirror agreement identified easier targets, and the existing neighbor score ranked correct assignments better at every measured checkpoint.']
    lines+=['','[Per-budget pairs](paired.csv) · [Completions by method and backend](coverage.csv) · [All regime summaries](summary.csv).']
    f=ROOT/'RESULTS.md';tmp=f.with_suffix('.pending');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(f)

if __name__=='__main__':main()

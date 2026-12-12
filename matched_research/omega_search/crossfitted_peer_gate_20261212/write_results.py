"""Create compact explanation, controls and per-bank outcomes."""
from pathlib import Path
import json
import pandas as pd

R=Path(__file__).resolve().parent
NAMES={'fresh_simclr':'Independent CIFAR-100 SimCLR','byol':'Original CIFAR-100 BYOL','simclr':'Original CIFAR-100 SimCLR','imagenet50':'Original ImageNet50'}

def main():
    s=pd.read_csv(R/'summary.csv');data=pd.read_csv(R/'accuracy.csv');gates=json.loads((R/'decision.json').read_text())
    def stat(bank,kind,ref,scope='four'):
        rows=s[s.bank.eq(bank)&s.regime.eq(kind)&s.reference.eq(ref)&s.scope.eq(scope)]
        if rows.empty:return 'pending'
        r=rows.iloc[0];return f'{r.wins}/{r.comparisons}, {r.mean_pp:+.2f} pp'+('' if r.complete else ' (partial)')
    paragraphs=['# Cross-fitted confidence gate','',
       'After ordinary MaxHerding selects the labeled images, two classifiers predict each test image: the frozen 50-neighbor diffusion head and the local covariance prototype. If their labels differ, the only new step chooses between them. No annotation is rechecked.','',
       '1. Hide one fifth of the observed training labels and fit both classifiers on the other four fifths. For every held-out image, compute each classifier’s margin between its two most likely classes. Convert each margin to its percentile among that classifier’s training-image margins.',
       '2. Subtract the prototype percentile from the diffusion percentile to get $s(x)$. Repeat for five non-overlapping folds, so every labeled image has two genuinely held-out predictions.',
       '3. Choose the single cutoff $t$ that gives the most agreement with the currently observed training labels. Refit both classifiers on all labeled images. For a test image, return diffusion’s class if $s(x)\\ge t$, otherwise the prototype’s class. A cutoff smaller than every percentile difference chooses diffusion everywhere.','',
       '[Full frozen protocol and noise argument](PROTOCOL.md) · [Related published work](RELATED.md)','',
       '## Four registered budgets','',
       'Each entry gives strict wins/comparisons and mean paired accuracy gain at 100, 400, 800 and 1,400 labels. The symmetric or asymmetric column pools independent rate settings of 20, 30, 40 and 50 percent. Budgets use the same nested sequence of labeled images.', '',
       '| Bank and setting | vs better of local prototype and diffusion | vs strongest registered reference | vs fixed zero threshold | vs fixed 50:50 blend |','|---|---:|---:|---:|---:|']
    for bank in NAMES:
        if bank not in gates:continue
        for kind in ('clean','symmetric','asymmetric','cifar100n'):
            if bank=='imagenet50' and kind=='cifar100n':continue
            paragraphs.append('| '+' | '.join([f'{NAMES[bank]} · {kind}',*[stat(bank,kind,ref) for ref in ('best_component','full_registered','zero_gate','local_post_blend')]])+' |')
    paragraphs+=['','The registered strongest reference includes both component heads, the direct global head, dynamic vs constant or zero-threshold controls, the 50:50 probability blend, prototype-prior variants, and the released Correct & Smooth implementation with local and global class probabilities. It also includes each bank’s available native classifier controls at the four shared checkpoints. CIFAR-100N is separate.','',
       '## Advancement and coverage','','| Bank | Actual cells | Individual conditions passing the registered threshold |','|---|---:|---|']
    for bank in NAMES:
        if bank in gates:paragraphs.append(f"| {NAMES[bank]} | {sum(data.bank.eq(bank))} | {', '.join(gates[bank]['qualified']) or 'none so far'} |")
    paragraphs+=['','[All paired cells](paired.csv) · [All budgets and controls](summary.csv) · [Thresholds and out-of-fold counts](accuracy.csv). Conditional image-bootstrap intervals resample official test images within class. They do not measure variability across new acquisition or annotation seeds.']
    if (R/'test_intervals.csv').is_file():paragraphs.append(' [Paired test-image intervals](test_intervals.csv).')
    a=R/'RESULTS.md';tmp=a.with_suffix('.pending');tmp.write_text('\n'.join(paragraphs)+'\n');tmp.replace(a)

if __name__=='__main__':main()

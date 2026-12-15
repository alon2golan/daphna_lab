# A pure target-weight alternative

The path ball helped early on some banks but kept reaching too far later. Can it be used only to distinguish images already near a labeled region? Leave the actual gain formula of MaxHerding or ProbCover unchanged. Include every newly selected image immediately. Let c_j count current centers from which j is reachable in the broad p=5 path ball. The primary weight is 1/(1+c_j). A softer control gives untouched targets 1 and all reached targets 1/2. Scale is immaterial. Both weights decrease monotonically, so exact lazy greedy bounds remain valid. The original first 100 labels are identical to each parent. Check both weights with both original selectors on the three initial banks, paired across every label condition. Keep them as exploratory tests. No selection based on labels or radius changes.

## Outcome

Relative to their own clean 1NN parents, count discount wins 12/42 (−0.16 pp) on ProbCover and 11/42 (−0.62) on MaxHerding. Discount once wins 17/42 (+0.02) on ProbCover and 8/42 (−0.27) on MaxHerding. These do not merit promotion. Each comparison includes three tied initial budgets. After fermat.py, run reach_weight.py on each starting bank and spread.py report. The plain selector must reproduce all 2,000 choices before continuing.

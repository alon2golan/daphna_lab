"""Recompute the fixed-variant ceiling for the 20 original CovHerding methods."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / 'adaptive_coverage/split_20261208/exports'
BANKS = ('byol', 'simclr', 'imagenet50', 'barlow', 'moco')
BUDGETS = tuple(range(100, 1401, 100))
REFS = ('maxherding', 'uherding', 'probcover')
REGIMES = {'symmetric': ('sym20', 'sym30', 'sym40', 'sym50'),
           'asymmetric': ('asym20', 'asym30', 'asym40', 'asym50'),
           'clean': ('clean',), 'fixed human': ('cifar100n',)}
FAMILIES = ('gaussian', 'radius', 'hybrid', 'literal')
VARIANTS = ('count', 'inner_bootstrap', 'outer_bootstrap', 'inner_lc5', 'outer_lc5')
HYBRID = {'count': 'uncovered_support', 'inner_bootstrap': 'inner_bootstrap_support',
          'outer_bootstrap': 'outer_bootstrap_support'}


def compare(bank):
    archive = pd.read_csv(ARCHIVE / bank / 'accuracy.csv')
    data = archive.loc[archive.budget.isin(BUDGETS)]
    if not data.seed.eq(0).all() or data.duplicated(['condition', 'budget', 'method']).any():
        raise ValueError(f'Unexpected seed or duplicate checkpoint for {bank}')
    if data[['annotation_sha256', 'membership_key', 'mlp']].isna().any().any():
        raise ValueError(f'Missing archive fields for {bank}')
    if data.groupby('condition').annotation_sha256.nunique().ne(1).any():
        raise ValueError(f'Mismatched annotation hashes for {bank}')
    acc = data.pivot(index=['condition', 'budget'], columns='method', values='mlp')
    # Incomplete reference sets and ties must never register as joint wins.
    best = acc.reindex(columns=REFS).max(axis=1, skipna=False)
    rows = []
    for family in FAMILIES:
        for variant in VARIANTS:
            method = HYBRID.get(variant) if family == 'hybrid' else None
            method = method or f'{family}_{variant}'
            gaps = (acc.reindex(columns=[method])[method] - best).round(6)
            for regime, conditions in REGIMES.items():
                if bank == 'imagenet50' and regime == 'fixed human':
                    continue
                for cond in conditions:
                    idx = pd.MultiIndex.from_product([[cond], BUDGETS], names=gaps.index.names)
                    g = gaps.reindex(idx).dropna()
                    wins = int(g.gt(0).sum())
                    complete = len(g) == len(BUDGETS)
                    mean = g.mean()
                    rows.append(dict(bank=bank, family=family, variant=variant, method=method,
                                     regime=regime, condition=cond, paired=len(g), joint_wins=wins,
                                     mean_joint_pp=mean, complete=complete,
                                     passed=complete and wins >= 12 and g.sum().round(6) >= .5 * len(g)))
    return pd.DataFrame(rows)


def choose_variants(scores):
    keys = ['bank', 'regime', 'family', 'method']
    table = scores.groupby(keys, as_index=False).agg(
        rates=('condition', 'count'), complete_rates=('complete', 'sum'), passed_rates=('passed', 'sum'),
        joint_wins=('joint_wins', 'sum'), paired=('paired', 'sum'), mean_joint_pp=('mean_joint_pp', 'mean'))
    # One variant is held fixed over the entire regime. Incomplete variants cannot win a ranking.
    table = table.loc[table.complete_rates.eq(table.rates)].sort_values(
        ['passed_rates', 'joint_wins', 'mean_joint_pp', 'method'], ascending=[False, False, False, True])
    counts = table.assign(passes_regime=table.passed_rates.eq(table.rates)).groupby(keys[:3]).agg(
        complete_variants=('method', 'nunique'), variants_passing_all=('passes_regime', 'sum'))
    all_groups = scores[keys[:3]].drop_duplicates().set_index(keys[:3])
    return (all_groups.join(table.drop_duplicates(keys[:3]).set_index(keys[:3])).join(counts)
            .reset_index().sort_values(keys[:3]))


def budget_ceiling(original):
    extra = pd.read_csv(ROOT.parent / "local_ball_20261211/candidate_accuracy.csv")
    methods = original.method.drop_duplicates().tolist() + extra.method.drop_duplicates().tolist()
    assert len(set(methods)) == len(methods) == 24
    rows = []
    for bank in BANKS:
        archive = pd.read_csv(ARCHIVE / bank / "accuracy.csv")
        data = pd.concat([archive, extra.loc[extra.bank.eq(bank)]], ignore_index=True)
        data = data[data.budget.isin(BUDGETS) & data.method.isin(methods + list(REFS))]
        assert data.seed.eq(0).all() and data.groupby("condition").annotation_sha256.nunique().eq(1).all()
        table = data.pivot(index=["condition","budget"], columns="method", values="mlp")
        assert table[methods + list(REFS)].notna().all().all()
        for condition, group in table.groupby(level="condition"):
            assert len(group) == len(BUDGETS)
            gains = group[methods].sub(group[list(REFS)].max(axis=1), axis=0).round(6)
            rows.append(dict(bank=bank, condition=condition, budgets=len(group),
                             any_member_wins=int(gains.max(axis=1).gt(0).sum()),
                             fixed_members_passing=int((gains.gt(0).sum().ge(12) & gains.mean().round(6).ge(.5)).sum())))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    all_scores = pd.concat([compare(bank) for bank in BANKS], ignore_index=True)
    all_scores.to_csv(ROOT / 'family_conditions.csv', index=False, float_format='%.8f')
    choose_variants(all_scores).to_csv(ROOT / 'family_ceiling.csv', index=False, float_format='%.8f')
    budget_ceiling(all_scores).to_csv(ROOT / 'all_methods_ceiling.csv', index=False)

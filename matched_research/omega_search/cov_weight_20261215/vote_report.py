"""Integrity checks and per-budget export for three follow-ups to the same product."""
import numpy as np
import pandas as pd
from evidence import HERE, cases, sha, BANKS
from evidence_score import paired, SETS, KEY
from vote_space import RULES as SPACES, rank
from vote_count import RULES as COUNTS
from vote_reliability import RULES as TRUST
from vote_overlap import RULES as OVERLAPS
from class_report import stats
from transfer_cpu_report import PAIR

PILOTS = {'space': SPACES, 'counts': COUNTS, 'trust': TRUST}
ARMS = SPACES+COUNTS+TRUST+OVERLAPS
REFS = ['pc65', 'times', 'scalar', 'now3', 'maxherding', 'uherding', 'fine_pc', 'originals']


def read(name):
    return pd.read_csv(HERE/f'evidence_{name}.csv')


def save(t, name):
    assert not t.empty
    t.to_csv(HERE/f'vote_{name}.csv', index=False, float_format='%.7f')


def trials(winner):
    all_rows = []
    for phase, methods in {**PILOTS, 'syn_conflict': ['conflict'], 'syn_trust': [winner]}.items():
        t = read(phase+'_trials')
        assert set(t.method) == set(methods)
        source = 'noisy' if phase.startswith('syn_') else 'blend'
        ctrl = read(source+'_trials').query('method=="times"').copy()
        pins = read(phase+'_lock').set_index(['bank', 'condition', 'method'])
        p0 = read(source+'_lock').set_index(['bank', 'condition', 'method'])
        keys = KEY+['annotation_sha256', 'seed']
        match = t.merge(ctrl, on=keys, validate='many_to_one')
        assert len(match) == len(t) == 20*len(pins)
        first = match[match.budget.eq(100)]
        assert first.membership_key_x.eq(first.membership_key_y).all()
        np.testing.assert_allclose(first.one_nn_x, first.one_nn_y, atol=1e-6)
        for bank in BANKS:
            paths = np.load(HERE/f'evidence_{phase}_{bank}.npz')
            base = np.load(HERE/f'evidence_{source}_{bank}.npz')
            rows = t[t.bank.eq(bank)]
            assert set(rows.condition) == (set(ctrl.condition) - ({'cifar100n'} if bank=='imagenet50' else set()))
            for (c, m), g in rows.groupby(['condition', 'method']):
                ids = paths[c+'_'+m]
                old = base[c+'_times']
                assert pins.loc[bank,c,m].order_digest == sha(ids)
                assert p0.loc[bank,c,'times'].order_digest == sha(old)
                assert len(np.unique(ids)) == len(ids) == 2000
                np.testing.assert_array_equal(old[:100], ids[:100])
                assert g.budget.tolist() == list(range(100, 2001, 100))
                t.loc[g.index, 'vs_parent'] = [len(np.setdiff1d(ids[:n], old[:n])) for n in g.budget]
        all_rows.append(t)
    # Geometry-only orders have a different matched parent. Existing score() checks
    # each first 100 and annotation vector against that exact scalar trajectory.
    for phase in ('overlap', 'syn_overlap'):
        t = read(phase+'_trials')
        assert set(t.method) == set(OVERLAPS)
        t['vs_parent'] = t.changed
        all_rows.append(t)
    out = pd.concat(all_rows, ignore_index=True)
    assert len(out) == 3600 and not out.duplicated(KEY+['method']).any()
    out['vs_parent'] = out.vs_parent.astype(int)
    save(out, 'trials')
    return out


def valid():
    frames = []
    for phase, methods in {**PILOTS, 'blend': ['times','scalar'], 'overlap': OVERLAPS}.items():
        for b in BANKS:
            v = read(f'{phase}_valid_{b}')
            frames.append(v[v.method.isin(methods)])
    df = pd.concat(frames, ignore_index=True)
    assert len(df) == 980 and not df.duplicated(KEY+['method']).any()
    assert df.groupby(KEY).annotation_sha256.nunique().eq(1).all()
    save(df, 'validation')
    diag = pd.concat([pd.read_csv(HERE/f'vote_diagnostic_{b}.csv') for b in BANKS])
    assert len(diag) == 60 and diag.groupby(KEY).membership_key.nunique().eq(1).all()
    save(diag, 'diagnostic')


def neural(t, winner):
    controls = read('blend_mlp')
    found = []
    for phase,m in [('space','conflict'), ('trust',winner), ('overlap','onlyf')]:
        df = read(phase+'_mlp')
        repeated = df.merge(controls, on=PAIR, validate='one_to_one')
        assert len(repeated) == 700
        np.testing.assert_allclose(repeated.cpu_mlp_x, repeated.cpu_mlp_y, atol=1e-6)
        scored = df[df.method.eq(m)]
        match = scored.merge(t, on=PAIR, validate='one_to_one')
        assert len(match) == len(scored) == 70
        np.testing.assert_allclose(match.one_nn_x, match.one_nn_y, atol=1e-6)
        found.append(scored)
    heads = pd.concat(found, ignore_index=True)
    save(heads, 'mlp')
    z = pd.concat([controls, heads]).pivot(index=KEY, columns='method', values='cpu_mlp').reset_index()
    z['originals'] = z[['fine_pc','pc','maxherding','uherding']].max(axis=1, skipna=False)
    return add_radius(z, 'cpu_mlp')


def add_radius(df, metric):
    ref = pd.read_csv(HERE/'vote_pc65.csv').dropna(subset=[metric])
    z = df.merge(ref[KEY+[metric]].rename(columns={metric:'pc65'}), on=KEY, how='left', validate='one_to_one')
    assert z.pc65.notna().eq(z.bank.eq('byol')).all()
    if metric == 'one_nn':
        assert (z.pc65.dropna() <= z.originals.loc[z.pc65.notna()]+1e-6).all()
    z['originals'] = z[['originals','pc65']].max(axis=1)
    return z


def report():
    winner = rank('trust', TRUST)
    t = trials(winner)
    valid()
    heads = neural(t, winner)
    q = paired(list(SETS))
    q = q.merge(t.pivot(index=KEY, columns='method', values='one_nn').reset_index(),
                on=KEY, validate='one_to_one')
    assert len(q) == 580
    q = add_radius(q, "one_nn")
    table = stats(q, '1NN', ARMS, [*REFS, 'published','with_npc','extended','budget_oracle'], [1400,2000])
    table += stats(heads, 'MLP', ['conflict', winner, 'onlyf'], REFS, [1400])
    save(pd.DataFrame(table), 'summary')
    for r, frame in [('1NN', q), ('MLP', heads)]:
        data = frame[frame.budget.le(1400)]
        for k,g in data.groupby(['bank', data.condition.str.replace(r'\d+$','',regex=True)]):
            for m in ('conflict',winner,'onlyf','meanf'):
                if m not in g: continue
                def line(ref):
                    d = (g[m]-g[ref]).round(6)
                    return f'{d.gt(0).sum()}/{len(d)} {d.mean():+.3f}'
                print(r, *k, m, line('originals'), line('scalar' if m in OVERLAPS else 'times'))


if __name__ == '__main__':
    report()

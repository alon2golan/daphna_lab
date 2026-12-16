"""Change only target weights in the ordinary fixed-radius ProbCover greedy loop."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy.sparse import load_npz

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "selection_pilot_20261212"))
from bank import validated, membership, local, CASE, metadata, CACHE, digest

ABL = BASE / "classifier_grid_20261212/ablations"
R85 = "9b097b2ef98637a242369de5f75087258dea9799a68fc48bf894bda085bd33fb"
PILOT = ("unit", "pc_error", "pc_mass", "pc_votes", "pc_gap", "pc_local_gap")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-20)


def pick(graph, covered, omega, count=100, forbidden=None):
    """Exact incremental ProbCover counts, stable ties by eligible pool order."""
    assert graph.has_canonical_format and omega.dtype == np.int64 and omega.min() >= 0
    w = omega.copy()
    w[covered] = 0
    degree = graph @ w
    if forbidden is not None:
        degree[forbidden] = -1
    batch = []
    for _ in range(count):
        i = int(degree.argmax())
        if degree[i] == 0:
            w = (~covered).astype(np.int64)
            degree = graph @ w
            if forbidden is not None:
                degree[forbidden] = -1
            i = int(degree.argmax())
            assert degree[i] > 0
        batch.append(i)
        ids = graph.indices[graph.indptr[i]:graph.indptr[i+1]]
        ids = ids[~covered[ids]]
        covered[ids] = True
        for j in ids:
            if w[j]:
                degree[graph.indices[graph.indptr[j]:graph.indptr[j+1]]] -= w[j]
        assert degree[i] == 0
    return np.array(batch)


def weight(name, z, near, g, covered, current, selected, observed):
    # 'observed' contains only the current labeled prefix.
    if name == 'unit' or not len(selected):
        return np.ones(len(z), dtype=np.int64)
    if name.startswith('pc_boundary_'):
        import boundary
        return boundary.weight(name[len('pc_boundary_'):],z,near,current,observed,selected,
                               .85 if len(z)==57847 else .65)
    _, owner = np.unique(observed, return_inverse=True)
    centers = np.zeros((owner.max()+1, z.shape[1]), dtype=z.dtype)
    np.add.at(centers, owner, z[selected])
    logits = z @ unit(centers).T
    if name == 'pc_every_holdout':
        import holdout
        pred = holdout.predict(z,selected,owner,current,centers,logits)
    else:
        pred = logits.argmax(1)
    if name.startswith('pc_every_region'):
        import region
        return region.score(name[len('pc_every_'):],current,pred,owner,near,covered)
    nearest = owner[current]
    if name.startswith('pc_every_two'):
        import region
        return region.top_two(name[len('pc_every_'):],logits,pred,nearest,near,covered)
    wrong = (pred != nearest).astype(np.int64)
    if name in ('pc_balance', 'pc_sqrt', 'pc_supply', 'pc_demand', 'pc_local_balance'):
        n = np.bincount(owner)[pred]
        if name == 'pc_supply':
            return np.rint(100000 / np.bincount(owner)[nearest]).astype(np.int64)
        if name == 'pc_demand':
            return np.rint(10000 * np.bincount(pred)[pred] / n).astype(np.int64)
        if name == 'pc_sqrt':
            n = np.sqrt(n)
        return np.rint(100000 / n).astype(np.int64)
    if name in ('pc_local_margin', 'pc_margin', 'pc_local_conflict', 'pc_conflict'):
        if name.endswith('margin'):
            top = np.partition(logits, -2, axis=1)[:, -2:]
            gap = top[:, 1] - top[:, 0]
            return np.rint(100000*np.exp(-gap / max(gap.mean(),1e-6))).astype(np.int64)
        gap = logits.max(1)-logits[np.arange(len(z)), nearest]
        return np.rint(100000 * gap).astype(np.int64)
    if name in ('pc_reopen_once','pc_reopen_decay','pc_reopen_quarter','pc_reopen_tenth'):
        if name in ('pc_reopen_quarter','pc_reopen_tenth'):
            return np.where(covered, wrong, 4 if name=='pc_reopen_quarter' else 10)
        times = np.bincount(g[selected].indices,minlength=len(covered))
        if name == 'pc_reopen_once':
            return np.where(covered, wrong*(times==1), 1)
        return np.where(covered, np.rint(100000*wrong/(1+times)), 100000).astype(np.int64)
    if name == 'pc_blend':
        return 1 + wrong
    if name == 'pc_anchor':
        return 2 - wrong
    if name == 'pc_rescue':
        return g @ ((1+wrong) * ~covered)
    if name in ('pc_reopen_direct', 'pc_reopen_local_direct'):
        return np.where(covered, wrong, 1)
    if name == 'pc_error':
        return wrong
    if name == 'pc_mass':
        return g @ (wrong * ~covered)
    votes = pred[near]
    if name in ('pc_every_expected','pc_every_distinct','pc_every_mode'):
        import agreement
        return agreement.score(name,votes,nearest,len(centers))
    same = (votes == nearest[:, None]).sum(1)
    if name.startswith("pc_every_owner_"):
        # Is the nearest label itself trusted? No true class enters the score.
        doubt=(votes[selected]!=owner[:,None]).sum(1)[current]
        times=np.bincount(g[selected].indices,minlength=len(covered))
        if name=='pc_every_owner_drop':
            return np.where(covered,doubt,13)
        if name=='pc_every_owner_vote':
            return np.rint(100000*doubt/(1+times)).astype(np.int64)
        if name=='pc_every_owner_joint':
            return np.rint(100000*doubt*(13-same)/(1+times)).astype(np.int64)
        if name=='pc_every_owner_both':
            return np.where(covered,doubt*(13-same),169)
        raise ValueError(name)
    if name.startswith('pc_every_group_'):
        # Count images assigned by geometry, without using a hidden annotation.
        times = np.bincount(g[selected].indices,minlength=len(covered))
        score = (13-same)/(1+times)
        score[selected] = 0
        if name=='pc_every_group_quota':
            score /= 1 + np.bincount(pred[selected],minlength=len(centers))[pred]
        elif name=='pc_every_group_share':
            mass = np.bincount(pred,weights=score)
            score *= np.bincount(pred)[pred] / np.maximum(mass[pred],1e-12)
        elif name=='pc_every_group_mix':
            score += 13 * (~covered)
        elif name=='pc_every_group_agree':
            score *= (pred != nearest)
        else:
            raise ValueError(name)
        return np.rint(100000*score).astype(np.int64)
    if name == 'pc_every_plus':
        return 13*(~covered) + (13-same)
    if name == 'pc_reopen_votes':
        return np.where(covered, 13 - same, 13)
    if name in ('pc_every_once', 'pc_every_decay', 'pc_reopen_capped'):
        times = np.bincount(g[selected].indices,minlength=len(covered))
        if name == 'pc_every_once':
            return (13-same)*(times<=1)
        if name == 'pc_reopen_capped':
            return np.where(covered, (13-same)*(times==1), 13)
        return np.rint(100000*(13-same)/(1+times)).astype(np.int64)
    if name in ('pc_every_vote','pc_every_holdout','pc_every_local_vote'):
        return 13 - same
    if name == 'pc_votes':
        return votes.shape[1] - same
    counts = np.zeros((len(z), len(centers)), dtype=np.int16)
    np.add.at(counts, (np.arange(len(z))[:, None], votes), 1)
    if name in ('pc_reopen_gap', 'pc_reopen_local_gap'):
        return np.where(covered, counts.max(1) - same, 13)
    if name == 'pc_every_local_gap':
        return counts.max(1) - same
    if name == 'pc_coherence':
        return counts.max(1).astype(np.int64)
    if name == 'pc_local_rescue':
        return 13 + counts.max(1) - same
    if name == 'pc_strong':
        return 1 + np.maximum(0, 2 * counts.max(1) - 13) * wrong
    if name == 'pc_local_mass':
        return g @ ((counts.max(1) - same) * ~covered)
    if name == 'pc_discovery':
        # number of local class votes that have no nearby labeled representative
        return (votes != nearest[near]).sum(1) + 1
    if name in ('pc_gap', 'pc_local_gap'):
        return counts.max(1) - same
    raise ValueError(name)


def order(name, x, z, near, g, y, parent, edges=None, *, score=weight, choose=None):
    history = np.empty(0, dtype=int)
    covered = np.zeros(len(x), dtype=bool)
    current = np.zeros(len(x), dtype=int)
    best = np.full(len(x), -np.inf)
    if name.startswith('pc_closer_'):
        import closer
        assert edges is not None
        threshold=np.full(len(x),-np.inf,dtype=np.float32)
        name=name.replace('pc_closer_','pc_')
        if name=='pc_unit':
            name='unit'
    for b in range(0, 2000, 100):
        w = score(name, z, near, g, covered, current, history, y[history])
        if edges is not None:
            if choose is None:
                batch=closer.choose(g,edges,threshold,history,w)
            else:
                batch=choose(g,edges,threshold,history,w,current)
            closer.update(g,edges,threshold,batch)
            covered=np.isfinite(threshold)
        elif name.startswith(('pc_reopen_', 'pc_every_')):
            # Old labels may have left unrepresented targets. New centers still cover at once.
            current_mask = np.zeros(len(x), dtype=bool)
            current_mask[history] = True
            batch = pick(g, current_mask, w, forbidden=history)
            covered |= current_mask
        else:
            batch = pick(g, covered, w)
        if b == 0 or (name == 'unit' and edges is None):
            np.testing.assert_array_equal(batch, parent[b:b+100])
        history = np.r_[history, batch]
        if name != 'unit' and b < 1900:
            sim = x @ x[batch].T
            k = sim.argmax(1)
            v = sim[np.arange(len(x)), k]
            current = np.where(v > best, k+b, current)
            best = np.maximum(v, best)
    assert len(np.unique(history)) == 2000
    return history


def evaluate(name, bank, c, meta, eligible, y, selected, parent, x, queries, truth, nv, nearest=None):
    if nearest is None:
        pred = queries @ x[selected].T
    out = []
    for b in range(100, 2001, 100):
        ids = selected[:b]
        closest = pred[:, :b].argmax(axis=1) if nearest is None else nearest[b]
        correct = y[ids[closest]] == truth
        out.append(dict(bank=bank, condition=c, method=name, budget=b, seed=0,
                        annotation_sha256=meta['annotations'][c][1],
                        membership_key=membership(eligible[ids], y[ids]),
                        changed=len(np.setdiff1d(ids, parent[:b])),
                        val_nn=correct[:nv].mean()*100, one_nn=correct[nv:].mean()*100))
    return pd.DataFrame(out)


def run(bank, names, cases):
    x, near, g, eligible, labels, test, truth = validated(bank)
    max_based = all(name.startswith('mh_') for name in names)
    assert all(m.startswith('mh_')==max_based for m in names)
    baseline = 'maxherding' if max_based else 'probcover'
    if bank == 'imagenet50':
        path = CACHE / 'radius_screen_20261212/imagenet50/pc_r085/graph.npz'
        assert digest(path) == R85
        g = load_npz(path).astype(bool).tocsr()
    g.sort_indices()
    assert (g != g.T).nnz == 0 and g.diagonal().all()
    full = np.load(local(CASE[bank][1]), mmap_mode='r')
    meta = metadata(bank)
    val = np.setdiff1d(np.arange(len(full)), eligible)
    clean = np.load(local(Path(meta['annotations']['clean'][0])))
    queries = unit(np.vstack([full[val], test]))
    truth = np.r_[clean[val], truth]
    x = unit(x)
    parent = np.load(ABL/'long_grid/orders'/bank/(baseline+'.npz'))['ids'][:2000]
    results = pd.read_csv(BASE / ('cov085_20261215/accuracy.csv' if bank == 'imagenet50' and not max_based
                                  else f'adaptive_coverage/split_20261208/exports/{bank}/accuracy.csv'))
    dest = HERE / bank
    z_local = None
    edges = None
    matrices = None
    percentiles = None
    frozen = {}
    if bank != 'imagenet50':
        assert 'cifar100n' in cases or cases == ['all']
    for c in labels if cases == ['all'] else cases:
        if c not in labels:
            assert c == 'cifar100n' and bank == 'imagenet50'
            continue
        folder = dest / 'orders' / c
        folder.mkdir(parents=True, exist_ok=True)
        y = labels[c]
        for name in names:
            path = folder / f'{name}.csv'
            if path.exists():
                continue
            start = time.monotonic()
            if 'local' in name and z_local is None:
                z_local = unit(np.load(ABL/'class_metric/cache'/bank/'L_unit_x.npy'))
            z = z_local if 'local' in name else x
            closest = None
            if name.startswith(('pc_rank_', 'mh_rank_', 'pc_fraction_')):
                if name not in frozen:
                    if name.startswith('pc_fraction_'):
                        import fraction
                        if matrices is None:
                            matrices = fraction.support(g,near)
                        order_ids = fraction.order(name,g,near,parent[:100],matrices)
                    else:
                        import closer, ranks
                        if percentiles is None:
                            edges=closer.distances(bank,g,x)
                            percentiles=ranks.prepare(g,edges)
                        order_ids=ranks.order(name,bank,g,edges,parent,percentiles)
                    assert len(np.unique(order_ids))==len(order_ids)==2000
                    sim = queries @ x[order_ids].T
                    frozen[name] = order_ids, {b:sim[:,:b].argmax(1) for b in range(100,2001,100)}
                    del sim
                selected,closest = frozen[name]
            elif max_based:
                import max_weight
                selected = max_weight.order(bank, name, x, z, near, g, y, parent, weight)
            elif name.startswith('pc_switch_'):
                import closer, switch
                if edges is None:
                    edges=closer.distances(bank,g,x)
                selected=switch.order(name,x,z,near,g,edges,y,parent[:100])
            elif name.startswith('pc_closer_'):
                import closer
                if edges is None:
                    edges = closer.distances(bank,g,x)
                selected = order(name,x,z,near,g,y,parent,edges)
            else:
                selected = order(name, x, z, near, g, y, parent)
            scores = evaluate(name, bank, c, meta, eligible, y, selected, parent, x, queries, truth, len(val),closest)
            ref = results[(results.condition==c) & (results.method==baseline)].sort_values('budget')
            n = 20 if name in ('unit','mh_unit') else 1
            np.testing.assert_array_equal(scores.membership_key[:n], ref.membership_key[:n])
            np.testing.assert_allclose(scores.one_nn[:n], ref.one_nn[:n], atol=.041)
            np.savez_compressed(path.with_suffix('.npz'), local=selected, rows=eligible[selected], known=y[selected])
            scores.to_csv(path, index=False, float_format='%.8f')
            print(bank, c, name, 'val 1NN', round(scores.val_nn[:14].mean(), 3),
                  'changed @1400', scores.changed[13], 'time', round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--banks", nargs="+", default=list(CASE))
    p.add_argument("--cases", nargs="+", default=['clean','cifar100n'])
    p.add_argument("--names", nargs="+", default=PILOT)
    args = p.parse_args()
    for bank in args.banks:
        run(bank, args.names, args.cases)

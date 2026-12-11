"""Keep both released AUM decisions for acquisition. Use the stock outer mask for training."""
import copy
import hashlib
import inspect
import json
from pathlib import Path
import textwrap

import numpy as np

PIN = "4ec2461e21c1e8f490dccbc1892b48a740dc2ac4d99f24d5f07683af023e6a4d"


def uncovered(edges, clean, n):
    available = np.ones(n, dtype=bool)
    available[edges.y[np.isin(edges.x, clean)].to_numpy()] = False
    return available


def scenario_weights(npc, inner_ids):
    n = len(npc.relevant_indices)
    outer = np.arange(len(npc.l_set_clean))
    inner = np.flatnonzero(np.isin(npc.relevant_indices, inner_ids))
    if len(inner) != len(inner_ids):
        raise ValueError("Unexpected inner AUM center")
    a = uncovered(npc.full_graph, outer, n)
    b = uncovered(npc.full_graph, inner, n)
    return .5 * (a.astype(int) + b.astype(int))


def make_selector(fn):
    src = textwrap.dedent(inspect.getsource(fn))
    initial = "initial_l_set_clean = np.arange(len(self.l_set_clean))"
    covered = "covered_samples = cur_df.y[edge_from_seen].unique()"
    degree = "degrees = np.bincount(cur_df.x, minlength=len(self.relevant_indices))"
    if src.count(initial) != 1 or src.count(covered) != 2 or src.count(degree) != 1:
        raise ValueError("Pinned selector no longer matches the intervention")
    src = src.replace(initial,"weight = scenario_weights(self, self.inner_ids)\n    " + initial)
    src = src.replace(covered,"covered_samples = np.flatnonzero(weight == 0)")
    src = src.replace(degree,"degrees = np.bincount(cur_df.x, weights=weight[cur_df.y.to_numpy()], minlength=len(weight))")
    scope = dict(fn.__globals__, scenario_weights=scenario_weights)
    exec(compile(src, "<NPC with the mean of two AUM coverage gains>", "exec"), scope)
    return scope["select_samples"]


def replay(fn, npc, state, inner_ids):
    class StopAfterSelection(Exception):
        pass

    class Probe:
        def identify_noisy_samples(self, l_set, u_set):
            raise StopAfterSelection(np.asarray(l_set)[-100:].copy())

    obj = copy.copy(npc)
    obj.delta_scheduler = copy.deepcopy(npc.delta_scheduler)
    obj.inner_ids = inner_ids
    obj.lnl_obj = Probe()
    try:
        np.random.set_state(state)
        fn(obj)
    except StopAfterSelection as end:
        return end.args[0]
    finally:
        np.random.set_state(state)
    raise ValueError("Expected the released detector after the first 100 selections")


def digest_ids(ids):
    return hashlib.sha256(np.sort(np.asarray(ids,dtype="<i8")).tobytes()).hexdigest()


def install(official, target):
    from pycls.al.npc import NPC
    original = NPC.select_samples
    if hashlib.sha256(Path(inspect.getfile(original)).read_bytes()).hexdigest() != PIN:
        raise ValueError("Different released NPC source")
    changed = make_selector(original)
    old_filter = official.LearningWithNoisyLabels.identify_noisy_samples
    active = False
    inner_ids = np.empty(0, dtype=int)
    inner_population = np.empty(0, dtype=int)
    records = []

    def record_filter(self, l_set, u_set, *args, **kwargs):
        nonlocal inner_ids, inner_population
        result = old_filter(self, l_set, u_set, *args, **kwargs)
        if active:
            inner_population = np.asarray(l_set).copy()
            mask = np.asarray(result[0])
            if mask.dtype != bool or mask.shape != inner_population.shape:
                raise ValueError("Unexpected released AUM mask")
            inner_ids = inner_population[mask].copy()
        return result

    def select(self):
        nonlocal active
        if self.budget_size != 100 or self.cfg.MODEL.NUM_CLASSES != 100 or self.delta_scheduler.current_delta != .65 or self.cfg.ACTIVE_LEARNING.NOISE_DROPOUT:
            raise ValueError("Unmatched NPC acquisition configuration")
        acquired = np.r_[self.l_set_clean, self.l_set_noisy]
        np.testing.assert_array_equal(np.sort(acquired), np.sort(inner_population))
        self.inner_ids = inner_ids.copy()
        outer = np.asarray(self.l_set_clean)
        record = dict(previous_budget=len(acquired), inner_kept=len(inner_ids), outer_kept=len(outer),
                      decisions_different=len(np.setxor1d(outer,inner_ids)), inner_sha=digest_ids(inner_ids), outer_sha=digest_ids(outer))
        if len(acquired) == 100:
            state = np.random.get_state()
            stock = replay(original, self, state, outer)
            same = replay(changed, self, state, outer)
            np.testing.assert_array_equal(same, stock)
            record["equal_mask_second_batch_exact"] = True
        active = True
        try:
            result = changed(self)
        finally:
            active = False
        records.append(record)
        temp = target.with_suffix(".pending")
        temp.write_text(json.dumps(records,indent=2))
        temp.replace(target)
        return result

    official.LearningWithNoisyLabels.identify_noisy_samples = record_filter
    NPC.select_samples = select

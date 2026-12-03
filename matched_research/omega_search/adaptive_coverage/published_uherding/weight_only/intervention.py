"""Apply one effective-weight change to an in-memory, checksum-verified release."""
import hashlib
import inspect
import json
from pathlib import Path
import textwrap

import numpy as np


SUPPORT = "released_uherding_support"
UNIT = "released_uherding_unit"


def weights(graph, relevant, purchased, method):
    if method not in (SUPPORT, UNIT) or not 0 < purchased < len(relevant):
        raise ValueError("Unexpected acquisition weight request")
    result = np.ones(len(relevant), dtype=np.float32)
    if method == SUPPORT:
        induced = graph[relevant][:, relevant]
        open_targets = induced[:purchased].getnnz(axis=0) == 0
        result[:] = induced @ open_targets.astype(np.int64)
        if not np.any(result[purchased:]):
            result[purchased:] = 1
    result[:purchased] = 0
    return result


def recompile(original, source):
    definitions = {}
    exec(compile(source, inspect.getsourcefile(original), "exec"), original.__globals__, definitions)
    return definitions[original.__name__]


def source(function):
    return textwrap.dedent(inspect.getsource(function))


def selector(base, graph, method, trace, anchor=None):
    import torch
    select = source(base.select_samples)
    assignment = "uncertainties = orig_uncertainties\n"
    if select.count(assignment) != 1:
        raise ValueError("The released selector's effective-weight assignment changed")

    class Effective(base):
        def effective_weight(self, ordinary):
            if method == "margin" or not len(self.lSet):
                return ordinary
            if not hasattr(self, "_effective"):
                values = weights(graph, self.relevant_indices, len(self.lSet), method)
                trace["weight_sha"] = hashlib.sha256(values.tobytes()).hexdigest()
                trace["targets"] = len(values)
                self._effective = torch.as_tensor(values, device=ordinary.device).reshape_as(ordinary)
            return self._effective

    if anchor is None:
        Effective.select_samples = recompile(base.select_samples, select.replace(
            assignment, "uncertainties = self.effective_weight(orig_uncertainties)\n"))
        return Effective

    # A replay needs the original permutation, normalized features and min-distance
    # bandwidth. Skip only materializing kernels when all geometric inputs match.
    init = source(base.__init__)
    kernel = "    self.kernel_fn = self.construct_kernel_fn(kernel_name=kernel)"
    paths = "    self.coverage_path = self.cfg.COVERAGE_PATH"
    if init.count(kernel) != 1 or init.count(paths) != 1 or init.index(kernel) > init.index(paths):
        raise ValueError("Changed release constructor")
    Effective.__init__ = recompile(base.__init__, init[:init.index(kernel)] + init[init.index(paths):])
    stop = "    aSetLoader.dataset.no_aug = False\n"
    if select.count(stop) != 1:
        raise ValueError("Changed release activation block")
    ordinary = recompile(base.select_samples, select[:select.index(stop)+len(stop)] + "    return orig_uncertainties\n")

    def replay(self):
        np.testing.assert_array_equal(self.lSet, anchor["previous"])
        np.testing.assert_array_equal(self.uSet, anchor["candidate"])
        measured, canonical = float(self.delta), float(anchor["bandwidth"])
        if measured != canonical:
            pairs = torch.pdist(self.lSet_features.to(device=self.device,dtype=torch.float64))
            exact = float(pairs[pairs>0].min().item())
            diagnostics = dict(device=torch.cuda.get_device_name(),measured_float32=measured,
                               reference_a5000_float32=canonical,direct_float64=exact)
            with (Path(self.cfg.EXP_DIR)/"bandwidth_mismatch.json").open("w") as handle:
                json.dump(diagnostics,handle)
            raise ValueError(f"Release certificate requires exact A5000 bandwidth: {diagnostics}")
        self.effective_weight(ordinary(self))
        if trace["weight_sha"] != str(anchor["weight_sha"]):
            raise ValueError("Replay weight differs from released greedy acquisition")
        picked = anchor["picked"]
        return picked, np.setdiff1d(self.total_uSet, picked)

    Effective.select_samples = replay
    return Effective

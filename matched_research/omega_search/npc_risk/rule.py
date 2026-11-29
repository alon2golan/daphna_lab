"""One replacement in the published NPC selector: uncovered target count -> target mass."""
import hashlib
import inspect
import textwrap
from pathlib import Path

import numpy as np

NPC_SHA = "4ec2461e21c1e8f490dccbc1892b48a740dc2ac4d99f24d5f07683af023e6a4d"
DEGREE = "degrees = np.bincount(cur_df.x, minlength=len(self.relevant_indices))"
BEGIN = "initial_l_set_clean = np.arange(len(self.l_set_clean))"


def target_degrees(edges, weight, acquired):
    degrees = np.bincount(edges.x, weights=weight[np.asarray(edges.y)], minlength=len(weight))
    # If every eligible candidate has zero remaining mass, recover the original
    # count and its released random tie-breaking. The caller masks acquired rows.
    degrees[acquired] = 0
    if not np.any(degrees > 0):
        return np.bincount(edges.x, minlength=len(weight))
    return degrees


def patched(source, namespace, get_weights):
    source = textwrap.dedent(source.replace("\r\n", "\n"))
    if source.count(DEGREE) != 1 or source.count(BEGIN) != 1:
        raise ValueError("Unexpected release selector source")
    source = source.replace(BEGIN,"omega = risk_targets(self)\n    "+BEGIN).replace(
        DEGREE,"degrees = risk_degrees(cur_df, omega, curr_l_set)")
    ns=dict(namespace,risk_targets=get_weights,risk_degrees=target_degrees)
    exec(compile(source,"<Netta NPC: uncovered target mass>","exec"),ns)
    return ns["select_samples"]


def install(matrix, target_weights, mode):
    from pycls.al.npc import NPC
    fn = NPC.select_samples
    if hashlib.sha256(Path(inspect.getfile(fn)).read_bytes()).hexdigest()!=NPC_SHA:
        raise ValueError("Changed Netta NPC source")
    def get_weights(npc):
        kept=np.asarray(npc.l_set_clean,dtype=np.int64)
        if mode=="unit" or len(kept)<2:
            return np.ones(len(npc.relevant_indices))
        y=np.asarray(npc.lnl_obj.train_data.noisy_labels)[kept]
        # Same matrix, same rank probabilities and same observed-label risk as herding.
        w=target_weights(matrix, kept, y, "bootstrap")
        if mode=="risk_only":
            w-=1
        elif mode!="additive":
            raise ValueError(mode)
        return w[npc.relevant_indices]
    NPC.select_samples=patched(inspect.getsource(fn),fn.__globals__,get_weights)

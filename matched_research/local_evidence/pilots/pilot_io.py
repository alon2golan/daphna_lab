"""Environment paths shared by the exploratory runs."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
OUTPUT = Path(os.environ["NPC_PILOT_OUTPUT"])
RUNS = Path(os.environ["NPC_RELEASED_RUNS"])
INPUTS = Path(os.environ["NPC_BYOL_INPUTS"])
GRAPH = Path(os.environ["NPC_ARCHIVED_GRAPH"])
OUTPUT.mkdir(parents=True, exist_ok=True)


def train_labels():
    import numpy as np
    from score import npc

    path = Path(os.environ["NPC_CLEAN_TRAIN_LABELS"])
    if npc.file_sha256(path) != npc.BANK_HASHES["train_targets"]:
        raise ValueError("Unexpected annotation bank")
    return np.load(path)

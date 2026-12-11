"""One serial CPU fitter; new four-budget and fourteen-budget exports appear incrementally."""
import json
import os
import shutil
import time

import numpy as np
import torch
from prepare import CASES,DATA,ROOT
import nearest
import native


def config():
    torch.set_num_threads(1)
    return native.adapters.configuration(dataset="cifar100",epochs=300,seed=0,workers=0)


def publish(src,dest):
    temp=dest.with_suffix(".pending")
    shutil.copyfile(src,temp);temp.replace(dest)


def run():
    native.DATA=DATA; native.CASES=CASES;native.ROOT=DATA/"fits"
    native.ROOT.mkdir(exist_ok=True)
    target=native.ROOT/"manifest.json"
    if not target.exists():target.symlink_to(ROOT/"manifest.json")
    native.config=config;nearest.DATA=DATA;nearest.CASES=CASES;nearest.ROOT=ROOT
    original=nearest.save
    def save(path,rows):
        original(path,rows)
        if path.name=="native.csv":publish(path,ROOT/"native.csv")
    native.save=save
    # Poll only for completed atomic acquisition orders. No partial order is scored.
    prior=set()
    while True:
        files={f.name for f in (DATA/"orders").glob("*.npy") if ".pending." not in f.name}
        if files-prior:
            nearest.run()
            native.evaluate_all()
            prior=files
        if len(prior)==5+len(CASES):
            print("All local trajectories and native checkpoints evaluated",flush=True)
            return
        time.sleep(12)


if __name__=="__main__":run()

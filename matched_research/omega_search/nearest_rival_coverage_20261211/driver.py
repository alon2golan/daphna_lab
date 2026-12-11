"""Share the native two-representative evaluator and complete raw-feature 1NN scorer."""
import argparse
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

from choose import BANKS, ROOT, METHOD


def load(name,digest):
    path=ROOT/"pinned"/(name+".py")
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(f"Changed reference helper {name}")
    spec=importlib.util.spec_from_file_location("frozen_"+name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def do(bank,mode,index):
    ref=load("study","6929902baa81012532afa0e4fd2350791b4f55ff218a41d80c93a47bb641fc32")
    ref.ROOT=ROOT
    ref.METHOD=METHOD
    if mode=="nearest":
        helper=load("pilot","ca22671bcdeffc9f0dd978f350b40447a88fc1a04ab371a52c5ebd113ad52d27")
        helper.ROOT=ROOT
        helper.METHOD=METHOD
        helper.nearest(bank)
        import statistics_report as stats
        stats.score(bank,"one_nn")
    elif mode=="export":
        import statistics_report as stats
        all_tasks=ref.task_list(bank)
        if not stats.promotes(bank):
            ref.task_list=lambda _: [(c,m) for c,m in all_tasks if c in ("clean","cifar100n")]
        ref.evaluate(bank,mode,None)
        stats.score(bank,"mlp")
    else:
        ref.evaluate(bank,mode,index)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank",choices=BANKS)
    cli.add_argument("mode",choices=("nearest","prepare","fit","export"))
    cli.add_argument("index",type=int,nargs="?")
    a=cli.parse_args()
    do(a.bank,a.mode,a.index)

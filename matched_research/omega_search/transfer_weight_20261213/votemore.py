"""Expand verified screen successes. The paired CIFAR-100N arms are carried with CIFAR."""
import csv
import sys
from tasks import HERE
from votefull import finish


def approved():
    with (HERE/"vote_screen.csv").open() as f:
        entries=list(csv.DictReader(f))
    scheduled=set((HERE/"votefull.txt").read_text().splitlines())
    for t in entries:
        if t["condition"]!="clean" or t["advance"]!="True" or t["trial"]!="True":continue
        key=t["bank"]+" clean "+t["method"]
        if key in scheduled:continue
        yield key
        if t["bank"]!="imagenet50":yield t["bank"]+" cifar100n "+t["method"]


if __name__=="__main__":
    if len(sys.argv)==1:
        for s in approved():print(s)
    else:finish(int(sys.argv[1]),"votemore")

"""Independently replay the stock authors' MaxHerding on the entire eligible STL pool."""
import ast
import hashlib
import json
import sys
import types
import urllib.request
from unittest.mock import patch
import numpy as np
import torch
from study import ROOT,data,B

COMMIT="75299cd2acaba2a47d5f5218f2b55c28f308aaf7"
PINS={"al/herding":"add47eca49181f4be09c5599405e54d26ed27f33b74b292f594c4e6648910691","utils/io":"c10a2c4a1bc96f2c14481af6c38c4b868f7009e80525f7a30919167ee78636b1","utils/metrics":"b5d9adbe774cdc285c2e046fff3d6b0b74d01ce2a1b65174f2aa6a94265e310a"}


def code(name):
    url=f"https://raw.githubusercontent.com/BorealisAI/uherding/{COMMIT}/deep-al/pycls/{name}.py"
    s=urllib.request.urlopen(url).read()
    assert hashlib.sha256(s).hexdigest()==PINS[name]
    return s.decode()


def run():
    x=data("train_features")
    token=object()
    modules={n:types.ModuleType(n) for n in ("pycls","pycls.datasets","pycls.datasets.utils","pycls.utils","pycls.utils.io","pycls.utils.metrics")}
    for name,m in modules.items():
        if "." in name:
            parent,k=name.rsplit(".",1);setattr(modules[parent],k,m)
    for name,fn in (("io","compute_cand_size"),("metrics","compute_coverage")):
        s=code("utils/"+name)
        node=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name==fn)
        module=modules["pycls.utils."+name]
        module.__dict__.update(torch=torch,np=np)
        exec(compile(ast.get_source_segment(s,node),name,"exec"),module.__dict__)
    def loader(name,seed,*,train,is_diffusion,feature_type,dataset):
        assert (name,seed,train,is_diffusion,feature_type,dataset)==("STL10",0,True,False,"simclr",token)
        return x
    modules["pycls.datasets.utils"].load_features=loader
    namespace={}
    with patch.dict(sys.modules,modules):
        exec(compile(code("al/herding"),"official_herding.py","exec"),namespace)
    class Settings(dict):
        __getattr__=dict.__getitem__
    cfg=Settings(DATASET={"NAME":"STL10"},RNG_SEED=0,ACTIVE_LEARNING=Settings(UNC_FEATURE="simclr",FEATURE="simclr"))
    hist=np.empty(0,int);rest=np.arange(5000)
    with np.load(ROOT/"orders/maxherding.npz") as f:original=f["rows"]
    differences=[]
    for b in B:
        selector=namespace["Herding"](cfg,hist,rest,100,1,None,dataset=token,permute=False)
        q,left=selector.select_samples();hist=np.r_[hist,q];rest=left
        differences.append(dict(budget=b,matching_ordered=int((hist==original[:b]).sum()),intersection=len(np.intersect1d(hist,original[:b]))))
    np.save(ROOT/"authors_maxherding.npy",hist)
    audit=dict(commit=COMMIT,pins=PINS,exact_original=bool(np.array_equal(hist,original)),rows=5000,counts=differences)
    (ROOT/"source_replay.json").write_text(json.dumps(audit,indent=2))
    print("Primary evaluations use authors_maxherding.npy",flush=True)


if __name__=="__main__":run()

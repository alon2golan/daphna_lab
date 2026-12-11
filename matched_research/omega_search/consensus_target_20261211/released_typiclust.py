"""Pinned released TypiClust, with only its feature file mapped to the native eligible BYOL bank."""
import hashlib
import importlib.util
import json
import os
from functools import partial
from pathlib import Path
import numpy as np

P=Path("/cs/labs/daphna/tomn/projects")
SRC=P/"imagenet50_covsplit_20261208"
OUT=P/"covherding_consensus_target_20261211/imagenet50"
RELEASE=P/"cifar100_partition_weights_20261203/published_typiclust/typiclust.py"
LOADER=P/"cifar100_published_controls_45k_20261129/sources/features.py"
SOURCE_SHA="f53ee21251e0d58115a340ba8eb57ca7a1e6b93fcdec0ac14fa13f07d777d229"
LOADER_SHA="4f39a05b230490f0d1720c39ac55bd5793461dd039d4e52cf0b521955a69ac79"


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(8<<20),b""):
            h.update(part)
    return h.hexdigest()


def load(path,name,digest):
    assert sha(path)==digest
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run():
    import faiss,sklearn,pandas
    code=load(RELEASE,"pinned_typiclust",SOURCE_SHA)
    loader=load(LOADER,"pinned_features",LOADER_SHA)
    ip=SRC/"inputs/eligible.npy"; vp=SRC/"inputs/validation.npy"
    assert sha(ip)=="1177350899915a39aeb691ff6b823873f9dcd4ed9bfeaae149427eb245570f3e"
    assert sha(vp)=="0e6ef6df9cd7c9f1c61f7cc8c0c3364bffa4638d33f5b40d068f7dfba62293aa"
    ids=np.load(ip);assert len(ids)==57847 and not np.intersect1d(ids,np.load(vp)).size
    fpath=SRC/"inputs/bank/train_features.npy"
    assert sha(fpath)=="a1721271472ba9b2731bf2261a2f10f4e6ee6ad089adc34402317bbac0c642ab"
    raw=np.load(fpath,mmap_mode="r")
    ep=SRC/"npc_reference/inputs/train_features.npy"
    subset=np.load(ep,mmap_mode="r")
    assert subset.shape==(len(ids),2048)
    for lo in range(0,len(ids),512):
        np.testing.assert_array_equal(subset[lo:lo+512],raw[ids[lo:lo+512]])
    loader.DATASET_FEATURES_DICT["train"]["IMAGENET50"]=str(ep)
    code.ds_utils=loader
    # The original scikit-learn 1.0.2 MiniBatchKMeans defaults to n_init=3.
    code.MiniBatchKMeans=partial(code.MiniBatchKMeans,n_init=3)
    # Use the identical exact IndexFlatL2 operation in the available CPU build.
    code.faiss.index_cpu_to_all_gpus=lambda index:index
    np.random.seed(0)
    folder=OUT/"orders"
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/"released_typiclust.npz"
    history=np.empty(0,dtype=int)
    if dest.exists():
        with np.load(dest) as old:
            history=old["local"]
            np.testing.assert_array_equal(ids[history],old["rows"])
            assert old["source_sha256"].item()==SOURCE_SHA and old["eligible_sha256"].item()==sha(ip)
            np.random.set_state(("MT19937",old["rng"],int(old["rng_pos"]),int(old["rng_has_gauss"]),float(old["rng_cached"])))
    unlab=np.setdiff1d(np.arange(len(ids)),history)
    cfg={"DATASET":{"NAME":"IMAGENET50"},"RNG_SEED":0}
    for b in range(len(history)+100,1401,100):
        selector=code.TypiClust(cfg,history,unlab,100,is_scan=False)
        chosen,rest=selector.select_samples()
        assert len(chosen)==len(np.unique(chosen))==100 and not np.intersect1d(chosen,history).size
        np.testing.assert_array_equal(rest,np.setdiff1d(unlab,chosen))
        history=np.r_[history,chosen];unlab=rest
        state=np.random.get_state()
        tmp=dest.with_suffix(".pending.npz")
        np.savez(tmp,local=history,rows=ids[history],rng=state[1],rng_pos=state[2],rng_has_gauss=state[3],rng_cached=state[4],eligible_sha256=sha(ip),source_sha256=SOURCE_SHA)
        os.replace(tmp,dest)
        print("Verified TypiClust budget",b,flush=True)
    (OUT/"typiclust_audit.json").write_text(json.dumps(dict(
        method="TypiClust",source_sha256=SOURCE_SHA,loader_sha256=LOADER_SHA,seed=0,library_default_n_init=3,
        features_sha256=sha(fpath),subset_sha256=sha(ep),eligible_sha256=sha(ip),validation_sha256=sha(vp),
        full_verified_order_sha256=sha(dest),eligible_count=len(ids),budget=1400,batch_size=100,
        max_clusters=code.TypiClust.MAX_NUM_CLUSTERS,k_nn=code.TypiClust.K_NN,min_cluster_size=code.TypiClust.MIN_CLUSTER_SIZE,
        is_scan=False,backend="CPU exact FAISS IndexFlatL2",faiss=faiss.__version__,sklearn=sklearn.__version__,pandas=pandas.__version__),indent=2)+"\n")


if __name__=="__main__":
    run()

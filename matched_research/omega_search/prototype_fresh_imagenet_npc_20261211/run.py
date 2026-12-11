import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
MAX=P/"prototype_maxherding_20261211"
sys.path.insert(0,str(MAX))
from maxhead import t, membership, write_csv

DRAWS=(2026121201,2026121202)
RATES=("sym20","sym30","sym40","sym50")
ARMS=("npc","weighted_npc")
TASKS=[(d,c,m) for c in RATES for d in DRAWS for m in ARMS]
BUDGETS=tuple(range(100,1401,100))


def prepare():
    archive,src,view,eligible,_,_,truth=t.archive("imagenet50")
    original=t.read(view/"manifest.json")
    for d in DRAWS:
        source=MAX/"confirmation"/str(d)/"imagenet50"
        meta=t.read(source/"manifest.json")
        for sub in ("inputs","npc_reference/inputs"):
            (ROOT/str(d)/sub).mkdir(parents=True,exist_ok=True)
        dest=ROOT/str(d)/"inputs"
        newview=ROOT/str(d)/"npc_reference/inputs"
        files={dest/"eligible.npy":src/"inputs/eligible.npy",
               **{dest/(c+".npy"):Path(meta["noise_paths"][c]) for c in RATES},
               **{newview/k:view/k for k in original["inputs_sha256"]}}
        for path,real in files.items():
            if not path.exists():path.symlink_to(real.resolve())
            assert path.resolve()==real.resolve()
        np.testing.assert_array_equal(np.load(dest/"eligible.npy"),eligible)
        np.testing.assert_array_equal(np.load(newview/"test_targets.npy"),truth)
        for c in RATES:assert t.sha(dest/(c+".npy"))==meta["annotations"][c]
        (newview/"manifest.json").write_text(json.dumps(dict(original,annotation_sha256=meta["annotations"],draw=d),indent=2))


def acquire(i):
    d,c,arm=TASKS[i]
    source=P/"imagenet50_covsplit_20261208/npc.py"
    assert t.sha(source)=="f95cb027ee4b3eaecf310a9c30828d5208a58115e280af9e3ee7f474cb48bd7e"
    spec=importlib.util.spec_from_file_location("image_npc_source",source)
    ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    original_root=ref.ROOT
    ref.ROOT=ROOT/str(d);ref.INPUT=ref.ROOT/"inputs";ref.VIEW=ref.ROOT/"npc_reference/inputs"
    ref.TASKS=[(c,arm)];ref.BUDGETS=BUDGETS
    orig_cli=ref.ref.official_cli
    def set_horizon(official,cli):
        cli[cli.index("--num_episodes")+1]="14"
        (out/"executed_cli.json").write_text(json.dumps(cli,indent=2))
        return orig_cli(official,cli)
    ref.ref.official_cli=set_horizon
    out=ref.ROOT/"npc_reference"/c/arm
    if not (out/"summary.json").is_file():
        ref.run(0)
    summary=t.read(out/"summary.json")
    assert [r["budget"] for r in summary]==list(BUDGETS)
    proof=t.read(ref.VIEW/"manifest.json")
    eligible=np.load(ref.INPUT/"eligible.npy")
    full=np.load(ref.INPUT/(c+".npy"))
    geometry=MAX/"imagenet50/geometry"
    certificate=t.read(geometry/"manifest.json")["files"]
    maps={}
    for m in ("local","global"):
        files=[geometry/f"{m}_{split}.npy" for split in ("train","test")]
        assert all(t.sha(p)==certificate[p.name] for p in files)
        maps[m]=tuple(np.load(p,mmap_mode="r") for p in files)
    predict=t.original(False)["predict"]
    truth=np.load(ref.VIEW/"test_targets.npy")
    rows=[];previous=[]
    for r in summary:
        b=r["budget"];f=out/"fits"/f"{b:05d}"/"fit_inputs.npz"
        assert t.sha(f)==r["fit_inputs_sha256"]
        with np.load(f) as h:ids,known,keep=h["acquired_indices"],h["observed_labels"],h["base_keep"]
        np.testing.assert_array_equal(known,full[eligible[ids]])
        np.testing.assert_array_equal(previous,ids[:-100]);previous=ids.copy()
        assert len(np.unique(ids))==b and int(keep.sum())==r["kept"]
        if b==100:
            with np.load(original_root/"npc_reference"/c/arm/"fits/00100/fit_inputs.npz") as old:
                # The release fits AUM after the first share of NUM_CLASSES=50.
                # Only these 50 choices precede observation of any noisy labels.
                np.testing.assert_array_equal(ids[:50],old["acquired_indices"][:50])
        heads={m:(100*np.mean(predict(*geometry_pair,ids[keep],known[keep])==truth) if keep.any() else np.nan) for m,geometry_pair in maps.items()}
        rows.append(dict(bank="imagenet50",draw=d,method=arm+"_original",condition=c,budget=b,seed=0,
                         annotation_sha256=proof["annotation_sha256"][c],membership_key=membership(eligible[ids],known),
                         retained_key=membership(eligible[ids][keep],known[keep]),fit_sha256=t.sha(f),mlp=r["accuracy"],
                         retained=len(ids[keep]),represented_classes=len(np.unique(known[keep])),**heads))
    dest=ROOT/"exports"/str(d);dest.mkdir(parents=True,exist_ok=True);write_csv(dest/(c+"_"+arm+".csv"),rows)


if __name__=="__main__":
    prepare() if sys.argv[1]=="prepare" else acquire(int(sys.argv[1]))

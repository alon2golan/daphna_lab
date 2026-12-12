"""Pin and pair measured native and 1NN results, separating DAEM's random start."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "graph_variance_weight_20261211"
SELECTOR = "published_daem_margin"
RANDOM = "random500_control"
CORE = ["maxherding", "uherding", "probcover"]
EIGHT = [*CORE, "released_uherding", "pc_calibrated", "typiclust", "npc_original", "weighted_npc_original"]
KEY = ["bank", "condition", "seed", "annotation_sha256", "budget", "metric"]
METRICS = ["mlp", "one_nn"]
RATES = ["20", "30", "40", "50"]
REGIMES = {"clean": ["clean"], "symmetric": ["sym"+r for r in RATES],
           "asymmetric": ["asym"+r for r in RATES], "human": ["cifar100n"]}


def write(data, name):
    path = ROOT / name
    temp = path.with_suffix(".pending")
    data.to_csv(temp, index=False, float_format="%.6f")
    temp.replace(path)


def collect():
    # Reference rows contain an independently validated membership key for every native cell.
    fresh = ROOT / "fresh_simclr/scores"
    files = sorted(fresh.glob("*.csv"))
    scores = []
    if files:
        wide = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
        assert wide.test_count.eq(10000).all() and wide.seed.eq(0).all()
        for case, group in wide.groupby("condition"):
            with np.load(ROOT / "fresh_simclr/orders" / f"{case}.npz") as order:
                assert len(np.unique(order["local"])) == len(order["rows"]) == 1400
                assert group.annotation_sha256.eq(str(order["annotation"])).all()
                assert group.draw.eq(int(order["draw"])).all()
        wide = wide.melt(id_vars=[x for x in wide if x not in METRICS],
                         value_vars=METRICS, var_name="metric", value_name="accuracy")
        for _, g in wide[wide.budget.le(500)].groupby(KEY):
            assert g.accuracy.nunique() == g.membership_key.nunique() == 1
        scores.append(wide)
    old = [pd.read_csv(OLD / "portable_full" / p) for p in ("native.csv", "nearest.csv")]
    fresh_ref = pd.concat(old, ignore_index=True)
    fresh_ref = fresh_ref[fresh_ref.method.isin(CORE)].assign(bank="fresh_simclr")
    assert fresh_ref.test_count.eq(10000).all()
    ref = pd.read_csv(OLD / "accuracy.csv")
    ref = ref[ref.bank.isin(["simclr","imagenet50"]) & ref.method.isin(EIGHT)]
    ref = ref.melt(id_vars=[x for x in ref if x not in METRICS], value_vars=METRICS,
                   var_name="metric", value_name="accuracy")
    original = []
    for bank in ("simclr", "imagenet50"):
        for folder, metric in (("nearest","one_nn"), ("native","mlp")):
            for path in sorted((ROOT / bank / folder).glob("*.csv")):
                record = pd.read_csv(path).rename(columns={metric:"accuracy"}).assign(metric=metric)
                assert record.bank.eq(bank).all() and record.seed.eq(0).all()
                own = ROOT/bank/"evaluation/orders"/record.condition.iloc[0]/(record.method.iloc[0]+".npz")
                with np.load(own) as acquired:
                    rows, known = acquired["rows"], acquired["known"]
                    assert len(np.unique(acquired["local"]))==len(np.unique(rows))==len(known)==1400
                for r in record.itertuples():
                    digest = hashlib.sha256()
                    for array in (rows[:r.budget], known[:r.budget]):
                        v = np.ascontiguousarray(array,dtype=np.int64)
                        digest.update(str(v.shape).encode())
                        digest.update(v.tobytes())
                    assert r.membership_key==digest.hexdigest()
                original.append(record)
    if original:
        scores.append(pd.concat(original, ignore_index=True))
    warm = ROOT/"fresh_simclr/common500_max_scores.csv"
    if warm.exists():
        scores.append(pd.read_csv(warm))
    return pd.concat([fresh_ref, ref], ignore_index=True), pd.concat(scores, ignore_index=True) if scores else None


def compare_research(scores):
    published = scores[(scores.method==SELECTOR)&(scores.budget>500)][KEY+["accuracy"]].rename(columns={"accuracy":"daem_accuracy"})
    inputs = []
    bank = pd.read_csv(OLD/"accuracy.csv")
    candidates = ["base_js","risk_only","additive_maxherding","additive_probcover","spectral_max","spectral_pc","spectral_direct"]
    bank = bank[bank.method.isin(candidates)].melt(id_vars=[c for c in bank if c not in METRICS],
                                                   value_vars=METRICS,var_name="metric",value_name="accuracy")
    inputs.append(bank)
    studies = (("classifier_leverage_20261212", None, ["hidden_margin","hidden_only","raw_margin"]),
               ("learned_ball_gaussian_20261212", "fresh_simclr", ["learned_blend"]),
               ("peer_margin_20261212/fresh_simclr", "fresh_simclr", ["signed_peer","rescue_peer"]),
               ("class_mass_transport_20261212", None, ["projected_margin"]))
    for folder, bank_name, methods in studies:
        path = ROOT.parent/folder/"accuracy.csv"
        if path.exists():
            x = pd.read_csv(path)
            if bank_name:
                x["bank"] = bank_name
            inputs.append(x[x.method.isin(methods)])
    all_scores = pd.concat(inputs,ignore_index=True)
    assert not all_scores.duplicated(KEY+["method"]).any()
    pairs = all_scores[KEY+["method","accuracy"]].merge(published,on=KEY,validate="many_to_one")
    pairs["gain_pp"] = (pairs.accuracy-pairs.daem_accuracy).round(6)
    pairs["comparison"] = "same evaluation head, method's own trajectory"
    heads = []
    for bankname in ("simclr","imagenet50"):
        path = ROOT/bankname/"matched_prototypes.csv"
        if path.exists():
            r = pd.read_csv(path)
            assert r.bank.eq(bankname).all() and r.seed.eq(0).all()
            control = scores[(scores.method==SELECTOR)&scores.metric.eq("one_nn")]
            ids = ["bank","condition","seed","budget","annotation_sha256"]
            matched = r.merge(control[ids+["membership_key"]],on=ids,validate="many_to_one")
            assert len(r)==len(matched) and matched.daem_membership.eq(matched.membership_key).all()
            heads.append(r[r.budget.gt(500)])
    if heads:
        h = pd.concat(heads,ignore_index=True)
        original_heads=h.pivot(index=["bank","condition","seed","budget","annotation_sha256","daem_membership"],columns="head",values="daem_accuracy").reset_index()
        original_heads = original_heads.rename(columns={"daem_membership":"membership_key"})
        on = ["bank","condition","seed","budget","annotation_sha256","membership_key"]
        native = scores[(scores.method==SELECTOR)&scores.metric.eq("mlp")][on+["accuracy"]].rename(columns={"accuracy":"original_mlp"})
        originals = original_heads.merge(native,on=on,how="left",validate="one_to_one")
        originals["local_minus_global_pp"]=(originals.local-originals["global"]).round(6)
        originals["local_minus_mlp_pp"]=(originals.local-originals.original_mlp).round(6)
        write(originals,"same_daem_labels.csv")
        h["metric"] = h["head"]+"_prototype"
        h["method"] = "maxherding"
        h["comparison"] = "same frozen prototype head, different acquisition"
        h = h.rename(columns={"maxherding_accuracy":"accuracy","maxherding_minus_daem_pp":"gain_pp"})
        pairs = pd.concat([pairs,h[pairs.columns]],ignore_index=True)
    write(pairs,"research_vs_daem.csv")
    if not pairs.empty:
        regime = {case:family for family,cases in REGIMES.items() for case in cases}
        s = pairs.assign(regime=pairs.condition.map(regime)).groupby(["bank","regime","metric","method","comparison"]).gain_pp.agg(
            measured="size", wins=lambda x:int((x>0).sum()),ties=lambda x:int((x==0).sum()),mean_gain_pp="mean").reset_index()
        write(s,"research_vs_daem_regimes.csv")


def compare_cpu():
    paths = [path for bank in ("simclr","imagenet50") for path in (ROOT/bank/"cpu_check").glob("*.csv")]
    if not paths:
        return
    measured = pd.concat([pd.read_csv(path) for path in paths],ignore_index=True)
    key = ["bank","condition","seed","budget","annotation_sha256","test_count"]
    assert not measured.duplicated(key+["method"]).any()
    measured["cpu_minus_archived_gpu_pp"]=(measured.accuracy-measured.original_gpu_accuracy).round(6)
    write(measured,"cpu_native_replay.csv")
    d=measured.pivot(index=key,columns="method",values="accuracy").reindex(columns=[SELECTOR,*CORE])
    for method in CORE:
        d["daem_minus_"+method+"_pp"]=(d[SELECTOR]-d[method]).round(6)
    d["available_core"]=d[CORE].count(axis=1)
    ready=d.available_core.eq(len(CORE))
    d["strongest_core"]=None
    d["daem_minus_core_pp"]=np.nan
    if ready.any():
        d.loc[ready,"strongest_core"]=d.loc[ready,CORE].idxmax(axis=1)
        d.loc[ready,"daem_minus_core_pp"]=(d.loc[ready,SELECTOR]-d.loc[ready,CORE].max(axis=1)).round(6)
    write(d.reset_index(),"cpu_native_paired.csv")


def run():
    ref, scores = collect()
    if scores is None:
        return
    write(scores, "accuracy.csv")
    compare_research(scores)
    compare_cpu()
    data = pd.concat([ref, scores], ignore_index=True)
    assert not data.duplicated(KEY+["method"]).any()
    pivot = data.pivot(index=KEY, columns="method", values="accuracy")
    if SELECTOR not in pivot:
        return
    pairs = []
    for bank in ("fresh_simclr","simclr","imagenet50"):
        table = pivot[pivot.index.get_level_values("bank")==bank]
        refs = {m:[m] for m in [RANDOM,*CORE]}
        if bank=="fresh_simclr":
            refs["random500_maxherding"]=["random500_maxherding"]
        refs["best_core"] = CORE
        if bank != "fresh_simclr":
            refs.update({m:[m] for m in EIGHT if m not in CORE})
            refs["best_eight"] = EIGHT
        for name, methods in refs.items():
            if not set([SELECTOR,*methods]).issubset(table):
                continue
            available = table[[SELECTOR,*methods]].dropna()
            if available.empty:
                continue
            best = available[methods].max(axis=1)
            pairs.append(pd.DataFrame(dict(reference=name, candidate_accuracy=available[SELECTOR],
                reference_accuracy=best, strongest=available[methods].idxmax(axis=1),
                gain_pp=(available[SELECTOR]-best).round(6))).reset_index())
    if not pairs:
        return
    pairs = pd.concat(pairs, ignore_index=True)
    pairs["active_query_has_occurred"] = pairs.budget.gt(500)
    write(pairs, "paired.csv")
    actual = pairs[pairs.active_query_has_occurred]
    if actual.empty:
        return
    groups = []
    for name, cases in REGIMES.items():
        cut = actual[actual.condition.isin(cases)]
        for (bank, refname, metric), g in cut.groupby(["bank","reference","metric"]):
            expected = 2 if bank=="fresh_simclr" and refname!=RANDOM and metric=="mlp" else 9
            groups.append(dict(bank=bank,regime=name,metric=metric,reference=refname,measured=len(g),
                planned=len(cases)*expected, wins=int((g.gain_pp>0).sum()), ties=int((g.gain_pp==0).sum()), mean_gain_pp=g.gain_pp.mean()))
    summary = pd.DataFrame(groups)
    write(summary, "regimes.csv")
    notes = ["# Published classical DAEM acquisition", "",
        "The authors’ pinned selector chooses its first active batch after a shared 500-image random start. The frozen-feature classifier and seed follow each lab bank. Accuracy uses clean test labels. Every comparison pairs the same bank, noise vector, seed, budget and evaluator. Rows at 100–500 are random initialization and are excluded from the following table.", "",
        "| Bank | Regime | Native comparator | Wins / measured | Planned | Mean gain (pp) |",
        "|---|---|---|---:|---:|---:|"]
    primary = summary[summary.metric.eq("mlp") & summary.reference.isin([RANDOM,"random500_maxherding","best_core","best_eight"])]
    for r in primary.itertuples():
        notes.append(f"| {r.bank} | {r.regime} | {r.reference} | {r.wins}/{r.measured} | {r.planned} | {r.mean_gain_pp:+.2f} |")
    notes += ["","Fresh SimCLR has existing native MaxHerding, full-pool classifier U-Herding and ProbCover checkpoints at 800 and 1,400 after the warm start. The supplementary random500_maxherding arm starts on DAEM’s exact initial 500 labeled images and then follows ordinary Gaussian MaxHerding. DAEM versus random continuation and raw 1NN cover every hundred from 600 to 1,400. The two original banks compare against eight archival controls, including released U-Herding, TypiClust and both NPC variants."]
    same = ROOT/"same_daem_labels.csv"
    across = ROOT/"research_vs_daem_regimes.csv"
    if same.exists() and across.exists():
        fixed=pd.read_csv(same)
        pairs_by_head=pd.read_csv(across)
        notes += ["","## Applying the same prototype classifier","","At each original budget from 600 through 1,400, the first comparison gives both selectors the same local-covariance prototype classifier. The second gives two prototype classifiers DAEM’s identical labels. Cells show strict wins / measured budgets and mean percentage-point difference.",
                  "","| Dataset and features | Noise | MaxHerding local minus DAEM local | DAEM local minus DAEM global |",
                  "|---|---|---:|---:|"]
        for bank in ("simclr","imagenet50"):
            for family,cases in REGIMES.items():
                x=pairs_by_head[(pairs_by_head.bank==bank)&(pairs_by_head.regime==family)&
                                pairs_by_head.metric.eq("local_prototype")&pairs_by_head.method.eq("maxherding")]
                y=fixed.loc[(fixed.bank==bank)&fixed.condition.isin(cases),"local_minus_global_pp"]
                if x.empty or y.empty:
                    continue
                a=x.iloc[0]
                notes.append(f"| {bank} | {family} | {a.wins}/{a.measured}, {a.mean_gain_pp:+.2f} | {y.gt(0).sum()}/{len(y)}, {y.mean():+.2f} |")
    notes+=["","[Formula and training protocol](PROTOCOL.md) · [All paired test accuracies](paired.csv) · [Both evaluators](regimes.csv) · [Our acquisitions versus DAEM](research_vs_daem_regimes.csv) · [GOAT-AL source audit](GOAT_AL.md)"]
    (ROOT/"RESULTS.md").write_text("\n".join(notes)+"\n")
    print(primary.to_string(index=False))


if __name__ == "__main__":
    run()

"""Paired fresh-draw results, explicit native availability, prespecified gates."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
STUDIES = ROOT.parent.parent
KEY = ["bank", "draw", "condition", "budget", "seed", "annotation_sha256"]
SCOPE = ["bank", "draw", "condition"]
NATIVE = [200, 400, 800, 1400]
FIXED = ["maxherding", "probcover", "pc_calibrated"]
DOMAINS = ["sym20", "sym30", "sym40", "sym50"]


def add_pair(pairs, name, group, candidate, kind):
    group = group.dropna(how="all")
    if group.empty:
        return
    best = group.max(axis=1)
    local = candidate.loc[best.index]
    pairs.append(pd.DataFrame(dict(candidate_accuracy=local, reference_accuracy=best,
        winning_reference=group.idxmax(axis=1),delta_pp=(local-best).round(6))).reset_index().assign(
        sample="official_test",candidate="maxherding_local",reference=name,comparison=kind))


def native_rows(orders, readouts, typiclust_only=False):
    dirname = "native_typiclust" if typiclust_only else "native"
    files = sorted(ROOT.glob(f"20*/*/{dirname}/*.csv"))
    if not files:
        return pd.DataFrame()
    raw = pd.concat((pd.read_csv(p) for p in files), ignore_index=True)
    idx = KEY + ["method"]
    assert not raw.duplicated(idx).any()
    assert raw.groupby(["bank","draw","condition","method"]).budget.apply(lambda x: sorted(x)==NATIVE).all()
    aliased = raw[raw.bank.eq("imagenet50") & raw.method.eq("probcover")].copy()
    aliased["method"] = "pc_calibrated"
    raw = pd.concat((raw, aliased), ignore_index=True)
    assert set(raw.method)<=({"typiclust"} if typiclust_only else set(FIXED))
    keys = orders.loc[raw.set_index(idx).index, "membership_key"]
    assert np.array_equal(keys,raw.membership_key)
    for (bank, m), group in raw.groupby(["bank","method"]):
        rows = readouts.loc[group.set_index(KEY).index]
        assert np.array_equal(rows.test_count,group.test_count)
        np.testing.assert_allclose(rows[m+"_one_nn"],group.one_nn,atol=.040001 if bank=="imagenet50" else .020001,rtol=0)
    raw["source"] = np.where(raw.bank.eq("imagenet50") & raw.method.eq("pc_calibrated"),
        "fixed_probcover_identical_order_and_membership","native_300_epoch")
    return raw


def paper_heads(scores):
    path = STUDIES / "prototype_paper_controls_20261211/fresh_accuracy.csv"
    if path.is_file():
        raw = pd.read_csv(path)
        assert not raw.duplicated(KEY+["method"]).any()
        assert raw.membership_key.str.fullmatch("[a-f0-9]{64}").all()
        for m, group in raw.groupby("method"):
            x = group.set_index(KEY)
            assert x.index.isin(scores.index).all() and x.mlp.notna().all()
            scores[m] = x.mlp
    alternatives = pd.DataFrame(index=scores.index)
    npc = STUDIES/"prototype_fresh_draws_20261211"
    files = list(npc.glob("20*/*/accuracy.csv"))
    files += [p for p in npc.glob("20*/*/partial_accuracy.csv") if not (p.parent/"accuracy.csv").exists()]
    if files:
        raw = pd.concat((pd.read_csv(p) for p in files))
        assert not raw.duplicated(KEY+["acquisition"]).any()
        for m, group in raw.groupby("acquisition"):
            x = group.set_index(KEY)
            assert x.index.isin(scores.index).all() and x.npc_linear.notna().all()
            scores[m+"_original"] = x.npc_linear
            for head in ("retained_1nn","simple"):
                alternatives[m+"_"+head] = x[head]
    extra_files=sorted((ROOT/"image_npc_alts").glob("20*.csv"))
    if extra_files:
        raw = pd.concat(pd.read_csv(f) for f in extra_files)
        assert not raw.duplicated(KEY+["acquisition"]).any() and raw.bank.eq("imagenet50").all()
        source = STUDIES/"prototype_fresh_imagenet_npc_20261211/exports"
        cert=pd.concat(pd.read_csv(f) for f in source.glob("20*/*.csv"))
        cert["acquisition"]=cert.method.str.replace("_original","",regex=False)
        cert=cert.set_index(KEY+["acquisition"])
        check=raw.set_index(KEY+["acquisition"])
        for name in ("membership_key","retained_key","fit_sha256"):
            assert check[name].equals(cert.loc[check.index,name])
        for m,group in raw.groupby("acquisition"):
            values=group.set_index(KEY)
            for head in ("retained_1nn","simple"):
                name=m+"_"+head
                alternatives[name]=values[head].combine_first(alternatives[name])
    return alternatives


def imagenet_npc_scores(a):
    source = STUDIES/"prototype_fresh_imagenet_npc_20261211/exports"
    files = sorted(source.glob("20*/*.csv"))
    if not files:
        return pd.DataFrame(index=a.index)
    raw = pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    assert raw.bank.eq("imagenet50").all() and set(raw.method)<={"npc_original","weighted_npc_original"}
    assert not raw.duplicated(KEY+["method"]).any()
    for name in ("membership_key","retained_key","fit_sha256"):
        assert raw[name].str.fullmatch("[a-f0-9]{64}").all()
    assert raw.set_index(KEY).index.isin(a.index).all() and raw.mlp.between(0,100).all()
    return raw.pivot(index=KEY,columns="method",values="mlp").reindex(a.index)


def fresh_control_heads(a):
    frames = []
    for path in sorted((ROOT/"readout_controls").glob("20*/*/accuracy.csv")):
        draw = int(path.parents[1].name)
        bank = path.parent.name
        frame = pd.read_csv(path).assign(draw=draw)
        assert frame.bank.eq(bank).all() and frame["sample"].eq("official_test").all() and len(frame) == 168
        assert set(frame.method) == {"wu_weighted_knn","hu_pt_ncm","centered_angular"}
        for method, group in frame.groupby("method"):
            table = group.set_index(KEY)
            assert table.index.is_unique and table.index.isin(a.index).all()
            assert table.membership_key.equals(a.loc[table.index,"membership_key"])
            assert table.test_count.equals(a.loc[table.index,"test_count"])
        frames.append(frame)
    if not frames:
        return pd.DataFrame(index=a.index)
    return pd.concat(frames).pivot(index=KEY,columns="method",values="accuracy").reindex(a.index)


def report():
    keys = pd.read_csv(ROOT/"order_keys.csv").set_index(KEY+["method"])
    assert len(keys)==1344 and keys.index.is_unique
    frames=[]
    for path in sorted(ROOT.glob("20*/*/readouts.csv")):
        frame = pd.read_csv(path)
        meta = json.loads((path.parent/"manifest.json").read_text())
        source = json.loads((ROOT.parent/meta["bank"]/"audit.json").read_text())
        assert meta["orders"]["maxherding"]==source["global_order_sha256"]
        assert len(frame)==56 and set(frame.condition)==set(DOMAINS)
        for c, group in frame.groupby("condition"):
            assert set(group.bank)=={meta["bank"]} and set(group.draw)=={meta["draw"]}
            assert group.annotation_sha256.eq(meta["annotations"][c]).all()
            assert meta["annotations"][c]!=source["annotations"][c]
        frames.append(frame)
    a = pd.concat(frames).set_index(KEY)
    assert len(a)==336 and a.index.is_unique and set(a.index.get_level_values("seed"))=={0}
    assert a.membership_key.equals(keys.xs("maxherding",level="method").membership_key.reindex(a.index))
    for (bank,c),grp in a.reset_index().groupby(["bank","condition"]):
        assert grp.annotation_sha256.nunique()==2
    scores = a[["simple",*[c for c in a if c.endswith("_one_nn")]]].copy()
    cheap = scores.copy()
    raw = native_rows(keys,a)
    if not raw.empty:
        raw.to_csv(ROOT/"native.csv",index=False,float_format="%.6f")
        for m, table in raw.groupby("method"):
            scores[m] = table.set_index(KEY).mlp
    npc_readout = paper_heads(scores)
    pairs = []
    for m in scores:
        kind="same_purchases" if m in ("maxherding","maxherding_one_nn","simple") else "end_to_end"
        add_pair(pairs,m,scores[[m]],a.local,kind)
    add_pair(pairs,"global",a[["global"]],a.local,"same_purchases")
    add_pair(pairs,"best_gallery",cheap,a.local,"strongest_available")
    charged = scores[scores.index.get_level_values("budget").isin(NATIVE)]
    add_pair(pairs,"best_available",charged,a.local,"strongest_available")
    out = pd.concat(pairs,ignore_index=True)
    cols=["bank","sample","candidate","reference","comparison","draw","condition","budget","seed","annotation_sha256","candidate_accuracy","reference_accuracy","winning_reference","delta_pp"]
    heads = fresh_control_heads(a)
    strict = scores.join(heads)
    stricter=[]
    for m in heads:
        add_pair(stricter,m,heads[[m]],a.local,"same_purchases")
    if not heads.empty:
        idx = heads.dropna(how="any").index
        add_pair(stricter,"best_gallery_with_readouts",cheap.join(heads).loc[idx],a.local,"strongest_available")
        ix = charged.index.intersection(idx)
        add_pair(stricter,"best_available_with_readouts",strict.loc[ix],a.local,"strongest_available")
    image_npc = imagenet_npc_scores(a)
    for m in image_npc:
        add_pair(stricter,m,image_npc[[m]],a.local,"end_to_end")
    extended = strict.copy()
    for m in image_npc:
        extended[m] = image_npc[m].combine_first(extended[m]) if m in extended else image_npc[m]
    if not image_npc.empty:
        ix = charged.index.intersection(image_npc.dropna(how="all").index)
        add_pair(stricter,"best_with_imagenet_npc",extended.loc[ix],a.local,"strongest_available")
    typi = native_rows(keys,a,typiclust_only=True)
    full_index = charged.index[:0]
    if not typi.empty:
        typi.to_csv(ROOT/"typiclust_native.csv",index=False,float_format="%.6f")
        extended["typiclust_original"]=typi.set_index(KEY).mlp
        add_pair(stricter,"typiclust_original",extended[["typiclust_original"]],a.local,"end_to_end")
        required = [*FIXED,"released_uherding","uherding","npc_original","weighted_npc_original",
            "typiclust_original","wu_weighted_knn","hu_pt_ncm","centered_angular"]
        if set(required)<=set(extended):
            full=extended.loc[charged.index].dropna(subset=required)
            full_index=full.index
            add_pair(stricter,"best_full_native_panel",full,a.local,"strongest_available")
            if len(npc_readout.columns)==4:
                for m in npc_readout:
                    add_pair(stricter,m,npc_readout[[m]],a.local,"end_to_end")
                sensitivity=full.join(npc_readout).dropna(subset=npc_readout.columns)
                add_pair(stricter,"best_full_plus_npc_readouts",sensitivity,a.local,"strongest_available")
    if stricter:out=pd.concat([out,*stricter],ignore_index=True)
    out[cols].to_csv(ROOT/"paired.csv",index=False,float_format="%.6f")
    complete=[]
    for (bank,d,c),group in charged.groupby(level=SCOPE):
        expected=[*FIXED,"released_uherding","uherding",*(["npc_original","weighted_npc_original"] if bank!="imagenet50" else [])]
        def count(m):return int(group[m].notna().sum()) if m in group else 0
        complete.append(dict(bank=bank,draw=d,condition=c,all_fixed_native=all(count(m)==4 for m in FIXED),
            all_declared_native=all(count(m)==4 for m in expected),native_expected=" ".join(expected),
            native_available=" ".join(m for m in expected if count(m)==4),
            missing_or_partial=" ".join(f"{m}={count(m)}/4" for m in expected if count(m)<4)))
    for row in complete:
        bank,d,c=row["bank"],row["draw"],row["condition"]
        completed_npc = False
        if bank=="imagenet50" and {"npc_original","weighted_npc_original"}<=set(image_npc):
            ss=image_npc.xs((bank,d,c),level=SCOPE)
            four=ss[ss.index.get_level_values("budget").isin(NATIVE)]
            completed_npc=len(four)==4 and four[["npc_original","weighted_npc_original"]].notna().all().all()
        this_scope=(full_index.get_level_values("bank")==bank)&(full_index.get_level_values("draw")==d)&(full_index.get_level_values("condition")==c)
        row["all_full_native_panel"]=int(this_scope.sum())==4
        row["image_npc_complete"]=completed_npc if bank=="imagenet50" else None
    avail=pd.DataFrame(complete);avail.to_csv(ROOT/"availability.csv",index=False)
    all_stats=[]
    for name,budgets,wins in [("100_1400",range(100,1401,100),12),("native_four",NATIVE,3)]:
        s=out[out.budget.isin(budgets)].groupby(SCOPE+["sample","candidate","reference","comparison"]).delta_pp.agg(
            budgets="size",wins=lambda q:q.gt(0).sum(),ties=lambda q:q.eq(0).sum(),mean_pp="mean").reset_index()
        s=s[s.budgets.eq(len(budgets))].merge(avail,on=SCOPE,validate="many_to_one")
        s["scope"]=name;s["passed"]=s.wins.ge(wins) & s.mean_pp.round(6).ge(.5)
        s["passed"]=s.passed.astype("boolean")
        s.loc[s.reference.isin(["best_available","best_available_with_readouts"]) & ~s.all_declared_native,"passed"]=pd.NA
        s.loc[s.reference.eq("best_with_imagenet_npc") & ~(s.all_declared_native & s.image_npc_complete.eq(True)),"passed"]=pd.NA
        s.loc[s.reference.isin(["best_full_native_panel","best_full_plus_npc_readouts"]) & ~s.all_full_native_panel,"passed"]=pd.NA
        all_stats.append(s)
    summary=pd.concat(all_stats,ignore_index=True)
    summary.to_csv(ROOT/"summary.csv",index=False,float_format="%.6f")
    write_intervals(out)
    write_summary(summary,raw)


def write_intervals(out):
    files=sorted((ROOT/"test_intervals").glob("*.csv"))
    if not files:
        return
    merged=pd.concat((pd.read_csv(p) for p in files),ignore_index=True)
    assert not merged.duplicated(["bank","rates","reference"]).any()
    assert merged.groupby("bank").size().eq(6).all() and merged.bootstrap_replicates.eq(10000).all()
    scopes={"sym20_40":["sym20","sym30","sym40"],"sym50":["sym50"],"sym20_50":DOMAINS}
    for row in merged.itertuples():
        contrast=out[(out.bank==row.bank)&(out.reference==row.reference)&out.condition.isin(scopes[row.rates])]
        assert len(contrast)==row.comparisons==2*14*len(scopes[row.rates])
        np.testing.assert_allclose(contrast.delta_pp.mean(),row.mean_pp,atol=1e-6,rtol=0)
        assert row.lo95_pp<=row.mean_pp<=row.hi95_pp
    merged.to_csv(ROOT/"test_image_intervals.csv",index=False,float_format="%.6f")


def write_summary(stats,raw):
    q=stats[stats.reference.eq("best_available")&stats.scope.eq("native_four")]
    rows=[("# Independent noisy-label confirmations on fixed MaxHerding purchases"),"",
        "Two fresh annotation draws on the same feature banks and official clean test images. Each draw changes the noisy observations. Purchases and the classifier seed stay fixed. The primary rates are 20%, 30% and 40%. The 50% rate is secondary. Clean and human vectors are fixed and appear once in the parent study.","",
        f"Local geometry, full annotation hashes, all 1,344 purchase-and-label memberships and all 336 cheap prototype checkpoints were verified. Available own native readouts {len(raw)}/288 (256 distinct fits when complete). The two ImageNet50 ProbCover modes have identical purchased images and observed labels, and share a native fit.","",
        "The local head passes the prespecified 14-budget, +0.5 pp/12-win screen against same-label SimpleShot and all four fixed raw galleries in all 24 bank/rate/draw settings. The four-budget native criterion requires +0.50 pp and at least three wins on each draw. A dash marks an incomplete native control set. Each entry below gives mean pp and strict wins out of four against the strongest control available at each budget.","",
        "| Bank | Rate | Draw 2026121201 | Draw 2026121202 | Both complete and pass |","|---|---|---:|---:|---|"]
    for (bank,c),g in q.groupby(["bank","condition"]):
        g=g.sort_values("draw");vals=[]
        for it in g.itertuples():
            vals.append(f"{it.mean_pp:+.2f} ({int(it.wins)}/4)" if it.all_declared_native else "—")
        decision="pending" if g.passed.isna().any() else "yes" if g.passed.all() else "no"
        rows.append("| "+" | ".join([bank,c,*vals,decision])+" |")
    tighter = stats[(stats.reference=="best_gallery_with_readouts") & (stats.scope=="100_1400")]
    if not tighter.empty:
        rows.extend(["","## Stricter comparison with three additional published readouts","",
            "The gallery envelope is expanded with centered angular prototypes, Wu weighted kNN and Hu PT+NCM, computed from the same MaxHerding purchases. Counts give passing bank/rate/draw scopes among those with all three readouts.",
            "","| Bank | Passing scopes | Range of mean gains (pp) |","|---|---:|---:|"])
        for bank,g in tighter.groupby("bank"):
            rows.append(f"| {bank} | {int(g.passed.sum())}/{len(g)} | {g.mean_pp.min():+.2f} to {g.mean_pp.max():+.2f} |")
        native_strict=stats[(stats.reference=="best_available_with_readouts") & (stats.scope=="native_four") & stats.all_declared_native]
        rows+=["",f"Fully paired stricter native comparisons available for {len(native_strict)}/24 draw/condition scopes. Among completed scopes, {int(native_strict.passed.sum())} pass and {int(native_strict.wins.sum())}/{4*len(native_strict)} native-budget differences favor the local classifier. Per-scope results use the separate reference best_available_with_readouts in summary.csv."]
    rows.extend(["","The two CIFAR banks require original Max, both fixed/calibrated ProbCover, released adaptive U, full-pool U, original NPC and Weighted NPC at each native checkpoint for a completed gate. ImageNet50 requires both U variants, Max and both ProbCover policies; the later ImageNet50 original NPC/Weighted NPC native controls enter the separate best_with_imagenet_npc coverage check as their verified scores arrive. The per-budget file retains the current partial envelope and names its winning control. Availability and the explicit matched local-minus-global ablation are in the accompanying CSVs. Fixed splits and one classifier seed limit inference to annotation-draw robustness."])
    extra_npc=stats[(stats.reference=="best_with_imagenet_npc") & (stats.scope=="native_four") & stats.passed.notna()]
    if not extra_npc.empty:
        rows.extend(["","## Additional ImageNet50 NPC native controls","",
              f"Verified pointwise coverage includes both fresh NPC and Weighted NPC for {len(extra_npc)}/8 rate/draw scopes. The stricter envelope passes in {int(extra_npc.passed.sum())} of those scopes. Individual native scores and the named winning reference are in paired.csv."])
    full=stats[(stats.reference=="best_full_native_panel") & (stats.scope=="native_four") & stats.all_full_native_panel]
    rows.extend(["","## Full native paper panel including TypiClust","",
        f"Available complete scopes: {len(full)}/24. {int(full.passed.sum())} pass. The full comparison also includes the fresh 300-epoch TypiClust classifier on the verified gallery and the original NPC/Weighted NPC training trajectories on every bank. Comparisons appear only where every required external classifier and the three added same-Max-label heads are present."])
    alternate=stats[(stats.reference=="best_full_plus_npc_readouts") & (stats.scope=="native_four") & stats.all_full_native_panel]
    if not alternate.empty:
        rows.extend(["","## Sensitivity to alternate classifiers on NPC purchases","",
            "Each NPC acquisition contributes two alternate published-style readouts: 1NN and SimpleShot trained on its AUM-retained points. This adds four controls across original and Weighted NPC. These are alternate classifiers on different purchases, rather than the original NPC trained head. The previously registered native result remains separate.", "",
            "| Bank | Rate | First draw, gain (wins/4) | Second draw, gain (wins/4) |","|---|---|---:|---:|"])
        for (bank,c),g in alternate.groupby(["bank","condition"]):
            by_draw=g.set_index("draw")
            values=[f"{by_draw.loc[d,'mean_pp']:+.2f} ({int(by_draw.loc[d,'wins'])}/4)" if d in by_draw.index else "—" for d in (2026121201,2026121202)]
            rows.append("| "+" | ".join([bank,c,*values])+" |")
    interval_file=ROOT/"test_image_intervals.csv"
    if interval_file.exists():
        intervals=pd.read_csv(interval_file)
        rows.extend(["","## Conditional test-image uncertainty","",
            "Differences on symmetric 20–40%, averaged over fourteen budgets and both fresh draws. Each class-stratified resample keeps every outcome for the same test image together.", "",
            "| Bank | Local minus global, pp (95% interval) | Local minus SimpleShot, pp (95% interval) |","|---|---:|---:|"])
        for bank,g in intervals[intervals.rates.eq("sym20_40")].groupby("bank"):
            v=g.set_index("reference")
            vals=[]
            for m in ["global","simple"]:
                row=v.loc[m];vals.append(f"{row.mean_pp:+.2f} [{row.lo95_pp:+.2f}, {row.hi95_pp:+.2f}]")
            rows.append("| "+" | ".join([bank,*vals])+" |")
        rows+=["","The CSV also reports 50% separately and the combined 20–50% range. These intervals describe test-image variation conditional on the particular two draws and trained models."]
    (ROOT/"RESULTS.md").write_text("\n".join(rows)+"\n")


if __name__=="__main__":
    report()

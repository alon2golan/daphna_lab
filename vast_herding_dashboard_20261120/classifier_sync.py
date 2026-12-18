"""Opt-in read-only Phoenix pull for the local classifier page. Keep last good scores offline."""
from pathlib import Path
import gzip
import json
import os
import subprocess
from tempfile import NamedTemporaryFile
import pandas as pd
import numpy as np
import streamlit as st

HERE = Path(__file__).resolve().parent
ITAI = HERE / "classifier_itai.csv"
LONG = HERE / "classifier_long.csv"
ENABLED = HERE / ".classifier_phoenix"
IDENTITY = ["bank","condition","method","budget"]
PAIRS = IDENTITY + ["membership_key","annotation_sha256","seed","draw","test_count","fitted_count"]
EXPORTED = ["bank","method","condition","budget","seed","draw","radius","membership_key","annotation_sha256",
            "fitted_count","test_count","classes_seen","local","global","one_nn","protonet","simpleshot","cnaps","cosine","mlp"]
SOURCE = "/cs/labs/daphna/tomn/projects/itai_classifier_20261215/export_scores.py"


def add_itai(df, path=ITAI):
    if not path.is_file():
        return df.assign(itai=np.nan)
    return pair_scores(df, pd.read_csv(path))


def pair_scores(df, scores):
    """Every displayed value must have exactly the same ordered images and observed labels."""
    if df.duplicated(IDENTITY).any() or scores.duplicated(IDENTITY).any():
        raise ValueError("Duplicate classifier budget")
    extra=scores[PAIRS+["itai","rounds","admitted","epoch"]].rename(
        columns={"rounds":"itai_rounds","admitted":"itai_admitted","epoch":"itai_epoch"})
    result=df.merge(extra,on=PAIRS,how="left",validate="1:1")
    if result.itai.count()!=len(df[IDENTITY].merge(scores[IDENTITY],on=IDENTITY)):
        raise ValueError("Itai scores have different labeled images or annotations")
    return result


def check_snapshot(data):
    heads=pd.DataFrame(data["heads"],columns=EXPORTED)
    for col in ['radius','classes_seen','local','global','one_nn','protonet','simpleshot','cnaps','cosine','mlp']:
        heads[col]=pd.to_numeric(heads[col].replace('',np.nan),errors='raise')
    scores=pd.DataFrame(data["itai"])
    for frame in (heads,scores):
        if frame.empty or frame.duplicated(IDENTITY).any() or frame[PAIRS].isna().any().any():
            raise ValueError("Incomplete snapshot")
        if not (frame.seed.eq(0) & frame.draw.eq(0) & (frame.fitted_count>0) & (frame.fitted_count<=frame.budget)).all():
            raise ValueError("Invalid membership or draw")
        if not frame.test_count.eq(np.where(frame.bank.eq('imagenet50'),2500,10000)).all():
            raise ValueError("Test size changed")
    if not heads.budget.isin(range(2500,10001,500)).all():
        raise ValueError("Unexpected extended budgets")
    if not (scores.epochs.eq(300) & scores.epoch.between(1,300) & scores.itai.between(0,100)
            & scores["rounds"].between(1,50) & (scores.train_count==scores.admitted+scores.fitted_count)).all():
        raise ValueError("Invalid student or propagation metadata")
    np.testing.assert_allclose(scores.itai,100*scores.correct/scores.test_count,atol=1e-7,rtol=0)
    pair_scores(heads,scores)
    raw=pd.read_csv(HERE/'classifier_scores.csv')
    raw=raw[raw.bank.isin(['byol','simclr','imagenet50']) &
            (raw.method.isin(['npc','maxherding','uherding']) |
            (raw.method.eq('probcover') & raw.bank.ne('imagenet50')) |
            (raw.method.eq('pc_tuned') & raw.bank.eq('imagenet50')))].copy()
    raw['method']=raw.method.replace({'pc_tuned':'probcover'})
    static=pd.concat([raw,pd.read_csv(HERE/'classifier_random_byol.csv'),
                      pd.read_csv(HERE/'classifier_imagenet50_extension.csv')],ignore_index=True)
    pair_scores(static,scores)
    if not pd.concat([heads,scores,static]).groupby(["bank","condition"]).annotation_sha256.nunique().eq(1).all():
        raise ValueError("Unmatched annotation vector")
    return heads,scores


def update_file(path, frame, metrics):
    if path.exists():
        prev=pd.read_csv(path)
        match=prev.merge(frame,on=PAIRS,validate='1:1',suffixes=('_old','_new'))
        if len(match)!=len(prev):
            raise ValueError("A completed point is missing from the new snapshot")
        for col in metrics:
            done=match[col+'_old'].notna()
            np.testing.assert_allclose(match.loc[done,col+'_old'],match.loc[done,col+'_new'],atol=1e-6,rtol=0)
        if len(prev)==len(frame) and prev[metrics].count().equals(frame[metrics].count()):
            return
    with NamedTemporaryFile(mode='w',dir=path.parent,delete=False) as out:
        frame.sort_values(["bank","method","condition","budget"]).to_csv(
            out,index=False,float_format="%.6f" if path==LONG else "%.8f")
    Path(out.name).replace(path)


def pull():
    sock=Path(f"/tmp/daphna-lab-ssh-{os.getuid()}/gateway.sock")
    if not sock.is_socket():
        raise OSError("The lab socket is offline")
    reply=subprocess.run(["ssh","-S",str(sock),"-o","BatchMode=yes","-o","ProxyCommand=false",
                         "tomn@phoenix-gw.cs.huji.ac.il","python3",SOURCE],capture_output=True,timeout=420,check=True)
    heads,scores=check_snapshot(json.loads(gzip.decompress(reply.stdout)))
    update_file(LONG,heads,['one_nn','local','global','mlp'])
    update_file(ITAI,scores,['itai'])
    return len(heads),len(scores)


def refresh_snapshot(random_grid=False):
    try:
        if random_grid:
            from vast_herding_dashboard_20261120 import random25, random_panel
            return random_panel.pull(), random25.pull()
        return pull()
    except (OSError,subprocess.SubprocessError,ValueError,TypeError,KeyError,AssertionError,EOFError):
        return None


@st.cache_resource
def sync_state(random_grid=False):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    return dict(pool=ThreadPoolExecutor(max_workers=1),lock=Lock(),future=None,last=0)


@st.fragment(run_every=30)
def live_updates(random_grid=False):
    import time
    state=sync_state(random_grid)
    paths = (LONG, ITAI)
    if random_grid:
        from vast_herding_dashboard_20261120 import random25, random_panel
        paths = (random25.SCORES,random_panel.FITS)
    stamp=tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in paths)
    key='classifier_stamp_'+str(random_grid)
    previous=st.session_state.get(key,stamp)
    st.session_state[key]=stamp
    if stamp!=previous:
        st.rerun()
    with state['lock']:
        task=state['future']
        if task is None or (task.done() and time.monotonic()-state['last']>180):
            task=state['future']=state['pool'].submit(refresh_snapshot,random_grid)
            state['last']=time.monotonic()
    if not task.done():
        st.caption("Showing verified scores while checking Phoenix for completed fits.")
    elif task.result() is None:
        st.caption("Live sync is unavailable. Showing the last verified scores.")
    else:
        st.caption("Phoenix scores checked. This page checks again every three minutes.")


if __name__=='__main__':
    print('Paired measurements and propagation fits',pull())

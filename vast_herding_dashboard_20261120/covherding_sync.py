"""Read-only Phoenix scores. Keep the last matched snapshot when disconnected."""
import gzip
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import streamlit as st

from vast_herding_dashboard_20261120 import omega_study as ui

ROOT = ui.DATA/'cov_weight_20261215'
SNAPSHOT = ROOT/'live_native.csv'
ENABLED = Path(__file__).with_name('.covherding_phoenix')
REMOTE = '/cs/labs/daphna/tomn/projects/cov_weight_20261215/export_live.py'
KEY = ['bank','method','condition','budget','seed','membership_key','annotation_sha256']
POINT = KEY[:4]


def validate(data, old=None):
    frame=data[KEY+['mlp','one_nn']].copy()
    for field in ('budget','seed','mlp','one_nn'):
        frame[field]=pd.to_numeric(frame[field],errors='raise')
    if frame.isna().any().any() or frame.duplicated(POINT).any():
        raise ValueError('Missing or duplicate scores')
    if not (frame.seed.eq(0) & frame.budget.isin(range(100,2001,100)) &
            frame.mlp.between(0,100) & frame.one_nn.between(0,100) &
            frame.membership_key.str.fullmatch('[a-f0-9]{64}')).all():
        raise ValueError('Invalid checkpoint')
    current=pd.read_csv(ROOT/'accuracy.csv')
    ref=pd.read_csv(ROOT/'archive_native.csv')
    annotation=ref[['bank','condition','annotation_sha256']].drop_duplicates()
    if len(frame.merge(annotation,on=list(annotation),validate='many_to_one'))!=len(frame):
        raise ValueError('Unmatched annotation vector')
    cand=frame[frame.method!='released_uherding']
    match=cand.merge(current,on=KEY,validate='one_to_one')
    if len(cand)!=len(match):
        raise ValueError('Unmatched acquisition')
    np.testing.assert_allclose(match.one_nn_x,match.one_nn_y,atol=.041)
    released=frame[frame.method.eq('released_uherding')]
    prior=ref[ref.method.eq('released_uherding')]
    check=prior.merge(released,on=KEY,validate='one_to_one')
    if len(check)!=len(prior.merge(released,on=POINT)):
        raise ValueError("Released U history changed")
    np.testing.assert_allclose(check.mlp_x,check.mlp_y,atol=.00001)
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=.041)
    if old is not None:
        matched=old.merge(frame,on=KEY,validate='one_to_one')
        if len(matched)!=len(old):
            raise ValueError('Previously verified score missing')
        for field in ['mlp','one_nn']:
            np.testing.assert_allclose(matched[field+'_x'],matched[field+'_y'],rtol=0,atol=1e-6)
    return frame.sort_values(POINT).reset_index(drop=True)


def overlay(frame,bank,release=False):
    if not SNAPSHOT.exists():
        return frame
    snap=pd.read_csv(SNAPSHOT)
    rows=snap[snap.bank.eq(bank) & (snap.method.eq('released_uherding')==release)]
    if rows.empty:
        return frame
    if release:
        extra=rows[~rows.set_index(POINT).index.isin(frame.set_index(POINT).index)]
        return pd.concat([frame,extra],ignore_index=True)
    updated=frame.set_index(KEY)
    verified=rows.set_index(KEY)
    if not verified.index.isin(updated.index).all():
        raise ValueError('The live MLP history belongs to a different acquisition')
    updated.update(verified[['mlp']])
    return updated.reset_index()


def pull():
    sock=Path(f'/tmp/daphna-lab-ssh-{os.getuid()}/gateway.sock')
    if not sock.is_socket():
        raise OSError('Offline')
    response=subprocess.run(['ssh','-S',str(sock),'-o','BatchMode=yes','-o','ProxyCommand=false',
                            'tomn@phoenix-gw.cs.huji.ac.il','python3',REMOTE],
                            timeout=22,capture_output=True,check=True)
    rows=json.loads(gzip.decompress(response.stdout))
    if not rows:
        if SNAPSHOT.exists():
            raise ValueError('Empty replacement')
        return 0
    old=pd.read_csv(SNAPSHOT) if SNAPSHOT.exists() else None
    data=validate(pd.DataFrame(rows),old)
    if old is None or len(old)<len(data):
        with NamedTemporaryFile('w',dir=ROOT,delete=False) as f:
            data.to_csv(f,index=False)
        Path(f.name).replace(SNAPSHOT)
    return len(data)


@st.cache_data(ttl=180,show_spinner=False)
def refresh():
    try:
        return pull()
    except (OSError,ValueError,AssertionError,KeyError,TypeError,EOFError,subprocess.SubprocessError):
        return None


@st.fragment(run_every=240)
def live():
    stamp=SNAPSHOT.stat().st_mtime_ns if SNAPSHOT.exists() else 0
    n=refresh()
    if n is None:
        st.caption("Phoenix offline or mismatched scores. Showing the last verified results.")
    elif SNAPSHOT.exists() and SNAPSHOT.stat().st_mtime_ns!=stamp:
        st.rerun()

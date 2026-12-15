"""Check paired deltas, coverage, all controls and heatmaps against the packed results."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import neighbour_ablations as app

def check():
    with np.load(app.SOURCE) as f: data={k:f[k] for k in f.files}
    assert len(data['keys'])==310 and len(data['repeats'])==24
    assert len(set(app.label(k) for k in data['keys']))==310
    for mode in (0,1,2,3):
        for c in app.CASES:
            d=app.select(data,'all',c,'all',mode)
            assert set().union(*map(set,app.sets(d).values()))==set(d)
            assert d[app.REF].shape==({'sym':36,'human':6}.get(c,9),20)
            assert all(np.isfinite(v).all() and v.min()>=0 and v.max()<=100 for v in d.values())
    for b in ['byol','simclr','imagenet50']:
        for c in ['clean','sym20','sym30','sym40','sym50']+(['human'] if b!='imagenet50' else []):
            j=['clean','sym20','sym30','sym40','sym50','human'].index(c)
            for i,sel in enumerate(['random','max','pc']):
                selected=app.select(data,b,c,sel)
                v=data[b+'0'][data['keys'].tolist().index(app.REG),:,j,:,1]
                test=v[:10].mean(0) if not i else v[i+9]
                np.testing.assert_allclose(selected[app.REG][0],test*100./data[b+'_den'][1])
    for c in ('clean','sym','human'):
        d=app.select(data,'all',c,'all')
        ranks=app.ranking(d,app.REF,14)
        row=ranks[ranks.ID.eq(app.REG)].iloc[0]
        assert row['Pairs']=={'clean':126,'sym':504,'human':84}[c]
        assert row['Wins']=={'clean':117,'sym':492,'human':84}[c]
        steady=app.ranking(d,app.REF,20).set_index('ID').loc[app.STABLE]
        assert steady['Wins']=={'clean':179,'sym':719,'human':120}[c]
        assert steady['Losses']==0
        fig=app.curve(d,[app.REF,app.REG],app.REF)
        np.testing.assert_array_equal(fig.data[0].y,0)
        assert abs(np.mean(fig.data[1].y[:14])-row['Gain (pp)'])<1e-6
        for grid in ['Neighbour count','Local shrinkage','Global shrinkage']:
            fig=app.heat(d,app.REF,14,grid)
            assert np.shape(fig.data[0].z)==((15,13) if grid=='Neighbour count' else (10,4))
    a=AppTest.from_file(str(HERE/'neighbour_ablations_tab.py'),default_timeout=25).run()
    assert not a.exception and len(a.get('plotly_chart'))==2
    assert a.selectbox(key='abl_case').value=='clean'
    a.segmented_control(key='abl_view').set_value('Accuracy vs. reference').run()
    a.selectbox(key='abl_case').select('sym').run()
    a.selectbox(key='abl_method').select('random').run()
    for fam in app.sets(data['keys'].tolist()):
        a.selectbox(key='abl_group').select(fam).run()
        assert not a.exception,a.exception
    a.selectbox(key='abl_reference').select('pool0').run()
    a.selectbox(key='abl_run').select(3).run()
    assert not a.exception and len(a.get('plotly_chart'))==1
    a.selectbox(key='abl_case').select('human').run()
    a.selectbox(key='abl_bank').select('imagenet50').run()
    assert not a.exception and 'CIFAR-100N · human' not in a.selectbox(key='abl_case').options
    a.segmented_control(key='abl_view').set_value('Pseudocode').run()
    assert not a.exception and 'Local' in a.markdown[-1].value
    print('Verified all 310 variants, three banks, paired win counts, heatmaps and controls.')

if __name__=='__main__':check()

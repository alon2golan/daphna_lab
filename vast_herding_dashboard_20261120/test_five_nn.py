from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from vast_herding_dashboard_20261120.five_nn import BANKS, SELECTORS, SOURCE, measurements, paired_summary


def test_results():
    raw=pd.read_csv(SOURCE)
    for bank in BANKS:
        data=measurements(bank)
        main=data[data.method.isin(list(SELECTORS)[:4])]
        assert len(main)==(720 if bank=='imagenet50' else 800)
        assert main.five_nn.between(0,100).all() and main.one_nn.between(0,100).all()
        old=raw[(raw.bank==bank)&raw.method.isin(['probcover','maxherding','pc_tuned'])]
        overlap=main.merge(old,on=['bank','condition','budget','membership_key','annotation_sha256'])
        assert len(overlap)>=300
        assert (overlap.five_nn_x-overlap.five_nn_y).abs().max()<1e-5
        for c,g in data.groupby('condition'):
            assert len(paired_summary(g,'one_nn'))==6


def test_page():
    a=AppTest.from_file(str(Path(__file__).with_name('five_nn_tab.py')),default_timeout=20).run()
    assert not a.exception and a.selectbox(key='five_noise').value=='clean'
    for bank in BANKS:
        a.selectbox(key='five_bank').select(bank).run()
        assert not a.exception and len(a.get('plotly_chart'))==1
        assert ('CIFAR-100N · human' in a.selectbox(key='five_noise').options)==(bank!='imagenet50')
    a.selectbox(key='five_noise').select('sym40').run()
    for name in ['5NN only','Gain vs. 1NN','Gain vs. MLP','Accuracy']:
        a.segmented_control(key='five_view').set_value(name).run()
        assert not a.exception
    a.selectbox(key='five_method').select('npc').run()
    a.selectbox(key='five_end').select(2000).run()
    a.selectbox(key='five_noise').select('asym50').run()
    assert not a.exception
    a.segmented_control(key='five_view').set_value('Pseudocode').run()
    assert not a.exception and 'tie' in a.markdown[0].value


if __name__=='__main__':
    test_results()
    test_page()

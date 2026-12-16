"""Compare ablation scores and chart values with frozen, paired acquisitions."""
from pathlib import Path
import sys

import pandas as pd
from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vast_herding_dashboard_20261120 import mass_panel as mix, scarce_panel as rank
from vast_herding_dashboard_20261120.test_direction_panel import figure
from vast_herding_dashboard_20261120.test_mass_panel import gains, gains_for


def check():
    q, h = rank.paired()
    pairs, _ = mix.pair_data()
    views, neural = mix.view_data(*mix.data())
    gains(neural, pd.read_csv(rank.ev.ROOT / 'view_volume_mlp_summary.csv'))
    gains(views[views.bank.isin(mix.ev.FOCUS)], pd.read_csv(rank.ev.ROOT / 'view_controls.csv'))
    for stem in ['view_average', 'view_metric', 'view_volume']:
        for item in ['summary', 'delta']:
            gains(views, pd.read_csv(rank.ev.ROOT / f'{stem}_{item}.csv'))
    for frame, name in [(q, 'class_rank_one_nn'), (h, 'class_rank_cpu_mlp'),
                        (q, 'rank_source_one_nn'), (pairs, 'pair_mix_one_nn')]:
        report = pd.read_csv(rank.ev.ROOT / f'{name}_summary.csv')
        gains(frame, report[report.reference.isin(frame.columns)])
    app = AppTest.from_file(str(HERE / 'coverherding_ablation_tab.py'), default_timeout=90).run()
    app.segmented_control(key='cova_study').set_value('Uncertainty weights').run()
    app.radio(key='scarce_group').set_value('Class rank').run()
    assert not app.exception, app.exception
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    cases = [('byol', 'clean'), ('byol', 'cifar100n'), ('simclr', 'clean'),
             ('simclr', 'cifar100n'), ('imagenet50', 'clean')]
    for bank, condition in cases:
        app.selectbox(key='scarce_bank').set_value(bank).run()
        app.selectbox(key='scarce_case').set_value(condition).run()
        assert not app.exception, app.exception
        banks = 3 if condition == 'clean' else 2
        assert len(app.get('plotly_chart')) == 2 and len(app.dataframe) == 4
        assert [len(app.dataframe[i].value) for i in (0, 2, 3)] == [6*banks, 2*banks, 5*banks]
        for ref in ['calibrated', 'originals', 'rank_only']:
            app.selectbox(key='direction_ref_scarce').set_value(ref).run()
            for i, frame in enumerate([h, q]):
                for m in rank.RANK + (rank.PREDICTORS if i else []):
                    figure(app, rank.NAMES[m], gains_for(frame, bank, condition, m, ref), i)
    app.segmented_control(key='cova_study').set_value('Support normalization').run()
    app.radio(key='mass_pool').set_value('Learning the mix').run()
    for bank, condition in cases:
        app.selectbox(key='pair_mix_bank').set_value(bank).run()
        app.selectbox(key='pair_mix_case').set_value(condition).run()
        assert not app.exception, app.exception
        assert len(app.get('plotly_chart')) == len(app.dataframe) == 1
        assert len(app.dataframe[0].value) == (6 if condition == 'clean' else 4)
        for ref in ['instantf', 'originals']:
            app.selectbox(key='direction_ref_pair_mix').set_value(ref).run()
            for m in mix.BLENDS:
                figure(app, mix.NAMES[m], gains_for(pairs, bank, condition, m, ref))
    app.radio(key='mass_pool').set_value('Original pools').run()
    app.selectbox(key='mass_mode').set_value('Two views').run()
    for bank, condition in [('byol','clean'), ('simclr','cifar100n'), ('imagenet50','clean'),
                            ('barlow','asym20'), ('moco','sym50')]:
        app.selectbox(key='mass_bank').set_value(bank).run()
        app.selectbox(key='mass_case').set_value(condition).run()
        assert not app.exception, app.exception
        for ref in ['instantf', 'dimension', 'originals']:
            app.selectbox(key='direction_ref_mass').set_value(ref).run()
            for m in mix.VIEWS:
                figure(app, mix.NAMES[m], gains_for(views, bank, condition, m, ref), -1)
            if bank in mix.ev.FOCUS:
                for m in mix.VIEWS[4:]:
                    figure(app, mix.NAMES[m], gains_for(neural, bank, condition, m, ref), 0)
                assert len(app.dataframe[2].value) == (8 if condition=='cifar100n' else 12)
            else:
                assert len(app.get('plotly_chart')) == 1
        assert len(app.dataframe[1].value) == (6 if condition=='cifar100n' else 9)
        card = app.dataframe[0].value
        assert len(card[card.Classifier.eq('1NN')]) == (24 if condition == 'cifar100n' else 30)
        assert 'Fixed 50/50 mix' in card.columns
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    for title in ['#### Learning the mix', '#### Class rank', '#### Two views']:
        assert title in app.markdown[-1].value
    print('Verified class ranks, predictors, mixing weights, paired scores and plotted differences')


if __name__ == '__main__':
    check()

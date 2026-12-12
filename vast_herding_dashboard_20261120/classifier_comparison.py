"""One acquisition history, five classifiers. Keep annotation draws separate."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


BANKS = {
    'CIFAR-100': {'byol':'BYOL','simclr':'SimCLR','barlow':'Barlow Twins','moco':'MoCo'},
    'ImageNet50': {'imagenet50':'BYOL'},
    'STL-10': {'stl10':'SimCLR'},
    'Tiny ImageNet': {'tinyimagenet':'BYOL'},
}
CASES = {'clean':'Clean', **{f'{k}{r}': f'{title} {r}%' for k,title in
         [('sym','Symmetric'),('asym','Asymmetric')] for r in (20,30,40,50)}, 'cifar100n':'CIFAR-100N · human'}
AL = {'probcover':'ProbCover','npc':'Netta’s NPC','maxherding':'MaxHerding','uherding':'U-Herding'}
STYLES = {
    'local': ('Local neighbors','#1479E7','circle'),
    'global': ('Global neighbors','#F08316','diamond'),
    'one_nn': ('1NN','#A457D6','triangle-up'),
    'mlp': ('MLP','#069C78','square'),
    'five_nn': ('5NN','#DB4164','cross'),
}
RADIUS = {'pc_calibrated':'95% purity', 'probcover':'Historical', 'pc_tuned':'Exploratory · clean test 1NN'}
SOURCE = Path(__file__).with_name('classifier_scores.csv')


def radius_options(rows):
    options={}
    for code,name in RADIUS.items():
        sub=rows[rows.method.eq(code)]
        if sub.empty:
            continue
        assert sub.radius.nunique()==1
        value=float(sub.radius.iloc[0])
        options[code]=f'{value:.2f} · {name}'
    return options


def plot(block, separate=False, compact=False):
    d=block.sort_values('budget')
    names=[value[0] for value in STYLES.values()]
    fig=make_subplots(rows=5,cols=1,shared_xaxes=True,vertical_spacing=.045,subplot_titles=names) if separate else go.Figure()
    for i,(key,(name,color,marker)) in enumerate(STYLES.items(),1):
        trace=go.Scatter(name=name,x=d.budget,y=d[key],mode='lines+markers',connectgaps=False,
            marker=dict(size=6 if compact else 7,color=color,symbol=marker),
            line=dict(width=2.3 if key in ('local','global') else 1.9,color=color,dash='solid'),
            customdata=d[['fitted_count']],hovertemplate='%{y:.2f}% · %{customdata[0]:,} fitted<extra>'+name+'</extra>')
        if separate:
            fig.add_trace(trace,row=i,col=1)
        else:
            fig.add_trace(trace)
    ticks=[int(v) for v in d.budget if v%200==0 or v==d.budget.max() or (not compact and v==d.budget.min())]
    fig.update_layout(height=1050 if separate else (365 if compact else 510), hovermode='x unified',
        margin=dict(l=5,r=8,t=30 if separate else 12,b=4), showlegend=not separate,
        legend=dict(orientation='h',yanchor='top',y=-.21 if compact else -.14,x=0,font=dict(size=12)),
        hoverlabel=dict(namelength=-1))
    fig.update_xaxes(tickvals=ticks,tickformat=',d',hoverformat=',d',showgrid=False)
    fig.update_yaxes(ticksuffix='%',zeroline=False,nticks=6)
    if separate:
        values=d[list(STYLES)].to_numpy(dtype=float)
        lo,hi=np.nanmin(values),np.nanmax(values)
        pad=max((hi-lo)*.06,1.)
        fig.update_yaxes(range=[max(lo-pad,0),min(hi+pad,100)])
        fig.update_xaxes(title_text='Label budget',row=5,col=1)
        fig.update_yaxes(title_text='Test accuracy',row=3,col=1)
    else:
        fig.update_xaxes(title_text='Label budget')
        fig.update_yaxes(title_text='Test accuracy')
    return fig


def panel(method, d, separate, compact):
    title=AL[method]+(' · δ = 0.65' if method=='npc' and len(d) else '')
    if method=='probcover' and len(d):
        title+=f' · δ = {d.radius.iloc[0]:.2f}'
    st.subheader(title,anchor=False)
    if d.empty:
        st.caption('No archived NPC selection for this dataset.' if method=='npc' and st.session_state.get('heads_dataset') in ('STL-10','Tiny ImageNet')
                   else 'No paired classifier measurements available yet.')
        return
    complete=d.dropna(subset=list(STYLES))
    if len(complete):
        leaders=complete[list(STYLES)].mean().sort_values(ascending=False)
        gain=(complete.local-complete['global']).round(6)
        st.caption(f'Highest mean over {len(complete)} shared budgets · {STYLES[leaders.index[0]][0]} {leaders.iloc[0]:.2f}%. '
                   f'Local vs global {gain.mean():+.2f} pp · {gain.gt(0).sum()}/{len(gain)} wins.')
    else:
        st.caption('The five-way mean will appear once all classifiers have a common budget.')
    st.plotly_chart(plot(d,separate,compact),width='stretch',key=f'heads_chart_{method}_{separate}_{compact}')
    gaps=[f'{style[0]} {d[k].count()}/{len(d)}' for k,style in STYLES.items() if d[k].isna().any()]
    if gaps:
        st.caption('Partial measurements · '+' · '.join(gaps))
    if method=='npc' and d.fitted_count.lt(5).any():
        st.caption('5NN needs five labeled images. AUM kept fewer than five at the missing points.')
    if method=='npc' and d.budget.max()<2000:
        if d.bank.eq('imagenet50').all() and d.condition.eq('asym50').all():
            st.caption('The original NPC run stopped at 1,500 labels. AUM retained zero images at 1,600.')
        else:
            st.caption(f'Last available NPC budget is {int(d.budget.max()):,} labels for this setting.')


def page():
    st.title('Classifier comparison')
    st.caption('Within each panel all five classifiers use the same labeled images. The x-axis is the label budget and the y-axis is clean test accuracy.')
    data=pd.read_csv(SOURCE)
    c1,c2,c3=st.columns(3)
    dataset=c1.selectbox('Dataset',[d for d,features in BANKS.items() if set(features)&set(data.bank)],key='heads_dataset')
    features=BANKS[dataset]
    bank=c2.selectbox('Features',[b for b in features if b in set(data.bank)],format_func=features.get,key='heads_bank')
    data=data[data.bank.eq(bank)]
    condition=c3.selectbox('Labels',[c for c in CASES if c in set(data.condition)],format_func=CASES.get,key='heads_condition')
    data=data[data.condition.eq(condition)]
    if data.draw.nunique()>1:
        draw=st.selectbox('Annotation draw',sorted(data.draw.unique()),key='heads_draw')
        data=data[data.draw.eq(draw)]
    l,r=st.columns([3,2])
    controls={'all':'All four',**AL}
    selected=l.segmented_control('Acquisition method',list(controls),format_func=controls.get,
                                 default='all',key='heads_acquisition') or 'all'
    radii=radius_options(data)
    pc=r.selectbox('ProbCover radius',list(radii),format_func=radii.get,
                   key=f'heads_radius_{bank}',disabled=selected not in ('all','probcover'))
    if pc=='pc_tuned' and selected in ('all','probcover'):
        st.caption('Exploratory only. The radius maximized mean clean test 1NN over 100–1,400 labels. The test set influenced this choice.')
    used=list(AL) if selected=='all' else [selected]
    separate=st.toggle('Five separate graphs',value=True,key='heads_separate')
    if selected=='all' and bank in ('stl10','tinyimagenet'):
        used.remove('npc')
        st.caption('STL-10 has no released NPC configuration. Its archive contains clean labels and two symmetric noise draws.' if bank=='stl10' else 'Tiny ImageNet has clean and symmetric runs through 1,400 labels. No NPC selection was archived. The official validation set serves as the clean test set.')
    table=[]
    for i,method in enumerate(used):
        if selected=='all' and i%2==0:
            boxes=st.columns(2,gap='large')
        block=data[data.method.eq(pc if method=='probcover' else method)].sort_values('budget')
        table.append(block.assign(acquisition=AL[method]))
        if selected=='all':
            with boxes[i%2]:
                panel(method,block,separate,True)
        else:
            panel(method,block,separate,False)
    with st.expander('How to read the curves'):
        st.markdown('''
- **Local neighbors** builds one feature transform using how each training image differs from its 13 closest other training images. **Global neighbors** uses the covariance of the training features themselves. There is no neighbor search in the global version. Both predict with the closest class prototype by cosine similarity.
- **1NN** returns the closest labeled image’s class. **5NN** returns the most frequent class among the five closest labeled images. The nearest member of a tied class breaks ties. The earlier five-neighbor uncertainty score used this same vote distribution during selection.
- **MLP** trains for 300 epochs on the same observed labels. Its checkpoint uses a separate clean validation set on CIFAR-100, ImageNet50 and Tiny ImageNet. STL-10 uses the final epoch. The prototype classifiers use the full unlabeled training pool to estimate their transforms.
- **Netta’s NPC** keeps its original radius 0.65. All five curves use the current subset kept by AUM. Hover to see how many labels were retained. The original NPC classifier is linear. Its accuracy appears separately in the table.
- **U-Herding** uses classifier uncertainty with the full eligible pool and fixed Gaussian bandwidth 1. The two prototype curves change the final predictions only.
- **95% purity** uses feature clustering on the eligible training images. The historical setting uses 0.65. The radius selector changes only the ProbCover panel. Each chart shows measured budgets only. All means compare budgets with five values.
''')
        st.markdown(r"""
**What differs between the two prototypes?** Let $z_i$ be an image's unit feature vector. Let $\mu$ be the training mean and $m_i$ the mean of its 13 nearest other training images. Only the choice of $C$ changes.

$$C_{\rm local}=\operatorname{Cov}(z_i-m_i), \qquad C_{\rm global}=\operatorname{Cov}(z_i)$$

Both transform each original feature into the unit vector along $C^{-1/4}(z_i-\mu)$. Both sum the fitted vectors for each class, normalize the sum and return the class with the largest cosine similarity. The 13 neighbors estimate variation. They never vote on the test image's class.

[Chen et al.](https://doi.org/10.1016/j.phpro.2012.02.289) used related neighbor scatter. [Mukundan et al.](https://arxiv.org/pdf/1811.11147#page=5) describe fractional whitening. [Qi et al.](https://arxiv.org/pdf/1712.07136#page=5) describe normalized class averages. These plots test the combination on fixed labeled sets.

**Separate check on MaxHerding labels.** Local gained 1.70 percentage points over global and 0.08 over a version using Chen-style neighbor scatter. We changed only the matrix estimate, keeping the same classifier. The second comparison tests one part of Chen's method. The averages cover two extra symmetric noise draws at 20–50%, 100–1,400 labels, CIFAR-100 BYOL and SimCLR, and ImageNet50 BYOL. Global led local on SimCLR by 0.35 points.
""")
    with st.expander('Accuracy by budget'):
        shown=pd.concat(table,ignore_index=True)
        if shown.empty:
            st.caption('No paired scores for this selection.')
            return
        cols=['acquisition','budget','fitted_count',*STYLES]
        if shown.npc_linear.notna().any():
            cols.append('npc_linear')
        display=shown[cols].rename(columns={'acquisition':'Acquisition','budget':'Budget','fitted_count':'Labels fitted',
            'npc_linear':'NPC linear (extra)',**{k:v[0] for k,v in STYLES.items()}}).round(3)
        st.dataframe(display,hide_index=True,width='stretch')
        st.download_button('Download matched scores',shown.to_csv(index=False),file_name=f'{bank}_{condition}_classifiers.csv',
                           mime='text/csv',key='heads_csv')

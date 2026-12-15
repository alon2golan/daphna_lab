"""Browse paired classifier experiments. Every average weights acquisitions equally."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SOURCE=Path(__file__).with_suffix('.npz')
BANKS={'all':'All three banks','byol':'CIFAR-100 · BYOL','simclr':'CIFAR-100 · SimCLR','imagenet50':'ImageNet50 · BYOL'}
CASES={'clean':'Clean','sym':'Symmetric · 20–50%',**{f'sym{r}':f'Symmetric {r}%' for r in (20,30,40,50)},'human':'CIFAR-100N · human'}
METHODS={'all':'All three','random':'Random','max':'MaxHerding','pc':'ProbCover'}
REF='k13_a0.25'
GLOB='k0_a0.25'
REG='reg0.5_a0.75'
STABLE='reg0.75_a1'
MAIN=[REF,STABLE,REG,'reg0.5_a1','k100_a0.5',GLOB]
SPECIAL={REF:'Local · original', GLOB:'Global · original', 'k0_a0':'Centered cosine · no whitening',
         'raw':'Raw cosine prototypes','randgraph':'13 random neighbours','pairs':'Pairwise differences',
         'diag':'Diagonal covariance','labeled_D':'Labeled covariance · full mean',
         'within':'Observed within-class covariance','no_center':'No feature centering',
         'no_unit':'No final feature normalization','raw_inputs':'No input normalization',
         'no_proto_unit':'Unnormalized class mean','euclidean':'Euclidean class mean',
         'kmeans2':'Two prototypes per class','pool0':'Labeled images only'}
K=[1,2,3,5,7,10,13,20,30,50,100,200,500,1000]
EXP=[-.25,0,.05,.1,.15,.2,.25,.3,.4,.5,.6,.75,1.]
REGS=[.0001,.001,.01,.03,.1,.2,.3,.5,.75,.9]
AQUA='#007F74'
COLORS=['#1469CE',AQUA,'#CB462F','#8455C3','#EB9205','#7D4C37','#B12F78','#358BBA','#65676B']

def label(key):
    if key in SPECIAL:return SPECIAL[key]
    if key.startswith(('reg','greg')):
        l,a=key.split('_a')
        return ('Global' if key.startswith('g') else 'Local')+' · λ='+l.split('reg')[1]+' · α='+a
    if key.startswith('k'):
        k,a=key[1:].split('_a')
        return ('Global' if k=='0' else f'Local · k={k}')+' · α='+a
    if key.startswith('pool'):return key[4:]+'% unlabeled'
    if key.startswith('mix'):return 'Local + Global · '+str(int(key[3:])*10)+'% Local'
    if key.startswith('radius'):return 'Adaptive radius · '+key[6:]
    m=re.fullmatch(r'(raw|global|local)_(w?)nn(\d+)',key)
    if m:return m[1].capitalize()+' · '+('weighted ' if m[2] else '')+m[3]+'NN'
    raise KeyError(key)

def sets(keys):
    choices={'Shortlist':MAIN+['k13_a0.5','k0_a0','k100_a0.25','k200_a0.3','k100_a0.4','k1_a0.5','greg0.5_a0.75'],
        'Covariance':[REF,GLOB,'k0_a0','randgraph','pairs','k1_a0.25','diag','labeled_D','within'],
        'Feature transform':[REF,'no_center','no_unit','raw_inputs','k0_a0','raw'],
        'Classifier':[REF,'euclidean','no_proto_unit','kmeans2']+[k for k in keys if 'nn' in k],
        'Unlabeled pool':['pool'+str(p) for p in (0,1,5,10,25,50,75)]+[REF],
        'Radius':[REF]+[k for k in keys if k.startswith('radius')],
        'Local + Global':[GLOB]+['mix'+str(i) for i in range(1,10)]+[REF],
        'Shrinkage':[REF,GLOB]+[k for k in keys if k.startswith(('reg','greg'))],
        'Neighbour count × strength':[k for k in keys if re.fullmatch('k[0-9]+_a.*',k)],
        'All variants':list(keys)}
    return {g:[k for k in v if k in keys] for g,v in choices.items() if any(k in keys for k in v)}

@st.cache_data(show_spinner=False)
def packed(path,stamp):
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}

def select(bundle,bank,case,method,draw=0,split=1):
    """Return method × (bank, acquisition, noise level) × budget scores."""
    banks=[b for b in list(BANKS)[1:] if (bank=='all' or bank==b) and not (b=='imagenet50' and case=='human')]
    ix=[1,2,3,4] if case=='sym' else [['clean','sym20','sym30','sym40','sym50','human'].index(case)]
    draws=[1,2] if draw==3 else [draw]
    out=[]
    for b in banks:
        x=np.mean([bundle[b+str(i)][...,split].astype('float64') for i in draws],axis=0)
        x=np.take(x,ix,axis=2)*100/bundle[b+'_den'][split]
        a=np.stack([x[:,:10].mean(1),x[:,10],x[:,11]],axis=1)
        if method!='all':
            j=list(METHODS).index(method)-1
            a=a[:,j:j+1]
        out.append(a.reshape(len(a),-1,20))
    names=bundle['repeats' if draw else 'keys'].tolist()
    return dict(zip(names,np.concatenate(out,axis=1)))

def ranking(data,ref,end):
    rows=[]
    for k,v in data.items():
        s=v[:,:end]
        gain=(s-data[ref][:,:end]).round(8)
        rows.append({'Variant':label(k),'Accuracy (%)':s.mean(),'Gain (pp)':gain.mean(),
                     'Wins':int((gain>0).sum()),'Ties':int((gain==0).sum()),'Losses':int((gain<0).sum()),'Pairs':gain.size,
                     'Budgets won':int((gain.mean(0).round(8)>0).sum()),'ID':k})
    return pd.DataFrame(rows).sort_values('Accuracy (%)',ascending=False).reset_index(drop=True)

def curve(data,keys,ref=None):
    fig=go.Figure()
    for i,k in enumerate(keys):
        vals=data[k].mean(0)
        y=vals if ref is None else (vals-data[ref].mean(0)).round(8)
        hover='%{y:.2f}%' if ref is None else '%{y:+.2f} pp · %{customdata:.2f}%'
        fig.add_scatter(name=label(k),x=list(range(100,2001,100)),y=y,customdata=vals,
                        mode='lines' if k==ref else 'lines+markers',
                        marker=dict(size=6),line=dict(width=3 if k in [ref,REG,STABLE] else 2.3,
                        color='#858A94' if k==ref else COLORS[i%len(COLORS)]),
                        hovertemplate=label(k)+' · '+hover+'<extra></extra>')
    fig.update_layout(height=485,margin=dict(l=10,r=10,t=8,b=15),hovermode='x unified',
                      legend=dict(orientation='h',y=-.17))
    fig.update_xaxes(title_text='Label budget',range=[75,2025],tickvals=[100,*range(200,2001,200)],tickformat=',d')
    fig.update_yaxes(title_text='Accuracy (%)' if ref is None else 'Gain vs. '+label(ref)+' (pp)',zeroline=False)
    return fig

def heat(data,ref,end,kind):
    if kind=='Neighbour count':
        y=['Global',*map(str,K)]
        x=EXP
        mat=[['k0_a0' if not a else f'k{k}_a{a:g}' for a in x] for k in [0,*K]]
    else:
        y=list(map(str,REGS))
        x=[.25,.5,.75,1.]
        prefix='reg' if kind=='Local shrinkage' else 'greg'
        mat=[[f'{prefix}{l:g}_a{a:g}' for a in x] for l in REGS]
    values=np.array([[data[k][:,:end].mean() for k in row] for row in mat])
    delta=values-data[ref][:,:end].mean()
    # Limit the color range so the very poor high exponents cannot hide small gains.
    limit=max(1.,float(np.percentile(abs(delta),65)))
    fig=go.Figure(go.Heatmap(z=delta,x=[f'{a:g}' for a in x],y=y,customdata=values,
            colorscale=[[0,'#DF785C'],[.5,'#F5F6F8'],[1,'#54B6A1']],zmin=-limit,zmax=limit,
            texttemplate='%{z:+.2f}',textfont=dict(color='#142735',size=11),colorbar=dict(title='pp'),
            hovertemplate='Row %{y} · α=%{x}<br>%{customdata:.3f}% · %{z:+.3f} pp<extra></extra>'))
    fig.update_layout(height=530,margin=dict(t=10,b=10,l=10,r=10))
    fig.update_xaxes(type='category',title='Whitening strength α')
    fig.update_yaxes(type='category',autorange='reversed',title='Neighbours k' if kind=='Neighbour count' else 'Shrinkage λ')
    return fig

def page():
    st.title('Neighbour ablations')
    view=st.segmented_control('View',['Accuracy','Accuracy vs. reference','Pseudocode'],
                              default='Accuracy',key='abl_view') or 'Accuracy'
    if view=='Pseudocode':
        st.markdown(SOURCE.with_suffix('.md').read_text())
        return
    bundle=packed(str(SOURCE),SOURCE.stat().st_mtime_ns)
    a,b,c,d=st.columns([1.4,1.3,1.15,1.2])
    bank=a.selectbox('Dataset and features',list(BANKS),format_func=BANKS.get,key='abl_bank')
    options=[k for k in CASES if k!='human' or bank!='imagenet50']
    case=b.selectbox('Labels',options,format_func=CASES.get,key='abl_case')
    method=c.selectbox('Selection',list(METHODS),format_func=METHODS.get,key='abl_method')
    samples={0:'Main study',3:'Both repeats',1:'Repeat 1',2:'Repeat 2'}
    draw=d.selectbox('Run',list(samples),format_func=samples.get,key='abl_run')
    a,b,c=st.columns([1.6,1.6,1])
    split=1 if c.selectbox('Evaluation',['Test','Validation'],key='abl_split')=='Test' else 0
    data=select(bundle,bank,case,method,draw,split)
    groups=sets(data)
    family=a.selectbox('Experiment family',list(groups),key='abl_group')
    refs=[REF]+sorted((k for k in data if k!=REF),key=label)
    ref=b.selectbox('Reference',refs,format_func=label,key='abl_reference')
    members=groups[family]
    choices=list(dict.fromkeys([ref,*members]))
    start=[k for k in [ref,*MAIN] if k in choices] if family in ('All variants','Shortlist') else choices[:7]
    if family=='Shrinkage':
        start=[ref,REG,'reg0.5_a1','reg0.75_a1','greg0.5_a0.75']
    if family=='Neighbour count × strength':
        start=[ref,'k13_a0.5','k100_a0.25','k200_a0.3','k100_a0.5',GLOB]
    selected=st.multiselect('Curves',choices,default=list(dict.fromkeys(k for k in start if k in choices)),
                            format_func=label,key='abl_lines_'+family+str(bool(draw)))
    if draw:
        st.caption('Repeat 1 uses random seeds 10–19 and repeat 2 uses 20–29. Each has a different symmetric draw. '
                   'Clean and human labels stay fixed, so MaxHerding and ProbCover reuse those results. The combined view averages both draws before counting wins.')
    if case=='human':
        st.caption('Official CIFAR-100N human labels, evaluated on clean CIFAR-100 test images. Only the two CIFAR-100 feature banks apply.')
    if method in ('all','pc'):
        st.caption('ProbCover uses the prior clean-test radius sweep (0.65 for CIFAR-100 and 0.85 for ImageNet50). Treat these selections as exploratory.')
    st.caption('Each feature bank, acquisition method and included noise rate has equal weight. Random averages ten shuffles. '
               'The reference is '+label(ref)+'. Shortlist methods were chosen after exploration.')
    if family=='Shortlist':
        st.caption('Local keeps 13 neighbours unless k is shown. Compare λ=0.75, α=1 for consistency and λ=0.5, α=0.75 for mean accuracy. '
                   'Choose All variants to rank the full study.')
    relative=view=='Accuracy vs. reference'
    curves,board,heatmaps=st.tabs(['Learning curves','Scorecard','Heatmaps'])
    with curves:
        if relative:st.caption('Gray marks zero. Positive values favor the displayed classifier over the reference.')
        if selected:
            lines=list(dict.fromkeys([ref,*selected])) if relative else selected
            st.plotly_chart(curve(data,lines,ref if relative else None),width='stretch',config={'displaylogo':False})
            chart=pd.DataFrame({'Budget':range(100,2001,100),**{label(k):data[k].mean(0) for k in lines}})
            st.download_button('Download displayed accuracies',chart.to_csv(index=False),'curves.csv','text/csv')
        else:st.info('Select at least one curve.')
    with board:
        end=st.radio('Scorecard budgets',[14,20,4],format_func=lambda n:f'100–{n*100:,}',horizontal=True,key='abl_end')
        st.caption('Ranks every variant in this family and the reference. A win is one positive paired gain at one budget, bank, acquisition and noise rate. '
                   'Budgets won compares the mean at each budget. Nested budgets are correlated.')
        ranks=ranking({k:data[k] for k in choices},ref,end)
        st.dataframe(ranks.drop(columns='ID').round(3),hide_index=True,width='stretch',height=min(500,38+36*len(ranks)))
        st.download_button('Download scorecard',ranks.to_csv(index=False),'scorecard.csv','text/csv')
        budget=st.selectbox('Accuracy at label budget',list(range(100,2001,100)),index=9,key='abl_detail')
        at=budget//100-1
        detail=pd.DataFrame([{'Variant':label(k),'Accuracy (%)':data[k][:,at].mean(),
                              'Gain (pp)':(data[k]-data[ref])[:,at].mean()} for k in choices])
        st.dataframe(detail.sort_values('Accuracy (%)',ascending=False).round(3),hide_index=True,width='stretch')
    with heatmaps:
        if draw:
            st.info('Select Main study for the complete grids. Repeats evaluate only the shortlist and controls.')
        else:
            kind=st.segmented_control('Grid',['Neighbour count','Local shrinkage','Global shrinkage'],
                                      default='Neighbour count',key='abl_map') or 'Neighbour count'
            st.caption('Mean gain in percentage points over '+label(ref)+' for 100–1,400 labels. '
                       'Green is higher. Color saturates for large differences. The numbers show the full gains.')
            st.plotly_chart(heat(data,ref,14,kind),width='stretch',config={'displaylogo':False})

"""Browse paired classifier experiments. Every average weights acquisitions equally."""
from pathlib import Path
import re
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from vast_herding_dashboard_20261120.budget_bands import BUDGETS, ALL, BANDS, leaders

SOURCE=Path(__file__).with_suffix('.npz')
BANKS={'all':'All three banks','byol':'CIFAR-100 · BYOL','simclr':'CIFAR-100 · SimCLR','imagenet50':'ImageNet50 · BYOL'}
CASES={'clean':'Clean','sym':'Symmetric · 20–50%',**{f'sym{r}':f'Symmetric {r}%' for r in (20,30,40,50)},'human':'CIFAR-100N · human'}
METHODS={'all':'All three','random':'Random','max':'MaxHerding','pc':'ProbCover','active':'MaxHerding + ProbCover'}
REF='k13_a0.25'
GLOB='k0_a0.25'
BEST='original_upper_bound'
REG='reg0.5_a0.75'
STABLE='reg0.75_a1'
EXT=SOURCE.with_name('neighbour_extended.npz')
METRICS=SOURCE.with_name('class_metrics.npz')
EXPERIMENTS=json.loads(METRICS.with_suffix('.json').read_text())
OPTIONS=SOURCE.with_name('neighbour_design.json')
META=json.loads(OPTIONS.read_text())
SHARED='reg0.75_a1.25'
MAIN=[REF,STABLE,SHARED,GLOB,'within','k0_a0.4',META['blend']]
SPECIAL={BEST:'Better original Local or Global · hindsight',REF:'Local · original', GLOB:'Global · original', 'k0_a0':'Centered cosine · no whitening',
         'raw':'Raw cosine prototypes','randgraph':'13 random neighbours','pairs':'Pairwise differences',
         'diag':'Diagonal covariance','labeled_D':'Labeled covariance · full mean',
         'within':'Observed within-class covariance','no_center':'No feature centering',
         'no_unit':'No final feature normalization','raw_inputs':'No input normalization',
         'no_proto_unit':'Unnormalized class mean','euclidean':'Euclidean class mean',
         'kmeans2':'Two prototypes per class','pool0':'Labeled images only'}
SPECIAL.update(EXPERIMENTS['names'])
K=[1,2,3,5,7,10,13,20,30,50,100,200,500,1000]
EXP=[-.25,0,.05,.1,.15,.2,.25,.3,.4,.5,.6,.75,1.]
REGS=[.0001,.001,.01,.03,.1,.2,.3,.5,.75,.9]
AQUA='#007F74'
ORIGINAL_COLORS={REF:'#1479E7',GLOB:'#F08316'}
COLORS=['#43528C',AQUA,'#CB462F','#8455C3','#939624','#7D4C37','#B12F78','#358BBA','#65676B']

def label(key):
    if key in SPECIAL:return SPECIAL[key]
    if key.startswith('fusion'):
        a,t=key[6:].split('_b')
        return f'Local + Global α={a} · '+('equal scores' if t=='0' else f'β={t}')
    if key.startswith(('joint','normoff')):
        k,l,a=re.fullmatch(r'(?:joint|normoff)([0-9]+)_l(.*)_a(.*)',key).groups()
        return ('No final norm' if key.startswith('normoff') else 'Local')+f' · k={k} · λ={l} · α={a}'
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
    choices={'Shortlist':MAIN+[REG,'reg0.5_a1','k100_a0.5','joint100_l0.5_a0.75','joint5_l0.5_a1','joint5_l0.5_a0.75','k0_a0.3','k13_a0.5','k0_a0','k100_a0.25','k200_a0.3','k100_a0.4','k1_a0.5','greg0.5_a0.75'],
        **{name:[group['ref'],*group['ids']] for name,group in EXPERIMENTS['groups'].items()
           if all(k in keys for k in group['ids'])},
        'Ten validation leaders':META['ten'],
        'One change per leader':list(META['design']),
        'Local + Global scores':[SHARED,GLOB,'k0_a0.4']+[k for k in keys if k.startswith('fusion')],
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

def bundle_with_metrics():
    original=packed(str(EXT),EXT.stat().st_mtime_ns)
    extra=packed(str(METRICS),METRICS.stat().st_mtime_ns)
    if extra['keys'].tolist()!=list(EXPERIMENTS['names']) or set(original['keys']) & set(extra['keys']):
        raise ValueError('Class metric results and labels do not match')
    return {**original,**{key:np.concatenate([original[key],v]) for key,v in extra.items()}}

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
        if method=='active':a=a[:,1:]
        elif method!='all':
            j=list(METHODS).index(method)-1
            a=a[:,j:j+1]
        out.append(a.reshape(len(a),-1,a.shape[-1]))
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

def refinements(data):
    rows=[]
    for parent in META['ten']:
        best=META['winners']['parent'][parent]
        if best not in data or parent not in data:continue
        gain=(data[best]-data[parent]).round(8)
        change=META['design'][best]['parents'][parent]
        rows.append({'Starting variant':label(parent),'Changed':{'lambda':'λ','alpha':'α','k':'k','unit':'normalization'}[change],
                     'Validation choice':label(best),'Gain (pp)':gain.mean(),
                     'Wins':int((gain>0).sum()),'Ties':int((gain==0).sum()),'Pairs':gain.size})
    return pd.DataFrame(rows)

def curve(data,keys,ref=None,budgets=None,*,labeler=label):
    if budgets is None:budgets=BUDGETS[:data[keys[0]].shape[1]]
    fig=go.Figure()
    for i,k in enumerate(keys):
        vals=data[k].mean(0)
        y=vals if ref is None else (vals-data[ref].mean(0)).round(8)
        hover='%{y:.2f}%' if ref is None else '%{y:+.2f} pp · %{customdata:.2f}%'
        fig.add_scatter(name=labeler(k),x=budgets,y=y,customdata=vals,
                        mode='lines' if k==ref else 'lines+markers',
                        marker=dict(size=6),line=dict(width=3 if k in [ref,REG,STABLE] else 2.3,
                        color=ORIGINAL_COLORS.get(k,'#858A94' if k==ref else COLORS[i%len(COLORS)])),
                        hovertemplate=labeler(k)+' · '+hover+'<extra></extra>')
    fig.update_layout(height=485,margin=dict(l=10,r=10,t=8,b=15),hovermode='x unified',
                      legend=dict(orientation='h',y=-.17))
    fig.update_xaxes(title_text='Label budget',range=[budgets[0]-45,budgets[-1]+75],tickvals=[budgets[0],*[b for b in budgets[1:] if b%(1000 if budgets[-1]>2000 else 200)==0]],tickformat=',d')
    fig.update_yaxes(title_text='Accuracy (%)' if ref is None else 'Gain vs. '+labeler(ref)+' (pp)',zeroline=False)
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
    values=np.array([[data[k][:,:end].mean() if k in data else np.nan for k in row] for row in mat])
    delta=values-data[ref][:,:end].mean()
    # Limit the color range so the very poor high exponents cannot hide small gains.
    limit=max(1.,float(np.nanpercentile(abs(delta),65) if np.isfinite(delta).any() else 1.))
    fig=go.Figure(go.Heatmap(z=delta,x=[f'{a:g}' for a in x],y=y,customdata=values,
            colorscale=[[0,'#DF785C'],[.5,'#F5F6F8'],[1,'#54B6A1']],zmin=-limit,zmax=limit,
            texttemplate='%{z:+.2f}',textfont=dict(color='#142735',size=11),colorbar=dict(title='pp'),
            hovertemplate='Row %{y} · α=%{x}<br>%{customdata:.3f}% · %{z:+.3f} pp<extra></extra>'))
    fig.update_layout(height=530,margin=dict(t=10,b=10,l=10,r=10))
    fig.update_xaxes(type='category',title='Whitening strength α')
    fig.update_yaxes(type='category',autorange='reversed',title='Neighbours k' if kind=='Neighbour count' else 'Shrinkage λ')
    return fig

def npc_filter_view():
    st.subheader('ImageNet50 · BYOL · Which labels survive NPC?',anchor=False)
    st.caption('Replay the same NPC selections with three final training sets. '
               'This diagnostic covers all 20 archived budgets from 100 to 2,000 with seed 0. '
               'Selection used LowBudgetAUM throughout. Only the final filter changes.')
    left,right=st.columns(2)
    labels={k:CASES[k] for k in ('sym50','sym40','sym30','sym20','clean')}
    case=left.selectbox('Labels',list(labels),format_func=labels.get,key='npc_diagnostic_case')
    heads={'global':'Global neighbours','local':'Local neighbours','one_nn':'1NN'}
    head=right.selectbox('Classifier',list(heads),format_func=heads.get,key='npc_diagnostic_head')
    df=pd.read_csv(SOURCE.with_name('npc_image50_filter.csv'))
    selected=df[df.condition==case]
    block={k:items.set_index('budget').sort_index() for k,items in selected.groupby('filter')}
    names={'aum':'LowBudgetAUM','cv':'Three-fold CV','all':'Keep all'}
    base=block['aum']
    summary=[]
    for k,title in names.items():
        x=block[k]
        gap=(x[head]-base[head]).round(8)
        summary.append({'Final filter':title,'Accuracy (%)':x[head].mean(),'Gain vs. AUM (pp)':gap.mean(),
                        'Budgets won':f'{(gap>0).sum()}/{len(gap)}' if k!='aum' else '—',
                        'Correct labels retained (%)':x.correct_recall.mean()})
    st.dataframe(pd.DataFrame(summary).round(2),hide_index=True,width='stretch')
    st.caption('Each row uses the same selected images and observed labels across all three filters. '
               'Class counts show how many of the 50 classes remain after filtering. '
               'Correct labels are counted afterwards using the known corruption mask.')
    values={'Labeled':base.index,'Correct before':base.initially_correct,'AUM kept':base.kept,
            'AUM correct':base.kept_correct,'AUM classes':base.classes,'CV kept':block['cv'].kept,
            'CV correct':block['cv'].kept_correct,'CV classes':block['cv'].classes}
    for k,title in names.items():
        values[title+' (%)']=block[k][head]
    st.dataframe(pd.DataFrame(values).round(2),hide_index=True,width='stretch',height=755)
    st.markdown('**Reading the results.** AUM can leave a very pure but tiny set. A prototype classifier can only '
                'predict classes with a surviving label. Cross-validation keeps examples when at least two '
                'of three logistic classifiers predict the observed label. Keep all uses every selected label.')
    st.caption('The [NPC paper, section 4](https://arxiv.org/pdf/2504.04506#page=6) used DINOv2 and cross-validation '
               'for its ImageNet50 linear experiment. This comparison retains our BYOL selections and evaluation classifiers.')
    st.download_button('Download all paired filter results',df.to_csv(index=False),'npc_image50_filter.csv','text/csv')


def fixed_blend_results(bundle):
    """Choose once per label regime on original validation, then freeze for both repeats."""
    chosen={}
    results=[]
    for c in ('clean','sym','human'):
        valid=select(bundle,'all',c,'all',0,0)
        if len(valid)!=509:raise ValueError('Expected the complete validation grid')
        m=max(sorted(valid),key=lambda k:valid[k].mean())
        chosen[c]=m
        row={'Labels':CASES[c],'Validation choice':label(m)}
        for draw,title in ((0,'Original'),(3,'Repeat mean')):
            data=select(bundle,'all',c,'all',draw)
            diff=(data[m]-np.maximum(data[REF],data[GLOB])).round(8)
            row[title+' wins']=f'{(diff>0).sum():,}/{diff.size:,}'
            row[title+' gain (pp)']=round(float(diff.mean()),3)
        results.append(row)
    return chosen,pd.DataFrame(results)


def fixed_blend_view(bundle):
    choices,table=fixed_blend_results(bundle)
    st.subheader('One classifier per label regime',anchor=False)
    st.caption('Validation picks one of 509 settings across all 36 budgets, three selection methods and '
               'available feature banks. The table compares that choice on test images with the better '
               'original Local or Global at each matched point. Both repeats reuse the chosen setting.')
    st.dataframe(table,hide_index=True,width='stretch')
    st.caption('Repeat mean averages the two extra runs before counting wins. Symmetric noise uses new '
               'label draws. The clean and human labels are fixed, so only the random selections change there. '
               'Each random result averages ten shuffles. Nested budgets share images.')
    st.markdown('**Inspect the selected classifier**')
    left,mid,right=st.columns(3)
    bank=left.selectbox('Dataset and features',list(BANKS),format_func=BANKS.get,key='fixed_bank')
    cases=[k for k in CASES if k!='human' or bank!='imagenet50']
    case=mid.selectbox('Labels',cases,format_func=CASES.get,key='fixed_case')
    method=right.selectbox('Selection',list(METHODS),format_func=METHODS.get,key='fixed_method')
    run=st.segmented_control('Run',['Original','Both repeats'],default='Original',key='fixed_run')
    d=select(bundle,bank,case,method,3 if run=='Both repeats' else 0)
    m=choices['sym' if case.startswith('sym') else case]
    d[BEST]=np.maximum(d[REF],d[GLOB])
    st.caption('Filters change only the chart. The blend gives Global weight B/(B + βC) for B labels and C classes. '
               'Local receives the rest. The two classifiers use the same labeled images.')
    st.plotly_chart(curve(d,[BEST,m,REF,GLOB],BEST,BUDGETS),width='stretch',config={'displaylogo':False})
    diff=(d[m]-d[BEST]).round(8)
    st.caption(f'{label(m)} wins {np.count_nonzero(diff>0):,}/{diff.size:,} paired comparisons '
               f'with a mean change of {diff.mean():+.3f} pp. The horizontal line is the better original at each point.')
    scores=pd.DataFrame({'Budget':BUDGETS,**{label(k):d[k].mean(0) for k in [m,REF,GLOB,BEST]}})
    st.download_button('Download chart scores',scores.to_csv(index=False),'fixed_blend.csv','text/csv')


def page():
    st.title('Neighbour ablations')
    default={'fixed-blend':'Fixed blend','abcd':'A–D'}.get(st.query_params.get('study'),'Accuracy')
    view=st.segmented_control('View',['Accuracy','Accuracy vs. reference','Fixed blend','A–D','Pseudocode','NPC filter · ImageNet50'],
                              default=default,key='abl_view') or 'Accuracy'
    if view=='A–D':
        from vast_herding_dashboard_20261120 import neighbour_interpolation
        neighbour_interpolation.page(BANKS,CASES,METHODS,curve)
        return
    if view=='Fixed blend':
        fixed_blend_view(bundle_with_metrics())
        return
    if view=='NPC filter · ImageNet50':
        npc_filter_view()
        return
    if view=='Pseudocode':
        st.markdown(SOURCE.with_suffix('.md').read_text())
        return
    bundle=bundle_with_metrics()
    budgets=BUDGETS
    horizon=ALL
    a,b,c,d=st.columns([1.4,1.3,1.15,1.2])
    bank=a.selectbox('Dataset and features',list(BANKS),format_func=BANKS.get,key='abl_bank')
    options=[k for k in CASES if k!='human' or bank!='imagenet50']
    case=b.selectbox('Labels',options,format_func=CASES.get,key='abl_case')
    method=c.selectbox('Selection',list(METHODS),format_func=METHODS.get,key='abl_method')
    samples={0:'Main study',3:'Both repeats',1:'Repeat 1',2:'Repeat 2'}
    draw=d.selectbox('Run',list(samples),format_func=samples.get,key='abl_run')
    a,b,c=st.columns([1.6,1.6,1])
    split=1 if c.selectbox('Evaluation',['Test','Validation'],key='abl_split')=='Test' else 0
    full=select(bundle,bank,case,method,draw,split)
    data=full.copy()
    if bank in ('imagenet50','all') and method in ('pc','all','active') and case!='human':
        st.caption('ImageNet50 ProbCover reached full coverage at 9,047. The last two budgets break zero-gain ties by lowest unused ID.')
    groups=sets(data)
    family=a.selectbox('Experiment family',list(groups),key='abl_group')
    study=EXPERIMENTS['groups'].get(family)
    parent=None
    if family=='One change per leader':
        parent=st.selectbox('Starting variant',[k for k in META['ten'] if k in data],format_func=label,key='abl_parent')
        groups[family]=[k for k in groups[family] if parent in META['design'][k]['parents']]
        st.caption('The reference defaults to this starting variant. Each alternative changes one setting. The scorecard ranks the full family.')
    default_ref=parent or (study['ref'] if study else REF)
    refs=[default_ref,BEST]+sorted((k for k in data if k!=default_ref),key=label)
    data[BEST]=np.maximum(data[REF],data[GLOB])
    ref=b.selectbox('Reference',refs,format_func=label,key='abl_reference'+(family if study else parent or ''))
    if ref==BEST:
        st.caption('Hindsight reference takes the higher of the two original accuracies separately at each bank, selector, budget and noise rate. Random shuffles are averaged first. This is a comparison bound only.')
    members=groups[family]
    choices=list(dict.fromkeys([ref,*members]))
    if parent:
        verdict=META['winners']['parent'][parent]
        st.caption('Best by joint validation accuracy in this family · '+label(verdict))
    if family=='Local + Global scores' and META['blend']:
        st.caption('Best by joint validation accuracy · '+label(META['blend']))
    start=[k for k in [ref,*MAIN] if k in choices] if family in ('All variants','Shortlist') else choices[:7]
    if study:
        base=study['ref']
        head='L' if base==REF else 'G'
        if family.startswith('Class covariance'):
            start=[ref,base]+[f'metric_{head}_{suffix}' for suffix in ('cov','covm','prec0','precunit','dists')]
            st.caption('Only the final score changes. Exact covariance gives zero for a class seen once. '
                       'Hide the exact curve to compare the regularized scores more closely. '
                       'Full inverse weights the dot product. Mahalanobis distance uses a diagonal inverse.')
        else:
            start=[ref,base,*(['raw_inputs','no_unit','no_proto_unit'] if head=='L' else
                  ['nrm_G_raw_unit_unit','nrm_G_unit_raw_unit','nrm_G_unit_unit_mean']),f'nrm_{head}_unit_unit_sum']
            st.caption('Input, labeled support and class prototype can each be normalized separately. '
                       'Mean divides by the class count. Sum keeps the class count. Scaling only the query preserves the predicted class.')
    if parent:start=[parent,META['winners']['parent'][parent],REF,GLOB]
    if family=='Local + Global scores':start=[ref,SHARED,GLOB,'k0_a0.4',META['blend'],'fusion0.4_b0']
    if family=='Shrinkage':
        start=[ref,REG,'reg0.5_a1','reg0.75_a1','greg0.5_a0.75']
    if family=='Neighbour count × strength':
        start=[ref,'k13_a0.5','k100_a0.25','k200_a0.3','k100_a0.5',GLOB]
    selected=st.multiselect('Curves',choices,default=list(dict.fromkeys(k for k in start if k in choices)),
                            format_func=label,key='abl_lines_'+family+(parent or '')+str(bool(draw)))
    if draw:
        st.caption('Repeat 1 uses random seeds 10–19 and repeat 2 uses 20–29. Each has a different symmetric draw. '
                   'Clean and human labels stay fixed, so MaxHerding and ProbCover reuse those results. The combined view averages both draws before counting wins.')
    if case=='human':
        st.caption('Official CIFAR-100N human labels, evaluated on clean CIFAR-100 test images. Only the two CIFAR-100 feature banks apply.')
    if method in ('all','pc','active'):
        st.caption('ProbCover uses the prior clean-test radius sweep (0.65 for CIFAR-100 and 0.85 for ImageNet50). Treat these selections as exploratory.')
    st.caption('Each feature bank, acquisition method and included noise rate has equal weight. Random averages ten shuffles. '
               'The curve reference is '+label(ref)+'. Shortlist methods were chosen after exploration.')
    if family=='Shortlist':
        st.caption('Local uses 13 neighbours unless k is shown. The joint validation choice uses λ=0.75 and α=1.25. '
                   'Select Ten validation leaders or One change per leader to inspect the follow-ups.')
    relative=view=='Accuracy vs. reference'
    curves,summary,board,heatmaps=st.tabs(['Learning curves','Budget winners','Scorecard','Heatmaps'])
    with summary:
        st.subheader('Which classifier wins as the budget grows?',anchor=False)
        st.caption('All three ranges are shown together. Dataset, labels, selection and run follow the filters above. '
                   'This comparison covers every variant with all 36 budgets, regardless of the curves or family selected.')
        rule=st.radio('Budget cutoffs',list(BANDS),horizontal=True,key='abl_rule')
        if rule==list(BANDS)[0]:
            st.caption('Low through 2,000 · Mid through 6,000 · High above 6,000. '
                       'Adapted from [U-Herding, Fig. 4a](https://arxiv.org/pdf/2412.20644#page=9). '
                       'We apply the CIFAR-100 cutoffs to both datasets and stop at 10,000.')
        else:
            st.caption('Low through 1,400 · Mid through 3,000 · High above 3,000. Each checkpoint belongs to one range.')
        if full:
            va=select(bundle,bank,case,method,draw,0) if split else full
            bound=np.maximum(full[REF],full[GLOB])
            rows=leaders(va,full,BANDS[rule],bound)
            frame=pd.DataFrame([{'Range':tier,'Labels':r['band'],'Validation pick':label(r['choice']),
                'Accuracy (%)':r['accuracy'],'Gain (pp)':r['gain'],'Wins':f"{r['wins']}/{r['pairs']}",
                'Highest observed':label(r['peak']),'Peak (%)':r['maximum'],'Within 0.10 pp':r['within_01']}
                for tier,r in zip(['Low','Mid','High'],rows)])
            st.caption(f'{len(full)} settings. Validation chooses the classifier. Accuracy, gains and wins use '
                       +('test' if split else 'validation')+' scores. The reference here is the better original Local or Global at each matched point.')
            st.dataframe(frame.round(3),hide_index=True,width='stretch')
            if any(r['choice']=='within' or r['peak']=='within' for r in rows):
                st.caption('Within-class covariance uses only the labeled images for the covariance. Subtract the observed class mean from each image, then apply the original quarter power to the resulting covariance. The full training pool still determines the centering mean.')
            common=label(rows[0]['fixed'])
            switch=sum(r['gain_vs_fixed'] for r in rows)/3
            st.markdown(f'**Does switching help?** Choosing separately in each range gives **{switch:+.3f} pp** '
                        f'compared with using **{common}** throughout. Validation chooses the common setting with equal weight per range.')
            st.caption('Highest observed is the best mean on the displayed split. The last column counts settings within 0.10 pp of it. '
                       'Nested budgets share images. Win counts describe consistency and do not measure statistical significance.')
            lines=list(dict.fromkeys([REF,GLOB,rows[0]['fixed'],*[r['choice'] for r in rows]]))
            paired={**full,BEST:bound}
            st.plotly_chart(curve(paired,[BEST,*lines] if relative else lines,BEST if relative else None),
                            key='abl_winner_curve',width='stretch',config={'displaylogo':False})
            st.download_button('Download budget winners',pd.DataFrame(rows).to_csv(index=False),'winners.csv','text/csv')
        else:st.info('The complete follow-up grid is pending for this run.')
    with curves:
        if relative:st.caption('Gray marks zero. Positive values favor the displayed classifier over the reference.')
        if selected:
            lines=list(dict.fromkeys([ref,*selected])) if relative else selected
            st.plotly_chart(curve(data,lines,ref if relative else None,budgets),width='stretch',config={'displaylogo':False})
            chart=pd.DataFrame({'Budget':budgets,**{label(k):data[k].mean(0) for k in lines}})
            st.download_button('Download displayed accuracies',chart.to_csv(index=False),'curves.csv','text/csv')
        else:st.info('Select at least one curve.')
    with board:
        st.caption(f'Scorecard and heatmaps cover {horizon} labels.')
        if study:
            valid=select(bundle,bank,case,method,draw,0) if split else full
            ids=study['ids']
            picks=leaders({k:valid[k] for k in ids},{k:full[k] for k in ids},BANDS[rule],data[ref])
            st.caption('Validation chooses one change from this family in each range. Gains use the selected reference. '
                       'The table below it ranks the full family over all 36 budgets.')
            st.dataframe(pd.DataFrame([{'Labels':r['band'],'Validation pick':label(r['choice']),
                'Accuracy (%)':r['accuracy'],'Gain (pp)':r['gain'],'Wins':f"{r['wins']}/{r['pairs']}"}
                for r in picks]).round(3),hide_index=True,width='stretch')
        if family in ('Ten validation leaders','One change per leader'):
            changes=refinements(data)
            if not changes.empty:
                st.subheader('One change per leader',anchor=False)
                st.caption('The second setting was chosen on combined low and extended validation accuracy. Each gain here is measured against its own starting variant on the selected filters.')
                st.dataframe(changes.round(3),hide_index=True,width='stretch')
                st.download_button('Download paired changes',changes.to_csv(index=False),'paired_changes.csv','text/csv')
                st.subheader('Rankings against the selected reference',anchor=False)
        end=len(budgets)
        st.caption('Ranks every variant in this family and the reference. A win is one positive paired gain at one budget, bank, acquisition and noise rate. '
                   'Budgets won compares the mean at each budget. Nested budgets are correlated.')
        ranks=ranking({k:data[k] for k in choices},ref,end)
        st.dataframe(ranks.drop(columns='ID').round(3),hide_index=True,width='stretch',height=min(500,38+36*len(ranks)))
        st.download_button('Download scorecard',ranks.to_csv(index=False),'scorecard.csv','text/csv')
        budget=st.selectbox('Accuracy at label budget',budgets,index=min(9,len(budgets)-1),key='abl_detail')
        at=budgets.index(budget)
        detail=pd.DataFrame([{'Variant':label(k),'Accuracy (%)':data[k][:,at].mean(),
                              'Gain (pp)':(data[k]-data[ref])[:,at].mean()} for k in choices])
        st.dataframe(detail.sort_values('Accuracy (%)',ascending=False).round(3),hide_index=True,width='stretch')
    with heatmaps:
        if draw:
            st.info('Select Main study for the complete grids. Repeats include the class covariance and normalization experiments, shortlist and controls.')
        else:
            kind=st.segmented_control('Grid',['Neighbour count','Local shrinkage','Global shrinkage'],
                                      default='Neighbour count',key='abl_map') or 'Neighbour count'
            st.caption('Mean gain in percentage points over '+label(ref)+f' for {horizon} labels. '
                       'Green is higher. Color saturates for large differences. The numbers show the full gains.')
            st.plotly_chart(heat(data,ref,end,kind),width='stretch',config={'displaylogo':False})

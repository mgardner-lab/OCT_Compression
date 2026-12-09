"""Exploratory codec comparisons at common achieved cohort-mean bitrates."""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
from .analysis import DATASETS, load_entry
from .statistics import predictions

TARGETS = (.2,.4,.8,1.6)


def interpolate(x,y,target,log_rate):
    order=np.argsort(x,axis=1)
    x=np.take_along_axis(x,order,axis=1);y=np.take_along_axis(y,order,axis=1)
    if not np.all(np.diff(x,axis=1)>0):raise AssertionError('Duplicate or unordered achieved rates.')
    valid=(x[:,0]<=target)&(target<=x[:,-1])
    j=np.clip((x<=target).sum(axis=1)-1,0,x.shape[1]-2);row=np.arange(len(x))
    a=x[row,j];b=x[row,j+1]
    weight=(np.log(target)-np.log(a))/(np.log(b)-np.log(a)) if log_rate else (target-a)/(b-a)
    out=y[row,j]+weight*(y[row,j+1]-y[row,j]);out[~valid]=np.nan
    return out


def run_codec(root:Path,out:Path,mode:str):
    registry=pd.read_csv(root/'data/score_registry.csv')
    B=2000 if mode=='full' else 100
    with np.load(root/'data/codec_bootstrap_draws.npz',allow_pickle=False) as z:
        draws={k:z[k] for k in z.files}
    result=[]; replicates=[]; observed=[]
    for ds in DATASETS:
        ids=draws[ds+'_GroupIDs'].astype(str);G=len(ids)
        C=np.vstack([np.ones((1,G)),draws[ds+'_Counts'][:B]])
        code={s:i for i,s in enumerate(ids)}
        for task,t in registry[registry.Dataset==ds].groupby('Task',sort=True):
            architectures=[]
            for model,m in t.groupby('Model',sort=True):
                values=[]
                for row in m.sort_values('Seed').itertuples():
                    entry=load_entry(root,row);gi=np.array([code[s] for s in entry['GroupID']])
                    n=len(gi);p=predictions(entry);y=entry['TruthIndex'];nonref=entry['LevelsCodec']!='reference'
                    den=C@np.bincount(gi,minlength=G)
                    correct=p[:,nonref]==y[:,None];switched=p[:,nonref]!=p[:,:1]
                    sums=[]
                    for v in [correct,switched,entry['BPP'][:,nonref]]:
                        gs=np.column_stack([np.bincount(gi,weights=v[:,j],minlength=G) for j in range(v.shape[1])])
                        sums.append((C@gs)/den[:,None])
                    values.append(np.stack(sums,axis=-1))
                if len(values)!=3:raise AssertionError('Expected three fixed fits.')
                architectures.append(np.mean(values,axis=0))
            M=len(architectures)
            if M!=(2 if ds=='OLIVES_replication' else 3):raise AssertionError('Architecture set changed.')
            codecs=entry['LevelsCodec'][nonref];settings=entry['LevelsSetting'][nonref]
            mean=np.mean(architectures,axis=0)
            for level in range(len(codecs)):
                for j,metric in enumerate(['Accuracy','SwitchRate']):
                    v=100*mean[:,level,j];lo,hi=np.quantile(v[1:],[.025,.975],method='linear')
                    observed.append(dict(Dataset=ds,Task=task,Codec=str(codecs[level]),Setting=settings[level],
                        MeanBPP=mean[0,level,2],Metric=metric,MeanPct=v[0],LowerCIPct=lo,UpperCIPct=hi,
                        NArchitectures=M,NFixedFitsPerArchitecture=3,NImages=n,NGroups=G,
                        ValidBootstrapDraws=B,CILevel=.95))
            for scale in ['log_bpp','linear_bpp']:
                for target in TARGETS:
                    if not all(all(a[0,codecs==c,2].min()<=target<=a[0,codecs==c,2].max() for c in ['jpeg','jp2']) for a in architectures):continue
                    for j,metric in enumerate(['Accuracy','SwitchRate']):
                        estimates={c:np.mean([100*interpolate(a[:,codecs==c,2],a[:,codecs==c,j],target,scale=='log_bpp') for a in architectures],axis=0) for c in ['jpeg','jp2']}
                        diff=estimates['jp2']-estimates['jpeg']
                        if not np.isfinite(diff).all():raise AssertionError('A bootstrap bitrate lies outside common interpolation support.')
                        lo,hi=np.quantile(diff[1:],[.025,.975],method='linear')
                        result.append(dict(Dataset=ds,Task=task,Metric=metric,TargetMeanBPP=target,Interpolation=scale,
                            NArchitectures=M,NFixedFitsPerArchitecture=3,NImages=n,NGroups=G,JPEG=estimates['jpeg'][0],
                            JPEG2000=estimates['jp2'][0],DifferenceJP2MinusJPEG_PP=diff[0],
                            LowerPointwise95CI_PP=lo,UpperPointwise95CI_PP=hi,ValidPairedDraws=B))
                        replicates.append(diff[1:])
            print(f'Codec comparison: {ds} / {task}',flush=True)
    R=pd.DataFrame(result);D=np.column_stack(replicates);O=pd.DataFrame(observed)
    if R.shape[0]!=108 or len(O)!=182:raise AssertionError('Codec comparison family changed.')
    family=R.TargetMeanBPP.eq(.2).to_numpy()
    for selected,prefix in [(family,'LowRateFamily'),(np.ones(len(R),bool),'Simultaneous')]:
        centers=R.loc[selected,'DifferenceJP2MinusJPEG_PP'].to_numpy()
        se=D[:,selected].std(axis=0,ddof=1)
        critical=np.quantile(np.max(np.abs((D[:,selected]-centers)/se),axis=1),.95,method='higher')
        R['Lower'+prefix+'95CI_PP']=np.nan;R['Upper'+prefix+'95CI_PP']=np.nan
        R.loc[selected,'Lower'+prefix+'95CI_PP']=centers-critical*se
        R.loc[selected,'Upper'+prefix+'95CI_PP']=centers+critical*se
        if prefix=='Simultaneous':all_critical=float(critical)
    R['LowRateFamily']=family
    R.to_csv(out/'pooled_paired_codec_contrasts.csv',index=False,float_format='%.17g')
    O.to_csv(out/'observed_model_mean_ci.csv',index=False,float_format='%.17g')
    np.savez_compressed(out/'codec_bootstrap_replicates.npz',DifferencesPP=D)
    checks=[]
    for table,name,keys,cols in [
        (R,'pooled_paired_codec_contrasts.csv',['Dataset','Task','Metric','TargetMeanBPP','Interpolation'],
         ['JPEG','JPEG2000','DifferenceJP2MinusJPEG_PP']+(['LowerPointwise95CI_PP','UpperPointwise95CI_PP','LowerSimultaneous95CI_PP','UpperSimultaneous95CI_PP'] if mode=='full' else [])),
        (O,'observed_model_mean_ci.csv',['Dataset','Task','Metric','Codec','Setting'],
         ['MeanBPP','MeanPct']+(['LowerCIPct','UpperCIPct'] if mode=='full' else []))]:
        ref=pd.read_csv(root/'reference/tables'/name)
        z=table.merge(ref,on=keys,how='outer',validate='one_to_one',suffixes=('_new','_old'),indicator=True)
        if not z._merge.eq('both').all():raise AssertionError('Codec reference keys changed.')
        for col in cols:
            difference=float(np.abs(z[col+'_new']-z[col+'_old']).max())
            if difference>1e-8:raise AssertionError(f'Codec {name}/{col} differs by {difference}')
            checks.append(dict(Table=name,Column=col,MaxAbsoluteDifference=difference,Passed=True))
    pd.DataFrame(checks).to_csv(out/'codec_reference_checks.csv',index=False)
    receipt=dict(State='passed',Mode=mode,BootstrapDraws=B,FamilySize=108,CurveRows=182,
        MaximumStandardizedDeviationCritical95=all_critical,ConfidenceIntervalsVerified=mode=='full',
        MaxReferenceDifference=max(x['MaxAbsoluteDifference'] for x in checks),
        DrawStream='data/codec_bootstrap_draws.npz (separate from the main-analysis stream)',
        Adjustment='Approximate simultaneous maximum absolute standardized bootstrap-deviation intervals; fixed contrast bootstrap SD.',
        Scope='Exploratory, fixed fitted architectures, interpolated cohort-mean rates; no universal codec-superiority inference.')
    (out/'codec_validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return R,O

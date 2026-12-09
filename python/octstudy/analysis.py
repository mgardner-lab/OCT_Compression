"""Reconstruct paired study endpoints from the released score tensors."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .statistics import METRICS, divide, endpoint_arrays, interval, predictions

KEY = ['Dataset','Task','Model','Seed','Analysis','Level','Truth','Metric']
DATASETS = ['OCTDL','Kermany_native4','OLIVES_replication']
FOCUS_METRICS = ['Accuracy','AccuracyChange','SwitchRate','CorrectToWrong','WrongToCorrect','WrongWrongSwitch']


def load_entry(root, row):
    file = (root / row.NumpyFile).resolve()
    if not file.is_relative_to(root.resolve()): raise ValueError('Score path leaves the package.')
    with np.load(file, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def rows_for(values, row, entry, analysis, truth, weight, seed):
    low, high, valid = interval(values[1:])
    active = weight > 0
    base = dict(Dataset=row.Dataset,Task=row.Task,Model=row.Model,Seed=seed,
                Analysis=analysis,Truth=truth,NImages=int(active.sum()),
                NGroups=len(np.unique(entry['GroupID'][active])),
                NPatients=len(np.unique(entry['PatientID'][active])),
                NSeeds=1 if np.isfinite(seed) else 3,BootstrapTotal=len(values)-1)
    base['SparseGroups'] = base['NGroups'] < 20
    result=[]
    for level in range(values.shape[1]):
        meta=dict(base,Level=level+1,Name=str(entry['LevelsName'][level]),
                  Codec=str(entry['LevelsCodec'][level]),Setting=entry['LevelsSetting'][level])
        for j,metric in enumerate(METRICS):
            result.append(dict(meta,Metric=metric,Estimate=values[0,level,j],
                               Lower=low[level,j],Upper=high[level,j],ValidBootstrap=int(valid[level,j])))
    return result


def weights_for(entry, full):
    n=len(entry['TruthIndex'])
    out={'image_weighted':np.ones(n)}
    if full:
        _,pi=np.unique(entry['PatientID'],return_inverse=True)
        out['equal_patient']=1/np.bincount(pi)[pi]
        out['unique_pixel']=entry['UniquePixelSelected'].astype(float)
        out['one_scan_per_patient']=entry['OneScanPerPatientSelected'].astype(float)
        for carrier in np.unique(entry['Carrier']):out['carrier_'+str(carrier)]=(entry['Carrier']==carrier).astype(float)
    return out


def direction_arrays(entry, gi, counts):
    y=entry['TruthIndex']; p=predictions(entry); classes=entry['ClassNames']
    groups=counts.shape[1]; C=np.vstack([np.ones((1,groups)),counts]); total=C@np.bincount(gi,minlength=groups)
    out={}; raw=[]
    for level in range(p.shape[1]):
        for source in range(len(classes)):
            ref=p[:,0]==source
            refden=C@np.bincount(gi,weights=ref,minlength=groups)
            for target in range(len(classes)):
                if source==target:continue
                event=ref & (p[:,level]==target)
                ctw=event & (p[:,0]==y) & (p[:,level]!=y)
                n=C@np.bincount(gi,weights=event,minlength=groups)
                harm=C@np.bincount(gi,weights=ctw,minlength=groups)
                out[level,source,target]=np.column_stack([n,divide(n,total),divide(n,refden),divide(harm,total)])
                for truth in [-1]+list(range(len(classes))):
                    mask=np.ones(len(y),bool) if truth==-1 else y==truth
                    den=int((mask & ref).sum())
                    if den==0 and truth!=-1:continue
                    ev=event & mask; correct=p[:,level]==y; rc=p[:,0]==y
                    raw.append(dict(Level=level+1,Name=str(entry['LevelsName'][level]),Codec=str(entry['LevelsCodec'][level]),
                         Setting=entry['LevelsSetting'][level],Truth='ALL' if truth==-1 else str(classes[truth]),
                         From=str(classes[source]),To=str(classes[target]),Count=int(ev.sum()),ReferenceFromCount=den,
                         RowProportion=float(divide(ev.sum(),den)),CorrectToWrongCount=int((ev & rc & ~correct).sum()),
                         WrongToCorrectCount=int((ev & ~rc & correct).sum()),WrongWrongCount=int((ev & ~rc & ~correct).sum()),
                         TruthDenominatorRate=float(divide(ev.sum(),mask.sum()))))
    return out,raw


def direction_rows(arrays,row,entry,seed):
    out=[]; n=len(entry['TruthIndex']); g=len(np.unique(entry['GroupID']))
    for (level,source,target),v in arrays.items():
        lo,hi,valid=interval(v[1:])
        meta=dict(Dataset=row.Dataset,Task=row.Task,Model=row.Model,Seed=seed,Analysis='image_weighted',
            Level=level+1,Name=str(entry['LevelsName'][level]),Codec=str(entry['LevelsCodec'][level]),
            Setting=entry['LevelsSetting'][level],Truth='ALL',NImages=n,NGroups=g,SparseGroups=g<20,
            NPatients=len(np.unique(entry['PatientID'])),From=str(entry['ClassNames'][source]),To=str(entry['ClassNames'][target]),
            NSeeds=1 if np.isfinite(seed) else 3,BootstrapTotal=len(v)-1)
        for j,metric in enumerate(['Count','PopulationRate','RowConditionalRate','CorrectToWrongPopulationRate']):
            out.append(dict(meta,Metric=metric,Estimate=v[0,j],Lower=lo[j],Upper=hi[j],ValidBootstrap=int(valid[j])))
    return out


def compare_reference(root, result, source, keys, full):
    reference=pd.read_csv(root/'reference/tables'/source)
    if result.duplicated(keys).any():raise AssertionError('Duplicate result keys: '+source)
    z=result.merge(reference,on=keys,how='left',suffixes=('_new','_old'),validate='one_to_one',indicator=True)
    if not z._merge.eq('both').all():raise AssertionError('Unmatched reference keys: '+source)
    columns=['Estimate','Lower','Upper'] if full else ['Estimate']
    checks=[]
    for c in columns:
        a=z[c+'_new'].to_numpy(float);b=z[c+'_old'].to_numpy(float)
        if not np.array_equal(np.isnan(a),np.isnan(b)):raise AssertionError(source+': NaN pattern '+c)
        finite=np.isfinite(a)&np.isfinite(b)
        difference=float(np.max(np.abs(a[finite]-b[finite]),initial=0))
        if difference>1e-9:raise AssertionError(f'{source}: {c} differs by {difference:.9g}')
        checks.append(dict(Table=source,Column=c,Rows=len(z),MaxAbsoluteDifference=difference,Passed=True))
    return checks


def run_analysis(root:Path,out:Path,mode:str):
    registry=pd.read_csv(root/'data/score_registry.csv')
    B=2000 if mode=='full' else 100
    full=mode=='full'
    with np.load(root/'data/bootstrap_draws.npz',allow_pickle=False) as d:
        draws={k:d[k] for k in d.files}
    summary=[]; truth_rows=[]; directions=[]; raw_directions=[]
    focus={}; primary={}; checks=[]
    for (dataset,task,model),rgroup in registry.groupby(['Dataset','Task','Model'],sort=True):
        accum={}; daccum={}; templates={}
        for row in rgroup.sort_values('Seed').itertuples():
            entry=load_entry(root,row)
            gids=draws[dataset+'_GroupIDs'].astype(str); C=draws[dataset+'_Counts'][:B].astype(float)
            index={v:i for i,v in enumerate(gids)}
            gi=np.array([index[s] for s in entry['GroupID']])
            if set(entry['GroupID'])!=set(gids):raise AssertionError('Group set changed.')
            specs=weights_for(entry,full)
            # Identical weighting masks share a calculation, not a statistical draw.
            calculated={}
            for analysis,weight in specs.items():
                key=weight.tobytes()
                if key not in calculated:calculated[key]=endpoint_arrays(entry,gi,C,weight)
                v=calculated[key]
                summary.extend(rows_for(v,row,entry,analysis,'ALL',weight,row.Seed))
                accum.setdefault((analysis,'ALL'),[]).append(v)
                templates[analysis,'ALL']=(weight,row,entry)
            for label in entry['ClassNames']:
                weight=(entry['Truth']==label).astype(float)
                if not weight.any():continue
                v=endpoint_arrays(entry,gi,C,weight)
                truth_rows.extend(rows_for(v,row,entry,'image_weighted',str(label),weight,row.Seed))
                accum.setdefault(('image_weighted',str(label)),[]).append(v)
                templates['image_weighted',str(label)]=(weight,row,entry)
            da,raw=direction_arrays(entry,gi,C)
            directions.extend(direction_rows(da,row,entry,row.Seed))
            raw_directions.extend(dict(Dataset=dataset,Task=task,Model=model,Seed=row.Seed,**x) for x in raw)
            for key,v in da.items():daccum.setdefault(key,[]).append(v)
        for (analysis,truth),arrays in accum.items():
            if len(arrays)!=3:raise AssertionError('Seed mean requires exactly three fits.')
            v=np.mean(arrays,axis=0)
            weight,row,entry=templates[analysis,truth]
            rows=rows_for(v,row,entry,analysis,truth,weight,np.nan)
            (summary if truth=='ALL' else truth_rows).extend(rows)
            if analysis=='image_weighted':
                levels=np.flatnonzero((entry['LevelsCodec']=='reference')|
                    ((entry['LevelsCodec']=='jpeg')&np.isin(entry['LevelsSetting'],[20,5]))|
                    ((entry['LevelsCodec']=='jp2')&(entry['LevelsSetting']==80)))
                focus[dataset,task,model,truth] = (v[:,levels,:][:,:,[METRICS.index(m) for m in FOCUS_METRICS]],levels,entry)
                if truth=='ALL':primary[dataset,task,model]=(v[:,:, [0,2,12]],entry)
        dmean={key:np.mean(v,axis=0) for key,v in daccum.items()}
        directions.extend(direction_rows(dmean,row,entry,np.nan))
        print(f'{dataset} / {task} / {model}: 3 fits, {B} paired draws',flush=True)
    S=pd.DataFrame(summary); T=pd.DataFrame(truth_rows); D=pd.DataFrame(directions); R=pd.DataFrame(raw_directions)
    for table,name in [(S,'summary_ci.csv'),(T,'truth_specific_ci.csv'),(D,'direction_cluster_ci.csv'),(R,'directions.csv')]:
        table.to_csv(out/name,index=False,float_format='%.17g')
        keys=KEY+(['From','To'] if name=='direction_cluster_ci.csv' else [])
        if name!='directions.csv':checks+=compare_reference(root,table,name+'.gz',keys,full)
    contrasts=[]
    def add_contrast(dataset,task,model_a,model_b,truth_a,truth_b,a,b,levels,entry,kind):
        diff=a-b;lo,hi,valid=interval(diff[1:])
        for j,level in enumerate(levels):
            for k,metric in enumerate(FOCUS_METRICS):
                contrasts.append(dict(Dataset=dataset,Task=task,Kind=kind,ModelA=model_a,ModelB=model_b,
                    TruthA=truth_a,TruthB=truth_b,Level=int(level+1),Codec=str(entry['LevelsCodec'][level]),Setting=entry['LevelsSetting'][level],
                    Metric=metric,Estimate=diff[0,j,k],Lower=lo[j,k],Upper=hi[j,k],
                    EstimatePP=100*diff[0,j,k],LowerPP=100*lo[j,k],UpperPP=100*hi[j,k],ValidBootstrap=int(valid[j,k])))
    for ds,task in sorted({(k[0],k[1]) for k in focus}):
        models=sorted({k[2] for k in focus if k[:2]==(ds,task)})
        for a,b in combinations(models,2):
            va,levels,e=focus[ds,task,a,'ALL'];vb,lb,_=focus[ds,task,b,'ALL']
            if not np.array_equal(levels,lb):raise AssertionError('Contrast condition mismatch.')
            add_contrast(ds,task,a,b,'ALL','ALL',va,vb,levels,e,'architecture')
        for model in models:
            truths=sorted(k[3] for k in focus if k[:3]==(ds,task,model) and k[3]!='ALL')
            for a,b in combinations(truths,2):
                va,levels,e=focus[ds,task,model,a];vb,_,_=focus[ds,task,model,b]
                add_contrast(ds,task,model,model,a,b,va,vb,levels,e,'truth_stratum')
    pd.DataFrame(contrasts).to_csv(out/'paired_contrasts.csv',index=False,float_format='%.17g')
    pd.DataFrame(checks).to_csv(out/'reference_checks.csv',index=False)
    receipt=dict(State='passed',Mode=mode,Entries=48,Fits=24,BootstrapDraws=B,SummaryRows=len(S),
         TruthRows=len(T),DirectionCIRows=len(D),PointEstimatesVerified=True,
         ConfidenceIntervalsVerified=full,MaxReferenceDifference=max(c['MaxAbsoluteDifference'] for c in checks),
         NewInference=False,NewTraining=False,NewEncoding=False,
         Inference='Paired linked-group bootstrap conditional on the fixed fitted models; exploratory pointwise intervals.')
    (out/'analysis_validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return S,T,D,primary,draws

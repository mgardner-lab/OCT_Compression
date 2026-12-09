"""Cohort accounting and portable manuscript table exports."""
from pathlib import Path
import pandas as pd


def cohort_tables(root:Path,out:Path):
    counts=[]; strata=[]
    names={'octdl':'OCTDL','kermany':'Kermany_native4','olives':'OLIVES_replication'}
    biomarkers=['ir_hrf','partially_attached_vitreous_face','fully_attached_vitreous_face','drt_me','fluid_irf']
    for cohort,dataset in names.items():
        t=pd.read_csv(root/'data/partitions'/f'{cohort}.csv',dtype=str,keep_default_na=False)
        for split in ['train','val','test']:
            z=t[t.Split==split]
            counts.append(dict(Dataset=dataset,Split=split,NImages=len(z),NPatientIDs=z.PatientID.nunique(),
                               NLinkedGroups=z.GroupID.nunique(),NUniquePixels=z.PixelHash.nunique()))
            tasks=biomarkers if cohort=='olives' else ['seven_class' if cohort=='octdl' else 'native_four_class']
            for task in tasks:
                truth=z[task] if cohort=='olives' else z.Truth
                for label in sorted(truth.unique()):
                    selected=z[truth==label]
                    strata.append(dict(Dataset=dataset,Task=task,Split=split,Truth=label,NImages=len(selected),
                                       NPatientIDs=selected.PatientID.nunique(),NLinkedGroups=selected.GroupID.nunique()))
    table=pd.DataFrame(counts)
    table.to_csv(out/'table1_cohort_counts.csv',index=False)
    pd.DataFrame(strata).to_csv(out/'class_partition_counts.csv',index=False)
    lines=[r'\begin{tabular}{llrrr}',r'\toprule',
           r'Cohort & Partition & Scans & Patient IDs & Linked groups \\',r'\midrule']
    for row in table.itertuples():
        name={'OCTDL':'OCTDL','Kermany_native4':'Kermany','OLIVES_replication':'OLIVES'}[row.Dataset]
        lines.append(f'{name} & {row.Split} & {row.NImages:,} & {row.NPatientIDs:,} & {row.NLinkedGroups:,} '+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    (out/'table1_cohort_counts.tex').write_text('\n'.join(lines)+'\n')

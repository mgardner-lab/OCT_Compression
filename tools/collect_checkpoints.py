#!/usr/bin/env python3
"""Verify and arrange the 24 existing study checkpoints for MATLAB inference."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for cohort in ['octdl','kermany','olives']:
        parser.add_argument('--'+cohort+'-run',type=Path,required=True,
                            help='Completed study run containing model_seed folders.')
    parser.add_argument('--output',type=Path,help='Checkpoint root to create; required unless --check-only.')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    if not args.check_only and args.output is None:parser.error('--output is required for copying.')
    roots={'OCTDL':args.octdl_run,'Kermany_native4':args.kermany_run,'OLIVES_replication':args.olives_run}
    with (ROOT/'config/checkpoints.csv').open(newline='') as stream:rows=list(csv.DictReader(stream))
    sources=[]
    for row in rows:
        source=roots[row['Dataset']]/f"{row['Model']}_seed{row['Seed']}"/'model.mat'
        if not source.is_file():raise FileNotFoundError(source)
        if sha256(source)!=row['SHA256']:raise ValueError('Checkpoint hash differs: '+str(source))
        sources.append((source,row))
    if not args.check_only:
        output=args.output.resolve()
        for source,row in sources:
            destination=(output/row['RelativePath']).resolve()
            if not destination.is_relative_to(output):raise ValueError('Checkpoint path escapes output root.')
            if destination.exists():
                if sha256(destination)!=row['SHA256']:raise FileExistsError('Different checkpoint already exists: '+str(destination))
                continue
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,destination)
            if sha256(destination)!=row['SHA256']:raise OSError('Copied checkpoint failed verification.')
    print(f'Verified {len(sources)} published checkpoints.' if args.check_only else f'Verified and arranged {len(sources)} checkpoints.')


if __name__=='__main__':main()

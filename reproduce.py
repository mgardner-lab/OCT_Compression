#!/usr/bin/env python3
"""Reproduce the OCT compression analysis from released class scores."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


def verify_release():
    manifest=ROOT/'SHA256SUMS.csv'
    if not manifest.is_file():raise FileNotFoundError('Missing release manifest: SHA256SUMS.csv')
    checked=0
    with manifest.open(newline='') as stream:
        for row in csv.DictReader(stream):
            path=(ROOT/row['File']).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file():raise ValueError('Missing or invalid release path: '+row['File'])
            if sha256(path)!=row['SHA256']:raise ValueError('Release checksum mismatch: '+row['File'])
            checked+=1
    return checked


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['smoke','quick','full'],default='smoke')
    parser.add_argument('--output',type=Path,help='New output directory; defaults to results/<mode> in the package.')
    parser.add_argument('--no-figures',action='store_true',help='Skip the final full-run figure rendering.')
    parser.add_argument('--verify-only',action='store_true',help='Verify release file checksums and exit.')
    args=parser.parse_args()
    checked=verify_release()
    if args.verify_only:
        print(f'Verified {checked} release files.');return
    out=args.output.resolve() if args.output else ROOT/'results'/args.mode
    if out.exists():raise FileExistsError('Use a new output directory: '+str(out))
    out.mkdir(parents=True)
    start=time.monotonic()
    status=dict(State='running',Mode=args.mode,Python=platform.python_version(),
                VerifiedReleaseFiles=checked,NewTraining=False,NewInference=False,NewEncoding=False)
    status_file=out/'status.json'
    def save():status_file.write_text(json.dumps(status,indent=2)+'\n')
    save()
    try:
        if args.mode=='smoke':
            subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],check=True,cwd=out)
            status['Scope']='Numerical identities, data integrity, saved-result regressions, and portable entrypoints; no models run.'
        else:
            for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
                os.environ.setdefault(name,'1')
            sys.path.insert(0,str(ROOT/'python'))
            from octstudy.analysis import run_analysis
            from octstudy.codec import run_codec
            from octstudy.reporting import cohort_tables
            cohort_tables(ROOT,out)
            run_analysis(ROOT,out,args.mode)
            run_codec(ROOT,out,args.mode)
            if args.mode=='full' and not args.no_figures:
                from figures.reproduce_figures import reproduce_figures
                reproduce_figures(out/'figures',analysis_dir=out,dpi=300)
            status['Scope']='Saved-score recomputation; quick uses 100 draws and verifies points; full uses 2000 and verifies intervals.'
        status['State']='passed'
    except Exception as error:
        status['State']='failed';status['Error']=str(error);raise
    finally:
        status['ElapsedSeconds']=round(time.monotonic()-start,3);save()
    print('Completed:',out)


if __name__=='__main__':main()

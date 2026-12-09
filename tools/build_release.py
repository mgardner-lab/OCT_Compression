#!/usr/bin/env python3
"""Create and verify a code-and-saved-score release archive."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
EXCLUDE={'.git','.venv','__pycache__','results','checkpoints','.pytest_cache'}


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


def release_files():
    files=[]
    for path in sorted(ROOT.rglob('*')):
        relative=path.relative_to(ROOT)
        if set(relative.parts)&EXCLUDE:continue
        if relative.as_posix() in {'SHA256SUMS.csv','config/study_paths.json'}:continue
        if path.name=='.DS_Store' or path.suffix in {'.pyc','.asv'}:continue
        if path.is_symlink():raise ValueError('Release input is a symbolic link: '+str(relative))
        if path.is_file():files.append(path)
    return files


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='New ZIP path outside the package directory.')
    args=parser.parse_args();destination=args.output.resolve()
    if destination.is_relative_to(ROOT):raise ValueError('Write the archive outside the package.')
    if destination.exists():raise FileExistsError(destination)
    files=release_files()
    rows=[dict(File=p.relative_to(ROOT).as_posix(),Bytes=p.stat().st_size,SHA256=sha256(p)) for p in files]
    buffer=io.StringIO(newline='');writer=csv.DictWriter(buffer,fieldnames=['File','Bytes','SHA256'])
    writer.writeheader();writer.writerows(rows)
    (ROOT/'SHA256SUMS.csv').write_text(buffer.getvalue())
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in files+[ROOT/'SHA256SUMS.csv']:
            archive.write(path,ROOT.name+'/'+path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:raise OSError('Archive CRC check failed.')
        for row in rows:
            data=archive.read(ROOT.name+'/'+row['File'])
            if hashlib.sha256(data).hexdigest()!=row['SHA256']:raise OSError('Archive hash mismatch: '+row['File'])
    receipt=dict(State='verified',Archive=destination.name,ArchiveBytes=destination.stat().st_size,
        ArchiveSHA256=sha256(destination),Files=len(rows)+1,AllFileHashesChecked=True,CRCCheckPassed=True,
        SourceImagesIncluded=False,SelectedDerivedPanelsIncluded=True,ModelWeightsIncluded=False,
        UserConfigurationIncluded=False,ResultsDirectoriesIncluded=False)
    destination.with_suffix('.verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    destination.with_suffix('.zip.sha256').write_text(receipt['ArchiveSHA256']+'  '+destination.name+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()

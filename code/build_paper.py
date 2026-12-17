"""Reproduce canonical paper assets; optionally compile main.pdf with Tectonic.

python code/build_paper.py --archive reading-the-world-results.tar.gz --compile
Archive inputs are read in memory; numerical and plotting code is unchanged.
"""
import argparse
import builtins
import fnmatch
import glob
import io
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tarfile


def same_aggregate(left, right):
    """Compare aggregate records while allowing negligible platform roundoff.

    Printed TeX values are compared byte-for-byte separately. Full-precision
    JSON may differ at floating-point roundoff across NumPy/BLAS platforms.
    """
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(
            same_aggregate(value, right[key]) for key, value in left.items())
    if isinstance(left, list):
        return isinstance(right, list) and len(left) == len(right) and all(
            same_aggregate(a, b) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return (math.isnan(left) and math.isnan(right)) or math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-9)
    return left == right


def run_generator(root, archive):
    files = {}
    if archive:
        with tarfile.open(archive, 'r|gz') as source:
            for member in source:
                if member.isfile():
                    name=member.name.replace('\\','/').removeprefix('./')
                    if name.startswith('/') or '..' in name.split('/'): raise ValueError('Unsafe archive path')
                    files[name]=source.extractfile(member).read()
    directories={p.rsplit('/',1)[0] for p in files if '/' in p}
    for name in list(directories):
        parts=name.split('/')
        directories.update('/'.join(parts[:i]) for i in range(1,len(parts)))
    old_open,old_glob,old_exists,old_isdir=builtins.open,glob.glob,os.path.exists,os.path.isdir
    def canonical(path):
        if not isinstance(path,(str,os.PathLike)): return None
        path=os.fspath(path).replace('\\','/').removeprefix('./').rstrip('/')
        return path if path.startswith(('results/','data/','assets/')) else None
    def cached_open(path, mode='r', *args, **kwargs):
        name=canonical(path)
        if name in files and 'r' in mode and not any(c in mode for c in '+wa'):
            stream=io.BytesIO(files[name])
            return stream if 'b' in mode else io.TextIOWrapper(stream,encoding=kwargs.get('encoding') or 'utf-8')
        return old_open(path,mode,*args,**kwargs)
    glob_cache={}
    def cached_glob(pattern,*args,**kwargs):
        name=canonical(pattern)
        if name:
            if name not in glob_cache:
                glob_cache[name]=sorted(set(old_glob(pattern,*args,**kwargs)) | {p for p in files if p.count('/')==name.count('/') and fnmatch.fnmatchcase(p,name)})
            return list(glob_cache[name])
        return old_glob(pattern,*args,**kwargs)
    def cached_exists(path):
        name=canonical(path)
        return name in files or name in directories or old_exists(path)
    def cached_isdir(path):
        name=canonical(path)
        return name in directories or old_isdir(path)
    builtins.open,glob.glob,os.path.exists,os.path.isdir=cached_open,cached_glob,cached_exists,cached_isdir
    try:runpy.run_path(str(root/'code/paper_v4.py'),run_name='__main__')
    finally:builtins.open,glob.glob,os.path.exists,os.path.isdir=old_open,old_glob,old_exists,old_isdir
    return len(files)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,help='Downloaded results-v6 archive; otherwise use unpacked results/')
    parser.add_argument('--compile',action='store_true')
    parser.add_argument('--tectonic',default='tectonic')
    parser.add_argument('--check',action='store_true',help='Compare generated TeX outputs without replacing canonical files')
    args=parser.parse_args()
    archive=args.archive.resolve() if args.archive else None
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    count=run_generator(root,archive)
    generated=root/'paper_v4'
    sources=list((generated/'tables').glob('*.tex'))+[generated/'numbers.tex']
    for source in sources:
        target=root/source.relative_to(generated)
        if args.check:
            if not target.exists() or source.read_bytes()!=target.read_bytes():raise SystemExit(f'Different generated output: {target}')
        else:
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    if args.check:
        for name in ['all.json', 'compute_summary.json']:
            if not same_aggregate(json.loads((generated/name).read_text()),
                                  json.loads((root/'results'/name).read_text())):
                raise SystemExit(f'Different aggregate output: results/{name}')
    if not args.check:
        for source in (generated/'figures').glob('*.pdf'):shutil.copyfile(source,root/'figures'/source.name)
        shutil.copyfile(generated/'compute_summary.json',root/'results/compute_summary.json')
        shutil.copyfile(generated/'all.json',root/'results/all.json')
        try:
            import pymupdf
            for source in (root/'figures').glob('*.pdf'):
                document=pymupdf.open(source)
                document[0].get_pixmap(dpi=180).save(root/'docs/media'/(source.stem+'.png'))
                document.close()
        except ImportError:print('Install pymupdf to refresh README preview PNGs.')
    if args.compile:
        destination=root/'build/tex';destination.mkdir(parents=True,exist_ok=True)
        subprocess.run([args.tectonic,'--keep-logs','--outdir',str(destination),'main.tex'],check=True)
        shutil.copyfile(destination/'main.pdf',root/'main.pdf')
    print(json.dumps({'archive_files':count,'verified_tex_outputs':len(sources),'check_only':args.check,'compiled':args.compile}))


if __name__=='__main__':main()

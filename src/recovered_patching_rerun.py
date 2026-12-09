"""Explicit result/cache paths for R4 reruns; scientific runner remains unchanged."""
import argparse,json
from pathlib import Path
from threadpoolctl import threadpool_limits
from . import run_recovered_patching as experiment


def run(stage,results,cache_dir,secondary=False,batch_size=64,dry_run=False):
    results,cache_dir=Path(results),Path(cache_dir)
    context=dict(results=str(results),cache_dir=str(cache_dir),runner_sha256=experiment.sha(experiment.__file__),
                 secondary_classmean=secondary,batch_size=batch_size)
    path=results/'reproduction_paths.json'
    if path.exists() and json.loads(path.read_text())!=context:raise ValueError('Rerun result/cache configuration changed')
    if (results/'complete.json').exists():raise FileExistsError('Completed results are read-only; choose a new directory')
    if dry_run:return context
    results.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(context,indent=2)+'\n')
    old=experiment.CACHE
    try:
        experiment.CACHE=cache_dir
        with threadpool_limits(limits=4):experiment.run(stage,results,batch_size,secondary)
    finally:experiment.CACHE=old
    return context


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['pilot','full'],required=True)
    p.add_argument('--results',type=Path,required=True);p.add_argument('--cache-dir',type=Path,required=True)
    p.add_argument('--secondary-classmean',action='store_true');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();print(run(a.stage,a.results,a.cache_dir,a.secondary_classmean,a.batch_size,a.dry_run))
if __name__=='__main__':main()

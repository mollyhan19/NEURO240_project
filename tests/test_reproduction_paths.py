"""Safety and path isolation; no model inference or cache generation."""
import json,shutil
from pathlib import Path
import pytest
from src import h1_original_cache_check as h1
from src import recovered_patching_rerun as rerun
from src.validate_recovered_patching import audit
from src.recovered_patching_figures import render


def test_h1_never_overwrites_existing_directory(tmp_path):
    p=tmp_path/'original';p.mkdir();(p/'summary.json').write_text('preserved')
    with pytest.raises(FileExistsError):h1.reserve_output(p)
    assert (p/'summary.json').read_text()=='preserved'


def test_h1_failure_is_nonzero(monkeypatch,tmp_path):
    monkeypatch.setattr(h1,'run',lambda *a:dict(mean_direction_failures=1,auc_failures=0))
    assert h1.main(['--output',str(tmp_path/'fresh')])==1
    monkeypatch.setattr(h1,'run',lambda *a:dict(mean_direction_failures=0,auc_failures=0))
    assert h1.main(['--output',str(tmp_path/'fresh')])==0


def test_rerun_paths_passed_and_global_restored(monkeypatch,tmp_path):
    previous=rerun.experiment.CACHE;seen=[]
    monkeypatch.setattr(rerun.experiment,'run',lambda stage,out,size,secondary:seen.append((out,rerun.experiment.CACHE)))
    out=tmp_path/'new';cache=tmp_path/'cache'
    rerun.run('pilot',out,cache)
    assert seen==[(out,cache)] and rerun.experiment.CACHE==previous
    assert json.loads((out/'reproduction_paths.json').read_text())['cache_dir']==str(cache)
    with pytest.raises(ValueError):rerun.run('full',out,tmp_path/'wrong')


def test_validator_never_falls_back_to_canonical_results(tmp_path):
    with pytest.raises(FileNotFoundError):audit(tmp_path/'missing')


def test_validator_honors_explicit_cache(tmp_path):
    out=tmp_path/'copy';out.mkdir()
    for f in ['complete.json','pilot_complete.json']:shutil.copyfile(Path('results/mechanism/recovered_patching')/f,out/f)
    with pytest.raises(FileNotFoundError) as e:audit(out,tmp_path/'absent-cache')
    assert 'absent-cache' in str(e.value)


def test_plot_reads_requested_results_and_protects_figures(tmp_path):
    out=tmp_path/'results';out.mkdir()
    for f in ['summary.csv','recovered_probe_metrics.csv','baseline_scores.csv']:
        shutil.copyfile(Path('results/mechanism/recovered_patching')/f,out/f)
    target=tmp_path/'figures';render(out,target)
    m=json.loads((target/'manifest.json').read_text())
    assert str(out/'summary.csv') in m['inputs']
    assert not (out/'figure_manifest.json').exists()
    with pytest.raises(FileExistsError):render(out,target)

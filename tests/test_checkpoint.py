import json
import inspect
from zipfile import ZipFile
from pathlib import Path
import numpy as np
import pytest
import torch
from src.train import atomic_save, file_sha256, validate_resume_source


def test_checkpoint_roundtrip(tmp_path):
    path = tmp_path / 'latest.pt'
    state = {'replay': np.arange(256, dtype=np.uint8), 'weights': torch.arange(4),
             'rng': np.random.default_rng(3).bit_generator.state}
    atomic_save(path, state)
    # This trusted, local test fixture includes a NumPy replay array.
    with ZipFile(path) as archive:
        data = next(n for n in archive.namelist() if n.endswith('/data.pkl'))
        assert archive.read(data).startswith(b'\x80\x04')
    opts={'weights_only':False} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    restored = torch.load(str(path), map_location='cpu',**opts)
    assert np.array_equal(state['replay'], restored['replay'])
    assert torch.equal(state['weights'], restored['weights'])
    assert state['rng'] == restored['rng']
    assert not path.with_suffix('.tmp').exists()


@pytest.mark.parametrize('slot', [0, 7])
def test_dqn_dev_best_last_roundtrip(tmp_path, monkeypatch, slot):
    """Exercise the same checkpoint path as the first Gate 2B evaluation."""
    from src import experiment
    from src.dqn import model_hash
    from src.dqn_v2 import Dueling
    from src.multi_2b import configurations

    cfg = list(configurations())[slot]
    monkeypatch.setattr(experiment, 'RUNS', tmp_path)
    job = experiment.Run(cfg)
    model = Dueling(cfg['stack_size'], len(cfg['actions']), cfg.get('sigma_init'))
    job.initial = model_hash(model)
    observed = []

    def evaluate(net, label, n, seed):
        observed.append((label, model_hash(net)))
        return dict(wins=1, raw=100.)

    monkeypatch.setattr(job, 'evaluate', evaluate)
    try:
        # The second evaluation ties the first. The first policy must remain best.
        for i in (1, 2):
            with torch.no_grad():
                model.value.bias.add_(1)
            job.step = i * cfg['eval_every']
            job.updates = (job.step - cfg['learning_starts']) // cfg['train_every']
            job.dev(model, None)
        job.complete(model, dict(decisions_per_second=1.))
        first, second = observed[0][1], observed[1][1]
        assert first != second
        assert observed[2:] == [('best', first), ('last', second)]
        # Explicitly exercise restricted loading even on versions where it is opt-in.
        opts = {'weights_only': True} if 'weights_only' in inspect.signature(torch.load).parameters else {}
        for name, expected in [('best', first), ('last', second), ('policy_000200000', first)]:
            ckpt = torch.load(str(job.path / (name + '.pt')), map_location='cpu', **opts)
            assert ckpt['model_hash'] == expected and ckpt['config'] == cfg
    finally:
        job.close()


def test_failed_save_preserves_last_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'latest.pt'
    atomic_save(path, {'step': 12})
    before = path.read_bytes()
    def fail(obj, target, **kwargs):
        Path(target).write_bytes(b'incomplete')
        raise OSError('simulated write failure')
    monkeypatch.setattr(torch, 'save', fail)
    with pytest.raises(OSError):
        atomic_save(path, {'step': 13})
    assert path.read_bytes() == before


def migration_fixture(tmp_path):
    checkpoint = tmp_path / 'old.pt'
    checkpoint.write_bytes(b'original checkpoint')
    old = {'src/train.py': 'old', 'src/dqn.py': 'unchanged'}
    new = {'src/train.py': 'fixed', 'src/dqn.py': 'unchanged'}
    manifest = tmp_path / 'migration.json'
    record = {'kind': 'checkpoint_serialization_v1', 'from_source_sha256': old,
              'to_source_sha256': new, 'checkpoint_sha256': file_sha256(checkpoint)}
    manifest.write_text(json.dumps(record))
    return checkpoint, old, new, manifest, record


def test_source_check_requires_exact_migration(tmp_path):
    checkpoint, old, new, manifest, record = migration_fixture(tmp_path)
    with pytest.raises(ValueError, match='source differs'):
        validate_resume_source(old, new, checkpoint)
    approved = validate_resume_source(old, new, checkpoint, manifest)
    assert approved['from_source_sha256'] == old
    assert approved['to_source_sha256'] == new
    assert validate_resume_source(new, new, checkpoint) is None


@pytest.mark.parametrize('field', ['kind', 'from_source_sha256', 'to_source_sha256', 'checkpoint_sha256'])
def test_migration_rejects_mismatches(tmp_path, field):
    checkpoint, old, new, manifest, record = migration_fixture(tmp_path)
    record[field] = 'mismatch'
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='does not match'):
        validate_resume_source(old, new, checkpoint, manifest)


def test_migration_rejects_changed_checkpoint(tmp_path):
    checkpoint, old, new, manifest, record = migration_fixture(tmp_path)
    checkpoint.write_bytes(b'different checkpoint')
    with pytest.raises(ValueError, match='does not match'):
        validate_resume_source(old, new, checkpoint, manifest)

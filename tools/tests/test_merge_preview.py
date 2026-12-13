import sys
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '_internal/DeepFaceLab'))
from mainscripts.Merger import select_preview_frames, validate_preview_output_paths
from mainscripts import Merger


def test_preview_selects_explicit_window_without_silent_clamping():
    paths = [f'{index:05}.png' for index in range(1, 31)]
    assert select_preview_frames(paths, 3, 2) == ['00003.png', '00004.png']
    assert len(select_preview_frames(paths, 1, 20)) == 20
    for start, count in [(0, 2), (True, 2), (1, 21), (1, 0), (29, 3), (1, 2.0)]:
        with pytest.raises(ValueError):
            select_preview_frames(paths, start, count)
    with pytest.raises(ValueError, match='same output'):
        select_preview_frames(['A.jpg', 'a.png'], 1, 2)


def test_preview_output_guard_rejects_formal_merge_and_other_workspace_before_creation(tmp_path):
    source = tmp_path / 'project' / 'data_dst'
    source.mkdir(parents=True)
    preview = source.parent / '.webui' / 'merge-previews' / 'preview-test-id'
    assert validate_preview_output_paths(source, preview / 'merged', preview / 'merged_mask') == preview
    assert not preview.exists()
    for merged, mask in [
        (source / 'merged', source / 'merged_mask'),
        (preview / 'merged', source / 'merged_mask'),
        (tmp_path / 'other' / '.webui' / 'merge-previews' / 'preview-test-id' / 'merged', preview / 'merged_mask'),
    ]:
        with pytest.raises(ValueError):
            validate_preview_output_paths(source, merged, mask)
    assert not (source / 'merged').exists()


def test_preview_never_reuses_a_populated_output_directory(tmp_path):
    source = tmp_path / 'data_dst'
    source.mkdir()
    preview = tmp_path / '.webui' / 'merge-previews' / 'preview-existing'
    (preview / 'merged').mkdir(parents=True)
    kept = preview / 'merged' / 'keep.png'
    kept.write_bytes(b'existing result')
    with pytest.raises(ValueError, match='unused'):
        validate_preview_output_paths(source, preview / 'merged', preview / 'merged_mask')
    assert kept.read_bytes() == b'existing result'


@pytest.mark.parametrize('family,count', [('ME', 1), ('TAE', 1), ('TAE', 20)])
def test_preview_pipeline_binds_loaded_model_and_uses_only_private_outputs(tmp_path, monkeypatch, family, count):
    # Exercise real frame selection, audit and postflight with a stand-in predictor and worker.
    import cv2
    import numpy as np
    def png(level):
        return cv2.imencode('.png', np.full((64, 64, 3), level, np.uint8))[1].tobytes()
    from tae.vae import WEIGHTS_SHA256
    source = tmp_path / 'data_dst'
    aligned = source / 'aligned'
    aligned.mkdir(parents=True)
    formal = source / 'merged'
    formal.mkdir()
    (formal / 'keep.png').write_bytes(b'formal')
    directory = tmp_path / 'model' / 'fixture'
    directory.mkdir(parents=True)
    checkpoint = directory / (family.lower() + '.pt')
    checkpoint.write_bytes(b'checkpoint')
    for i in range(21):
        (source / f'{i:03d}.png').write_bytes(png(i))
    (aligned / 'face.jpg').write_bytes(b'face')
    preview = tmp_path / '.webui' / 'merge-previews' / 'isolated-fixture'
    config = SimpleNamespace(type=Merger.MergerConfig.TYPE_MASKED, get_config=lambda: {'mode': 'overlay'})
    engine = SimpleNamespace(vae_sha256=WEIGHTS_SHA256, vae_contract={'weights_sha256': WEIGHTS_SHA256})
    model = SimpleNamespace(name='fixture', directory=directory, engine=engine, get_iter=lambda: 42,
                            get_MergerConfig=lambda: (None, (256, 256, 3), config), finalize=lambda: None)

    def select(selected):
        assert selected == family
        return lambda **kwargs: model

    class Worker:
        Frame = Merger.InteractiveMergerSubprocessor.Frame

        def __init__(self, **args):
            self.args = args

        def run(self):
            assert self.args['merger_session_filepath'] == preview / 'merger_session.dat'
            for frame in self.args['frames']:
                name = frame.frame_info.filepath.name
                (self.args['output_path'] / name).write_bytes(png(80))
                (self.args['output_mask_path'] / name).write_bytes(png(255))

    monkeypatch.setitem(sys.modules, 'models', SimpleNamespace(import_model=select))
    monkeypatch.setattr(Merger, 'InteractiveMergerSubprocessor', Worker)
    monkeypatch.setattr(Merger, 'MPFunc', lambda *args: None)
    monkeypatch.setattr(Merger, 'MPClassFuncOnDemand', lambda *args, **kwargs: None)
    monkeypatch.setattr(Merger.nn, 'getCurrentDeviceConfig', lambda: SimpleNamespace(devices=[]))
    monkeypatch.setattr(Merger.samplelib.PackedFaceset, 'load', lambda path: None)
    face = SimpleNamespace(has_data=lambda: True, get_source_filename=lambda: '001.png',
                           get_source_landmarks=lambda: [[0, 0]] * 68)
    monkeypatch.setattr(Merger.DFLIMG, 'load', lambda path: face)
    monkeypatch.setenv('DFL_WEB_MERGE_CONFIG', '{"mode":"overlay","workers":1}')
    Merger.main(model_class_name=family, saved_models_path=directory.parent, force_model_name='fixture',
                input_path=source, aligned_path=aligned, output_path=preview / 'merged',
                output_mask_path=preview / 'merged_mask', cpu_only=True,
                preview_frame_start=2, preview_frame_count=count)
    audit = json.loads((preview / 'merged' / 'merge.audit.json').read_text(encoding='utf-8'))
    assert audit['status'] == 'complete' and len(audit['frames']) == count
    assert [frame['file'] for frame in audit['frames']] == [f'{i:03d}.png' for i in range(1, count + 1)]
    assert audit['frames'][0]['alignments'][0]['sha256'] == sha256(b'face').hexdigest()
    assert audit['frames'][0]['sourceSha256'] == sha256(png(1)).hexdigest()
    assert audit['frames'][0]['outputMaskSha256'] == sha256(png(255)).hexdigest()
    assert audit['frames'][0]['outputSha256'] == sha256(png(80)).hexdigest()
    assert audit['temporalChange']['pairs'] == count - 1
    if count == 1:
        assert audit['temporalChange']['mergedMae'] is None
    else:
        assert audit['temporalChange']['mergedMae'] == 0
        assert audit['temporalChange']['sourceMae'] == pytest.approx(1 / 255)
    receipt = audit['preview']
    assert receipt['modelClass'] == family and receipt['checkpoint'] == checkpoint.name
    assert receipt['checkpointIteration'] == 42 and receipt['modelSha256'] == sha256(b'checkpoint').hexdigest()
    assert receipt['alignedInventorySha256'] == sha256(b'face.jpg').hexdigest()
    assert receipt.get('vaeSha256') == (WEIGHTS_SHA256 if family == 'TAE' else None)
    assert (formal / 'keep.png').read_bytes() == b'formal'
    assert list(formal.iterdir()) == [formal / 'keep.png']
    assert not (source / 'merged_mask').exists()


def test_preview_rejects_changed_encoder_and_checkpoint(tmp_path):
    checkpoint = tmp_path / 'tae.pt'
    checkpoint.write_bytes(b'checkpoint')
    model = SimpleNamespace(name='fixture', directory=tmp_path, get_iter=lambda: 1,
                            engine=SimpleNamespace(vae_sha256='0' * 64, vae_contract={}))
    with pytest.raises(ValueError, match='encoder'):
        Merger.preview_model_binding(model, 'TAE')
    before = Merger._preview_checkpoint_identity(checkpoint)
    checkpoint.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        Merger.preview_model_binding(model, 'TAE', before)

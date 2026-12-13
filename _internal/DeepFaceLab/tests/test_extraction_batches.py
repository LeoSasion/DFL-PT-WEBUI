"""Exercise the batch path on CPU, without launching workers or loading weights."""

from collections import deque
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch

from facelib import DetectorCandidates, LandmarkCandidates
from mainscripts import Extractor

Worker = Extractor.ExtractSubprocessor
BOX = (4, 8, 44, 56)


def frame(tmp_path, value, width=160):
    path = tmp_path / f"{value}.png"
    path.write_bytes(cv2.imencode(".png", np.full((128, width, 3), value, np.uint8))[1].tobytes())
    return Worker.Data(path)


@pytest.fixture
def cli(monkeypatch):
    # Bypass Subprocessor.Cli.__init__, which would spawn an actual process.
    worker = object.__new__(Worker.Cli)
    worker.type, worker.batch_enabled = "all", True
    worker.cached_image, worker.source_map = (None, None), {}
    worker.image_size, worker.jpeg_quality, worker.max_faces_from_image = 512, 100, 2
    worker.output_debug_path = worker.final_output_path = None
    worker.face_type, worker.landmark_model = Extractor.FaceType.WHOLE_FACE, "tufa"
    worker.log_info = Mock()
    worker.rects_extractor = Mock()
    worker.rects_extractor.extract.return_value = [BOX]
    worker.landmarks_extractor = worker.tufa_extractor = Mock(identity={})
    worker.tufa_extractor.extract.side_effect = lambda image, boxes, *a, **kw: [
        np.zeros((68, 2), np.float32) for _ in boxes]
    worker.tufa_extractor.audit.side_effect = lambda image, boxes: list(boxes)
    monkeypatch.setattr(Worker.Cli, "final_stage", Mock(side_effect=lambda data, **kw: data))
    return worker


def test_small_cards_and_explicit_opt_out_use_single_frames(monkeypatch):
    monkeypatch.delenv("DFL_EXTRACT_BATCH_SIZE", raising=False)
    assert Extractor._extract_batch_size(6) == 1
    assert Extractor._extract_batch_size(8) == 2
    assert Extractor._extract_batch_size(24) == 4
    for value in ("", "auto", " AUTO "):
        monkeypatch.setenv("DFL_EXTRACT_BATCH_SIZE", value)
        assert Extractor._extract_batch_size(24) == 4
    monkeypatch.setenv("DFL_EXTRACT_BATCH_SIZE", "bad-value")
    assert Extractor._extract_batch_size(24) == 1
    monkeypatch.setenv("DFL_EXTRACT_BATCH_SIZE", "1")
    assert Extractor._extract_batch_size(24) == 1


def test_retry_preserves_queue_order_and_progress_in_frames(monkeypatch):
    host = object.__new__(Worker)
    host.type, host.landmark_model = "all", "tufa"
    host.input_data, host.result = deque(range(4)), []
    progress = []
    monkeypatch.setattr(Extractor.io, "progress_bar_inc", progress.append)
    options = {"batch_size": 3}
    batch = host.get_data(options)
    host.on_data_return(options, batch)
    assert host.get_data(options) == batch == [0, 1, 2]
    host.on_result(options, batch, batch)
    tail = host.get_data(options)
    assert tail == 3
    host.on_result(options, tail, tail)
    assert host.get_data(options) is None
    assert host.get_result() == [0, 1, 2, 3]
    assert progress == [3, 1]


def test_upright_pairs_and_digests_survive_face_chunk_boundaries(cli, tmp_path):
    items = [frame(tmp_path, 10), frame(tmp_path, 20)]
    second = (7, 5, 20, 40)
    cli.rects_extractor.extract_batch.return_value = [[BOX], [BOX, second, (1, 2, 3, 4)]]
    pairs = cli.tufa_extractor.extract_and_audit_batch
    pairs.side_effect = lambda faces: [(int(image[0, 0, 0]) + box[0], box) for image, box in faces]
    results = cli.process_data(items)
    assert [len(call.args[0]) for call in pairs.call_args_list] == [2, 1]
    assert [item.landmarks for item in results] == [[14], [24, 27]]
    assert [item.native_landmarks98 for item in results] == [[BOX], [BOX, second]]
    for item in results:
        assert item.landmark_provenance["processedSourceSha256"] == sha256(item.filepath.read_bytes()).hexdigest()
    cli.tufa_extractor.audit.assert_not_called()
    cli.rects_extractor.extract.assert_not_called()


def test_missing_tufa_result_fails_before_any_frame_is_published(cli, tmp_path):
    cli.rects_extractor.extract_batch.return_value = [[BOX], [BOX]]
    cli.tufa_extractor.extract_and_audit_batch.return_value = [(1, BOX)]
    with pytest.raises(ValueError, match="Missing TUFA"):
        cli.process_data([frame(tmp_path, 1), frame(tmp_path, 2)])
    cli.final_stage.assert_not_called()
    cli.rects_extractor.extract.assert_not_called()


def test_empty_batch_detection_skips_duplicate_upright_and_audits_original_canvas(cli, tmp_path):
    cli.rects_extractor.extract_batch.return_value = [[], []]
    cli.rects_extractor.extract.side_effect = [[BOX], [], [], []]
    found, missed = cli.process_data([frame(tmp_path, 1), frame(tmp_path, 2)])
    assert found.rects_rotation == 90 and found.rects == [(8, 124, 56, 84)]
    assert missed.rects == []
    assert [c.args[0].shape[:2] for c in cli.rects_extractor.extract.call_args_list] == [
        (160, 128), (160, 128), (160, 128), (128, 160)]
    assert cli.tufa_extractor.audit.call_args_list[0].args[0].shape[:2] == (128, 160)
    assert found.native_landmarks98 == found.rects


def test_mixed_sizes_use_scalar_without_disabling_future_batches(cli, tmp_path):
    results = cli.process_data([frame(tmp_path, 1), frame(tmp_path, 2, 192)])
    cli.rects_extractor.extract_batch.assert_not_called()
    assert [r.landmark_provenance["processedCanvasWH"] for r in results] == [[160, 128], [192, 128]]
    assert cli.batch_enabled


def test_oom_retries_once_before_publication_and_stays_scalar(cli, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    cli.rects_extractor.extract_batch.return_value = [[BOX], [BOX]]
    cli.tufa_extractor.extract_and_audit_batch.side_effect = torch.cuda.OutOfMemoryError("synthetic")
    for i in (0, 2):
        cli.process_data([frame(tmp_path, i), frame(tmp_path, i + 1)])
    cli.rects_extractor.extract_batch.assert_called_once()
    assert cli.rects_extractor.extract.call_count == 4
    assert [c.kwargs["data"].filepath.stem for c in cli.final_stage.call_args_list] == ["0", "1", "2", "3"]


def test_detector_orders_by_area_and_rejects_missing_results():
    adapter = DetectorCandidates._local_module("vision_detectors").FaceDetector
    detector = object.__new__(adapter)
    detector.device, detector.identity, detector.model = "cpu", {}, Mock()
    detector.settings = {"imageSize": 960, "confidence": .25, "nmsIou": .5}
    candidate = object.__new__(DetectorCandidates.CandidateDetector)
    candidate.detector = detector
    images = [np.zeros((128, 160, 3), np.uint8) for _ in range(2)]
    small = (5, 5, 15, 15)
    rows = torch.tensor([[*small, .99, 0], [*BOX, .55, 0]])
    result = SimpleNamespace(orig_shape=(128, 160), boxes=SimpleNamespace(data=rows))
    detector.model.predict.return_value = [result, result]
    assert candidate.extract_batch(images) == [[BOX, small], [BOX, small]]
    assert len(detector.model.predict.call_args.kwargs["source"]) == 2
    detector.model.predict.return_value = [result]
    with pytest.raises(ValueError, match="result count"):
        candidate.extract_batch(images)


def test_tufa_shares_encoder_but_keeps_native_queries_and_geometry_separate():
    predictor = LandmarkCandidates.local_module("vision_landmarks").LandmarkPredictor
    model = Mock()
    model.Encoder.return_value = (object(), object())
    model.query_gen.side_effect = lambda prompt: prompt
    model.Decoder.side_effect = lambda features, position, query: query[:, None]
    model.Linear.side_effect = lambda x: x
    align, audit = object.__new__(predictor), object.__new__(predictor)
    for engine, count, offset in [(align, 68, .75), (audit, 98, .625)]:
        engine.model, engine.model_id, engine.device = model, f"tufa{count}", "cpu"
        engine.count, engine.identity, engine.preprocessing = count, {}, "synthetic"
        engine.prompt = torch.full((1, count, 2), offset)

    def crop(image, box, to_tensor):
        return to_tensor(image)[None], np.array([[1., 0., box[0]], [0., 1., box[1]]])

    align.geometry = SimpleNamespace(crop_img=crop)
    image = np.zeros((64, 64, 3), np.uint8)
    faces = [(image, BOX), (image, (12, 16, 24, 32))]
    results = align.predict_tufa_pairs(faces, audit)
    model.Encoder.assert_called_once()
    assert model.Encoder.call_args.args[0].shape == (2, 3, 64, 64)
    assert [call.args[2].shape for call in model.Decoder.call_args_list] == [(2, 68, 2), (2, 98, 2)]
    assert len(results) == len(faces)
    for (_, box), (points, record) in zip(faces, results):
        np.testing.assert_array_equal(points, np.full((68, 2), 128.) - box[:2])
        np.testing.assert_array_equal(record["points_original"], np.full((98, 2), 64.) - box[:2])
        assert record["model_id"] == "tufa98" and record["box_xyxy"] == list(box)

import sys
from pathlib import Path
import tempfile
from threading import Event, enumerate as active_threads
import unittest
from unittest.mock import Mock, patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import role_grouping as roles
from role_grouping import cluster_embeddings, group_directory


class RoleGroupingContract(unittest.TestCase):
    def test_cpu_fallback_without_reservation_or_headroom(self):
        torch = Mock()
        permit = {"allowCuda": True}
        self.assertFalse(roles._can_accelerate(torch, {}, 2000))
        self.assertFalse(roles._can_accelerate(torch, permit, 127))
        torch.cuda.is_available.assert_not_called()
        torch.cuda.is_available.return_value = False
        self.assertFalse(roles._can_accelerate(torch, permit, 2000))
        torch.cuda.is_available.return_value = True
        torch.cuda.mem_get_info.return_value = (roles.MIN_CUDA_FREE - 1, 2**34)
        self.assertFalse(roles._can_accelerate(torch, permit, 2000))
        torch.cuda.mem_get_info.return_value = (roles.MIN_CUDA_FREE, 2**34)
        self.assertTrue(roles._can_accelerate(torch, permit, 2000))
        torch.cuda.mem_get_info.side_effect = RuntimeError('driver unavailable')
        self.assertFalse(roles._can_accelerate(torch, permit, 2000))

    def test_accelerator_failure_restarts_entire_window(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / 'model.onnx'
            model.write_bytes(b'fixture')
            window = dict(names=[f'{i}.jpg' for i in range(128)], total=128, allowCuda=True)
            calls = []

            def analyze(paths, model, loader, progress, threshold, reuse_bytes, result, device):
                calls.append((device, len(paths)))
                if device == 'cuda':
                    result['analyzedCount'] = 64
                    raise roles._CudaUnavailable()
                self.assertEqual(result['analyzedCount'], 0)
                return 'retried'

            with patch.object(roles, 'MODEL_SHA256', roles.hashlib.sha256(b'fixture').hexdigest()), \
                    patch.object(roles, '_can_accelerate', return_value=True), \
                    patch.object(roles, '_analyze', side_effect=analyze):
                self.assertEqual(group_directory(root, model, None, Mock(), window=window), 'retried')
            self.assertEqual(calls, [('cuda', 128), ('cpu', 128)])

    def test_same_person_and_unrelated_person(self):
        self.assertEqual(cluster_embeddings([[1, 0], [9, 1], [0, 1]],
                                            ["a", "b", "c"]), [[0, 1], [2]])

    def test_prefetch_preserves_window_order_invalid_rows_and_partial_batch(self):
        import cv2
        import vision_identity

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "fixture.onnx"
            model.write_bytes(b"fixture")
            names = [f"{i}.png" for i in reversed(range(21))]
            digest = roles.hashlib.sha256()
            expected = []
            for i, name in enumerate(names):
                if i in (4, 20):
                    raw = b"broken"
                else:
                    color = [i + 1, 25, 51]
                    raw = cv2.imencode(".png", np.full((112, 112, 3), color, np.uint8))[1].tobytes()
                    expected.append(color[::-1])
                (root / name).write_bytes(raw)
                digest.update(roles.hashlib.sha256(raw).digest())

            second_ready = Event()
            prediction_started, prefetch = Event(), Event()
            loaded = []
            batches = []

            def align(image, name):
                if name == names[0]:
                    self.assertTrue(second_ready.wait(3))
                elif name == names[1]:
                    second_ready.set()
                elif name == names[12]:
                    self.assertTrue(prediction_started.wait(3))
                    prefetch.set()
                return image

            def load(path, *, data):
                self.assertTrue(data)
                loaded.append(path.name)
                return Mock(get_landmarks=lambda: path.name, get_source_filename=lambda: path.name,
                            get_source_rect=lambda: None)

            def predict(batch):
                # Producers can read ahead while the current batch is in flight.
                if not batches:
                    prediction_started.set()
                    self.assertTrue(prefetch.wait(3))
                    self.assertLessEqual(len(loaded), 9 + 8)
                batches.append(batch[:, :, 0, 0].tolist())
                return batch[:, :, 0, 0]

            progress = Mock()
            with patch.object(roles, "MODEL_SHA256", roles.hashlib.sha256(b"fixture").hexdigest()), \
                    patch.object(roles, "aligned_face_input", align), \
                    patch.object(vision_identity, "SFaceTorch", return_value=predict):
                result = group_directory(root, model, load, progress, reuse_bytes=True,
                                         window=dict(names=names, total=len(names)))
            self.assertEqual([len(batch) for batch in batches], [8, 8, 3])
            self.assertCountEqual(loaded, names)
            self.assertEqual(sum(batches, []), expected)
            self.assertEqual(result["windowDigest"], digest.hexdigest())
            self.assertEqual([item["name"] for item in result["invalid"]], [names[4], names[20]])
            self.assertEqual([item["name"] for item in result["groups"][0]["members"]],
                             [name for i, name in enumerate(names) if i not in (4, 20)])
            self.assertEqual([call.args[-1] for call in progress.call_args_list if call.args[0] == "role-features"],
                             [names[0], names[10], names[20]])
            self.assertFalse(any(thread.name.startswith("role-crop") for thread in active_threads()))

    def test_cooccurring_faces_cannot_merge(self):
        groups = cluster_embeddings([[1, 0], [1, 0], [1, 0]], ["same", "same", "later"])
        self.assertTrue(all(not {0, 1}.issubset(group) for group in groups))
        self.assertEqual(sorted(sum(groups, [])), [0, 1, 2])

    def test_prefetch_aborts_without_reading_the_rest_of_the_window(self):
        import vision_identity

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [root / f"{i}.jpg" for i in range(40)]
            paths[1].mkdir()
            for path in paths[2:]:
                path.write_bytes(b"not a jpeg")
            load = Mock(side_effect=ValueError("invalid metadata"))

            def cancel(stage, current, total, detail):
                self.assertEqual((stage, current, detail), ("role-features", 1, paths[0].name))
                raise InterruptedError()

            result = {}
            with patch.object(vision_identity, "SFaceTorch"), self.assertRaises(InterruptedError):
                roles._analyze(paths, None, load, cancel, 0.5, True, result, "cpu")
            self.assertEqual(result["invalid"], [dict(name=paths[0].name, reason="不是普通本地图片")])
            self.assertLessEqual(load.call_count, 7)
            self.assertFalse(any(thread.name.startswith("role-crop") for thread in active_threads()))

    def test_weak_bridge_does_not_merge_two_people(self):
        angles = np.deg2rad([0, 45, 90])
        vectors = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        groups = cluster_embeddings(vectors, [None] * 3)
        self.assertEqual(len(groups), 2)
        self.assertTrue(all(not {0, 2}.issubset(group) for group in groups))

    def test_stricter_threshold_splits_candidates(self):
        vectors = [[1, 0], [0.7, 0.7]]
        self.assertEqual(len(cluster_embeddings(vectors, ["a", "b"], 0.5)), 1)
        self.assertEqual(len(cluster_embeddings(vectors, ["a", "b"], 0.85)), 2)

    def test_invalid_descriptors_and_thresholds(self):
        for vectors, frames, threshold in [([[0, 0]], [None], .5),
                                            ([[np.nan, 0]], [None], .5),
                                            ([[1, 0]], [], .5),
                                            ([[1, 0]], [None], float("nan")),
                                            ([[1, 0]], [None], 1)]:
            with self.assertRaises(ValueError):
                cluster_embeddings(vectors, frames, threshold)

    def test_empty_directory_needs_no_model(self):
        with tempfile.TemporaryDirectory() as temp:
            result = group_directory(temp, Path(temp) / "missing.onnx", None, None)
            self.assertEqual(result["groups"], [])
            self.assertEqual(result["invalidCount"], 0)
            self.assertFalse(result["truncated"])

    def test_missing_or_corrupt_model_fails_before_images_are_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "sample.jpg").write_bytes(b"unchanged")
            model = root / "model.onnx"
            with self.assertRaisesRegex(ValueError, "模型缺失"):
                group_directory(root, model, None, None)
            model.write_bytes(b"not a model")
            with self.assertRaisesRegex(ValueError, "校验失败"):
                group_directory(root, model, None, None)
            self.assertEqual((root / "sample.jpg").read_bytes(), b"unchanged")


if __name__ == "__main__":
    unittest.main()

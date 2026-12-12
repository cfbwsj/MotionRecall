import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from ultralytics.engine.results import Boxes

from experiments.ablation import Frame, compare, load_frames, replay_variants
from experiments.prepare_ablation import digest
from experiments.scenes import frame_scores, scene_windows, slice_data
from motionrecall.association import ParallelMotion, make_tracker
from motionrecall.dataset import Sequence
from motionrecall.evaluation import tracking_dataset


class AblationTests(unittest.TestCase):
    def test_mot17_removes_matched_distractors_and_unmarked_people(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "demo/gt").mkdir(parents=True)
            (root / "fixed/data").mkdir(parents=True)
            (root / "demo/gt/gt.txt").write_text(
                "1,1,0,0,20,40,1,1,1\n1,2,50,0,20,40,1,8,1\n1,3,90,0,20,40,0,1,1\n")
            (root / "fixed/data/demo.txt").write_text(
                "1,1,0,0,20,40,1,-1,-1,-1\n1,2,50,0,20,40,1,-1,-1,-1\n")
            sequence = Sequence("demo", (Path("1.jpg"),))
            for name, expected in (("MOT17", 1), ("DanceTrack", 2)):
                dataset = tracking_dataset(root, [sequence], root, ["fixed"], name)
                raw = dataset.get_raw_seq_data("fixed", "demo")
                data = dataset.get_preprocessed_seq_data(raw, "pedestrian")
                self.assertEqual(data["num_gt_dets"], expected)
                self.assertEqual(data["num_tracker_dets"], expected)

    def test_scene_scores_use_distinct_people_and_height_normalized_motion(self):
        truth = np.array([[10., 0., 10., 20.], [15., 0., 10., 20.]])
        boxes = Boxes(np.array([[10, 0, 20, 20, .9, 0], [15, 0, 25, 20, .9, 0]]), (24, 32))
        frame = Frame((24, 32), np.array([[1., 0.], [.8, .6]]), np.eye(2, 3))
        scores, _ = frame_scores([1, 2], truth, {1: np.array([10., 10.])}, frame, boxes)
        np.testing.assert_allclose(scores, [.5, .8, .25])
        data = {"gt_ids": [np.array([1, 2])] * 203, "gt_dets": [truth] * 203}
        windows = scene_windows("demo", data, [(frame, boxes)] * 203)
        self.assertEqual(list(windows), [("demo", 0, 100), ("demo", 100, 203)])

    def test_windows_relabel_sparse_ids_and_handle_empty_predictions(self):
        data = {"gt_ids": [np.array([1]), np.array([8, 4])],
                "tracker_ids": [np.array([1]), np.array([], dtype=int)],
                "similarity_scores": [np.ones((1, 1)), np.empty((2, 0))]}
        subset = slice_data(data, 1, 2)
        self.assertEqual(subset["num_gt_ids"], 2)
        np.testing.assert_array_equal(subset["gt_ids"][0], [1, 0])
        self.assertEqual(subset["num_tracker_dets"], 0)
        self.assertEqual(compare((11., 8., 2), (10., 10., 0))[-1], "")
        self.assertEqual(compare((11., 8., 2), (10., 10., 4))[-1], "-50.0000")

    def test_replay_validates_inputs_and_keeps_first_frame_ids_independent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            det, inputs = root / "detections.npz", root / "inputs.npz"
            seq = Sequence("demo", (Path("1.jpg"), Path("2.jpg")))
            np.savez(det, boxes=np.array([[1., 1., 20., 30., .95, 0.]], dtype=np.float32),
                     shapes=[[50, 50]] * 2, offsets=[0, 1, 1], frames=["1.jpg", "2.jpg"])
            np.savez(inputs, detections=digest(det), weights="a", vectors=np.eye(1, 1280, dtype=np.float32),
                     warps=[np.eye(2, 3)] * 2, frames=["1.jpg", "2.jpg"])
            with self.assertRaisesRegex(ValueError, "weights"):
                load_frames(seq, det, inputs, "b")
            frames = load_frames(seq, det, inputs, "a")
            self.assertEqual(len(frames[1][0].features), 0)
            variants = replay_variants(seq, frames, root)
            self.assertEqual(len(variants), 4)
            for name in variants:
                self.assertTrue((root / name / "data/demo.txt").read_text().startswith("1,1,"))

    def test_parallel_motion_matches_serial_with_empty_and_moving_frames(self):
        rng = np.random.default_rng(17)
        image = rng.integers(0, 256, (128, 160, 3), dtype=np.uint8)
        boxes = Boxes(np.array([[12., 10., 60., 90., .95, 0.]], dtype=np.float32), image.shape[:2])
        images = [cv2.warpAffine(image, np.float32([[1, 0, i], [0, 1, 0]]), (160, 128)) for i in range(5)]
        def run(pool=None):
            tracker = make_tracker("botsort-clipreid", lambda _, b: np.ones((len(b), 2)), memory=True)
            if pool:
                tracker.gmc = ParallelMotion(tracker.gmc, pool)
            return [tracker.update(boxes[:0] if i == 2 else boxes, img) for i, img in enumerate(images)]
        serial = run()
        with ThreadPoolExecutor(max_workers=1) as pool:
            for a, b in zip(serial, run(pool), strict=True):
                np.testing.assert_array_equal(a, b)

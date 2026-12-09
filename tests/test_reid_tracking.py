import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTrack

from motionrecall.association import make_tracker
from motionrecall.dataset import Sequence
from motionrecall.detections import replay


def person(center_x, descriptor=None):
    track = BOTrack(np.array([center_x, 50, 40, 60, 0]), 0.9, 0)
    if descriptor is not None:
        track.update_features(np.array(descriptor, dtype=np.float32))
    return track


class AssociationTests(unittest.TestCase):
    def test_appearance_breaks_spatial_tie_only_inside_gate(self):
        tracker = make_tracker("botsort-clipreid", extractor=object(), appearance_weight=0.5)
        tracks = [person(50, [1, 0]), person(50, [0, 1])]
        detections = [person(50, [0, 1]), person(50, [1, 0]), person(170, [1, 0]), person(50)]
        motion = make_tracker("botsort").get_dists(tracks, detections)
        cost = tracker.get_dists(tracks, detections)
        np.testing.assert_array_equal(cost[:, :2].argmin(axis=1), [1, 0])
        np.testing.assert_allclose(cost[:, 2:], motion[:, 2:])
        tracker.appearance_weight = 0
        np.testing.assert_array_equal(tracker.get_dists(tracks, detections), motion)

    def test_confidence_masks_keep_features_aligned(self):
        def encode(image, boxes):
            return np.eye(3, dtype=np.float32)[:len(boxes)]

        tracker = make_tracker("botsort-clipreid", encode)
        image = np.zeros((64, 128, 3), dtype=np.uint8)
        boxes = Boxes(np.array([[1, 1, 15, 30, 0.2, 0], [21, 1, 35, 30, 0.9, 0],
                                [41, 1, 55, 30, 0.8, 0]], dtype=np.float32), image.shape[:2])
        tracker.update(boxes, image)
        actual = [tr.curr_feat for tr in tracker.tracked_stracks]
        np.testing.assert_allclose(actual, np.eye(3)[1:])
        tracker.update(boxes[:0], image)
        self.assertEqual(tracker.frame_id, 2)

    def test_replay_preserves_an_empty_frame_and_rejects_wrong_sequence_files(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sequence.npz"
            seq = Sequence("sequence", (Path("1.jpg"), Path("2.jpg")))
            np.savez(path, boxes=np.array([[0, 0, 10, 20, 0.5, 0]], dtype=np.float32),
                     offsets=[0, 0, 1], shapes=[[40, 40], [40, 40]], frames=["1.jpg", "2.jpg"])
            self.assertEqual([len(b) for _, b in replay(seq, path, need_image=False)], [0, 1])
            other = Sequence("sequence", (Path("1.jpg"), Path("3.jpg")))
            with self.assertRaisesRegex(ValueError, "frame names"):
                list(replay(other, path, need_image=False))


if __name__ == "__main__":
    unittest.main()

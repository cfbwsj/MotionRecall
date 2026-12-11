import unittest

import numpy as np
from ultralytics.engine.results import Boxes

from experiments.replay_occlusions import assign, occlusion_events, source_identity
from motionrecall.association import make_tracker
from motionrecall.occlusion import MemorySample, MemoryTrack, observation_quality


def observation(feature, quality=0.9):
    t = MemoryTrack(np.array([60., 60., 40., 80., 0.]), 0.9, 0)
    t.curr_feat = np.array(feature, dtype=np.float32)
    t.quality = quality
    return t


class OcclusionTests(unittest.TestCase):
    def test_coverage_is_relative_to_target_and_includes_crop_quality(self):
        boxes = np.array([[0, 0, 64, 128], [0, 0, 32, 64], [70, 0, 86, 32],
                          [90, -64, 122, 64], [130, 0, 130, 64]], dtype=float)
        q = observation_quality(boxes, np.array([1, .8, .6, 1, 1]), (128, 160))
        np.testing.assert_allclose(q, [.75, 0, .3, .5, 0])

    def test_adaptive_weight_uses_detection_quality_and_history_agreement(self):
        tracker = make_tracker("botsort-clipreid", object(), adaptive=True)
        t = observation([1, 0])
        t.smooth_feat = t.curr_feat
        ds = [observation([.6, .8], q) for q in (1, .2, 0)] + [observation([0, 1])]
        motion = make_tracker("botsort").get_dists([t], ds)[0]
        cost = tracker.get_dists([t], ds)[0]
        weights = np.array([.3, .06, 0, 0])
        np.testing.assert_allclose(cost, (1 - weights) * motion + weights * .2, atol=1e-7)

    def test_fifo_filters_low_quality_and_conflicting_observations(self):
        t = observation([1, 0])
        t.remember(t, 1)
        for frame in range(2, 11):
            t.remember(observation([.8, .6]), frame)
        accepted = list(range(3, 11))
        np.testing.assert_allclose(t.smooth_feat, [.8, .6], atol=1e-6)
        for det in (observation([.8, .6], .49), observation([-1, 0])):
            t.remember(det, 11)
        self.assertEqual([s.frame for s in t.memory], accepted)

    def test_reactivation_preserves_id_and_bank_across_missing_frame(self):
        image = np.zeros((128, 160, 3), np.uint8)
        boxes = Boxes(np.array([[40, 20, 80, 100, .9, 0]], dtype=np.float32), image.shape[:2])
        tracker = make_tracker("botsort-clipreid", lambda img, b: np.tile([1., 0.], (len(b), 1)),
                               memory=True, adaptive=True)
        tracker.update(boxes, image)
        original = tracker.tracked_stracks[0]
        tracker.update(boxes[:0], image)
        tracker.update(boxes, image)
        self.assertIs(tracker.tracked_stracks[0], original)
        self.assertEqual([s.frame for s in original.memory], [1, 3])
        low = Boxes(np.array([[40, 20, 80, 100, .2, 0]], dtype=np.float32), image.shape[:2])
        tracker.update(low, image)
        self.assertEqual(original.frame_id, 4)
        self.assertEqual([s.frame for s in original.memory], [1, 3])

    def test_initial_low_quality_track_uses_geometry_until_first_reliable_crop(self):
        t = observation([1, 0], .3)
        t.remember(t, 1)
        tracker = make_tracker("botsort-clipreid", object(), memory=True)
        ds = [observation([0, 1])]
        np.testing.assert_array_equal(tracker.get_dists([t], ds), make_tracker("botsort").get_dists([t], ds))
        t.remember(ds[0], 2)
        np.testing.assert_allclose(t.smooth_feat, [0, 1])

    def test_replay_requires_visible_endpoints_and_flags_ambiguous_writes(self):
        ids = np.array([1, 2])
        clear = np.array([[0, 0, 20, 20], [30, 0, 50, 20]])
        covered = np.array([[0, 0, 20, 20], [0, 0, 20, 20]])
        labels = {i: (ids, covered if 2 <= i <= 4 else clear) for i in range(1, 6)}
        self.assertEqual(occlusion_events(labels, 1, 5), [(1, 1, 5), (2, 1, 5)])
        self.assertEqual(occlusion_events(labels, 2, 5), [])
        self.assertEqual(occlusion_events(labels, 1, 4), [])
        sample = MemorySample(2, covered[0], .8, np.ones(1))
        self.assertIsNone(source_identity(sample, ids, covered))
        self.assertEqual(source_identity(sample, ids, clear), 1)
        tracks = np.array([[30, 0, 50, 20, 17]])
        self.assertEqual(assign(ids, clear, tracks), {2: 17})


if __name__ == "__main__":
    unittest.main()

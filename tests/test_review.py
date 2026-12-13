import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from motionrecall.baseline import VARIANTS, tracker_name
from motionrecall.review import ReviewSet, observations


class ReviewTests(unittest.TestCase):
    def test_missing_observations_never_count_as_retained_identity(self):
        case = dict(start=1, before=1, frame=3, end=3, gt_id=0)
        for ids in ({}, {1: {0: 1}}, {3: {0: 1}}):
            self.assertEqual(observations(case, {}, ids)["outcome"], "missing")
        ids = {1: {0: 0}, 2: {0: 9}, 3: {0: 0}}
        result = observations(case, {}, ids)
        self.assertEqual((result["old"], result["new"], result["outcome"]), (0, 0, "same"))
        self.assertEqual(result["ids"][2], 9)

    def test_review_matches_from_frame_one_and_rejects_stale_baseline(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            seq = root / "val/demo"
            (seq / "img1").mkdir(parents=True)
            (seq / "gt").mkdir()
            for i in range(1, 6):
                (seq / "img1" / f"{i}.jpg").touch()
            (seq / "gt/gt.txt").write_text("".join(
                f"{i},0,0,0,10,10,1,1,1\n{i},1,2,0,10,10,1,1,1\n" for i in range(1, 6)))
            for label, _, _ in VARIANTS:
                path = root / tracker_name(label) / "data/demo.txt"
                path.parent.mkdir(parents=True)
                # At the start of the visible clip the two boxes swap positions.
                # CLEAR continues the prior pair, even though the other IoU is higher.
                rows = ("1,7,0,0,10,10,1\n1,8,2,0,10,10,1\n"
                        "2,8,0,0,10,10,1\n2,7,2,0,10,10,1\n")
                if label == "memory":
                    rows += "4,7,0,0,10,10,1\n"
                elif label != "adaptive":
                    rows += "4,9,0,0,10,10,1\n"
                path.write_text(rows)
            case = dict(sequence="demo", case_id="switch", event="id_switch", gt_id=0,
                        start=2, before=2, frame=4, end=4, track_ids=[7, 9])
            manifest = root / "cases.jsonl"
            manifest.write_text(json.dumps(case))
            config = root / "config.json"
            config.write_text(json.dumps(dict(split=str(root / "val"), manifest=str(manifest), tracks=str(root))))
            book = ReviewSet(config)
            outcomes = book.summary("switch")["outcomes"]
            self.assertEqual(outcomes, {"fixed": "changed", "adaptive": "missing",
                                        "memory": "same", "adaptive-memory": "changed"})
            self.assertEqual(book.image("switch", 2), seq / "img1/2.jpg")
            for frame in (0, 1, 5):
                with self.assertRaises(KeyError):
                    book.image("switch", frame)
            with self.assertRaises(KeyError):
                book.image("../demo", 2)
            manifest.write_text(json.dumps(dict(case, start=1, before=1)))
            with self.assertRaisesRegex(ValueError, "differs from baseline"):
                ReviewSet(config)
            manifest.write_text(json.dumps(dict(case, end=7)))
            with self.assertRaisesRegex(ValueError, "within the sequence"):
                ReviewSet(config)

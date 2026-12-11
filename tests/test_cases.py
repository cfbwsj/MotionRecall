import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from motionrecall.case_analysis import describe
from motionrecall.case_search import build_index, search
from motionrecall.cases import load_cases, save_record
from motionrecall.mining import mine, switches, warnings


class ColorEncoder:
    signature = "test-colors"

    def images(self, images):
        return np.asarray([image.getpixel((0, 0))[:2] for image in images])

    def text(self, query):
        return [[0, 1]]


class CaseTests(unittest.TestCase):
    def test_switch_prefers_continuation_and_recalls_last_identity_after_gap(self):
        a, b = [0, 0, 10, 10], [2, 0, 12, 10]
        gt = {1: {0: a, 1: b}, 2: {0: a, 1: b}, 3: {0: a}, 4: {0: a}}
        tracks = {1: {8: a, 9: b}, 2: {8: b, 9: a}, 4: {10: a}}
        self.assertEqual(list(switches(tracks, gt)), [(4, 2, "id_switch", [8, 10], 0)])

    def test_unlabelled_gaps_and_overlap_episodes(self):
        boxes = {2: [0, 0, 10, 10], 3: [1, 0, 11, 10]}
        events = list(warnings({1: boxes, 2: boxes, 5: boxes}))
        self.assertEqual([e[2] for e in events], ["track_overlap", "track_gap", "track_gap", "track_overlap"])
        self.assertTrue(all(e[-1] is None for e in events))

    def test_real_entry_formats_without_gt_and_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split, tracks = root / "val", root / "tracks"
            imgs = split / "demo/img1"
            imgs.mkdir(parents=True)
            tracks.mkdir()
            for i in range(1, 5):
                Image.new("RGB", (16, 16)).save(imgs / f"{i:04}.png")
            (tracks / "demo.txt").write_text("1,7,0,0,8,8,1,-1,-1,-1\n4,7,1,0,8,8,1,-1,-1,-1\n")
            case, = mine(split, tracks, [], "auto", 8, None)
            self.assertEqual((case["start"], case["end"], case["gt_id"]), (1, 4, None))
            self.assertEqual([k["frame"] for k in case["keyframes"]], [1, 4])
            self.assertTrue(all((split / k["path"]).is_file() for k in case["keyframes"]))
            manifest = root / "cases.jsonl"
            manifest.write_text(json.dumps(case) + "\n", encoding="utf-8")
            self.assertEqual(load_cases(manifest), [case])
            save_record(root / "reviews", case, verdict="uncertain", note="insufficient evidence")
            saved, = (root / "reviews").glob("*.json")
            self.assertEqual(json.loads(saved.read_text(encoding="utf-8"))["case"], case)
            with self.assertRaises(FileNotFoundError):
                list(mine(split, tracks, [], "required", 8, None))

    def test_index_returns_unique_clips_and_checks_encoder_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = []
            for name, rgb in (("red", (255, 0, 0)), ("green", (0, 255, 0))):
                path = root / (name + ".png")
                Image.new("RGB", (12, 8), rgb).save(path)
                cases.append(dict(case_id=name, keyframes=[{"path": path.name}] * 2))
            path = root / "index.npz"
            encoder = ColorEncoder()
            build_index(cases, root, encoder, path)
            self.assertEqual([r["case_id"] for r in search(path, encoder, "green", 5)], ["green", "red"])
            encoder.signature = "different"
            with self.assertRaisesRegex(ValueError, "differs"):
                search(path, encoder, "green", 1)

    @patch("motionrecall.case_analysis.requests.post")
    def test_vlm_uses_pixels_and_validates_proposed_causes(self, post):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (12, 8)).save(root / "1.png")
            case = dict(case_id="demo", keyframes=[dict(path="1.png", frame=1, boxes=[[0, 0, 5, 5]])])
            reply = {"description": "Two dancers cross.", "tags": ["occlusion"]}
            def respond():
                post.return_value.json.return_value = {"choices": [{"message": {"content": json.dumps(reply)}}]}
                return describe(case, root, "http://localhost/v1", "qwen2-vl")
            self.assertEqual(respond(), reply)
            messages = post.call_args.kwargs["json"]["messages"]
            image, = [item for item in messages[-1]["content"] if item["type"] == "image_url"]
            self.assertTrue(image["image_url"]["url"].startswith("data:image/jpeg;base64,"))
            reply["description"] = "Two dancers cross. In the next"
            self.assertEqual(respond()["description"], "Two dancers cross.")
            reply["tags"] = ["unknown"]
            with self.assertRaisesRegex(ValueError, "tags"):
                respond()

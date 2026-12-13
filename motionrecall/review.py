"""Compare labelled DanceTrack events at identical observations across tracking runs."""
import csv
import json
from collections import defaultdict
from pathlib import Path

from .baseline import VARIANTS, tracker_name
from .cases import load_cases
from .dataset import read_split
from .mining import matches, read_boxes


def observations(case, tracks, assignments):
    """Use the baseline's two timestamps even if another variant has a different gap."""
    gid = case["gt_id"]
    frames = range(case["start"], case["end"] + 1)
    ids = {i: assignments.get(i, {}).get(gid) for i in frames}
    old, new = ids[case["before"]], ids[case["frame"]]
    if old is None or new is None:
        outcome = "missing"
    else:
        outcome = "same" if old == new else "changed"
    return dict(old=old, new=new, outcome=outcome, ids=ids,
                boxes={i: tracks.get(i, {}) for i in frames})


def sequence_clips(sequence, cases, truth, folder, variants):
    clips = {c["case_id"]: {} for c in cases}
    for label, _, _ in variants:
        path = folder / tracker_name(label) / "data" / (sequence.name + ".txt")
        tracks = read_boxes(path, len(sequence.frames))
        assignments = dict(matches(tracks, truth))
        for case in cases:
            clips[case["case_id"]][label] = observations(case, tracks, assignments)
    return clips


def validate_reference(case, fixed):
    """Only the saved baseline must describe the switch used to select the case."""
    intermediate = range(case["before"] + 1, case["frame"])
    if (fixed["outcome"] != "changed" or [fixed["old"], fixed["new"]] != case["track_ids"]
            or any(fixed["ids"][i] is not None for i in intermediate)):
        raise ValueError(f"{case['case_id']}: switch differs from baseline, regenerate manifest")


class ReviewSet:
    """Keep just the requested windows after matching each full sequence from frame 1."""

    def __init__(self, config):
        settings = json.loads(config.read_text(encoding="utf-8-sig"))
        self.paths = {key: Path(value) for key, value in settings.items() if value}
        self.sequences = {seq.name: seq for seq in read_split(self.paths["split"])}
        cases = load_cases(self.paths["manifest"])
        if not cases:
            raise ValueError("empty event manifest")
        self.cases = {case["case_id"]: case for case in cases}
        self.groups = defaultdict(list)
        self.clips = {}
        self.targets = {}
        self.reviews = {}
        if "reviews" in self.paths:
            with self.paths["reviews"].open(encoding="utf-8-sig", newline="") as stream:
                self.reviews = {row["case_id"]: row for row in csv.DictReader(stream)}
        for case in cases:
            seq = self.sequences.get(case["sequence"])
            valid_range = seq and 1 <= case["start"] <= case["before"] < case["frame"] <= case["end"] <= len(seq.frames)
            if not valid_range or case["event"] != "id_switch" or case["gt_id"] is None:
                raise ValueError(f"{case['case_id']}: expected a labelled switch within the sequence")
            self.groups[seq.name].append(case)
        for name, group in self.groups.items():
            truth = self.truth(name)
            self.clips.update(sequence_clips(self.sequences[name], group, truth, self.paths["tracks"], VARIANTS))
            for case in group:
                validate_reference(case, self.clips[case["case_id"]]["fixed"])
                self.targets[case["case_id"]] = {
                    i: truth.get(i, {}).get(case["gt_id"]) for i in range(case["start"], case["end"] + 1)
                }

    def truth(self, name):
        return read_boxes(self.paths["split"] / name / "gt/gt.txt", len(self.sequences[name].frames), truth=True)

    def image(self, case_id, frame):
        case = self.cases[case_id]
        if not case["start"] <= frame <= case["end"]:
            raise KeyError(frame)
        return self.sequences[case["sequence"]].frames[frame - 1]

    def summary(self, case_id):
        case = self.cases[case_id]
        return dict(case_id=case_id, sequence=case["sequence"], gt_id=case["gt_id"],
                    start=case["start"], end=case["end"], before=case["before"], frame=case["frame"],
                    review=self.reviews.get(case_id), outcomes={
                        label: data["outcome"] for label, data in self.clips[case_id].items()
                    })

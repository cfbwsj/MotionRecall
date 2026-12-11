"""Command-line workflow for mining, inspecting and retrieving tracking cases."""
import json
from pathlib import Path

from .files import atomic_open


def add_commands(commands, positive):
    group = commands.add_parser("cases", help="mine and analyse difficult tracking clips")
    actions = group.add_subparsers(dest="action", required=True)
    mining = actions.add_parser("mine", help="write a JSONL event manifest")
    mining.add_argument("split", type=Path)
    mining.add_argument("tracks", type=Path, help="directory of MOT sequence .txt files")
    mining.add_argument("--labels", choices=("auto", "required", "off"), default="auto")
    mining.add_argument("--sequence", action="append", default=[], help="repeat to select sequences")
    mining.add_argument("--radius", type=positive, default=8, help="context frames on each side")
    mining.add_argument("--per-sequence", type=positive, help="evenly sample at most N events per sequence")
    describe = actions.add_parser("describe", help="annotate keyframe panels using a Qwen-VL server")
    describe.add_argument("--endpoint", default="http://127.0.0.1:8080/v1")
    describe.add_argument("--model", default="qwen2-vl", help="model name served by the endpoint")
    describe.add_argument("--case-id", action="append", help="only describe selected cases")
    review = actions.add_parser("review", help="record a review of a candidate and its proposed cause")
    review.add_argument("--note", required=True)
    index = actions.add_parser("index", help="build a Chinese-CLIP / FAISS scene index")
    search = actions.add_parser("search", help="return ranked clips for a text query as JSONL")
    search.add_argument("index", type=Path)
    search.add_argument("query")
    search.add_argument("--top-k", type=positive, default=5)
    for parser in (describe, index, review):
        parser.add_argument("manifest", type=Path)
    review.add_argument("case_id")
    review.add_argument("verdict", choices=("confirmed", "rejected", "uncertain"))
    for parser in (describe, index):
        parser.add_argument("split", type=Path)
    for parser in (mining, describe, index, review):
        parser.add_argument("--output", type=Path, required=True)
    for parser in (index, search):
        parser.add_argument("--model-dir", type=Path, required=True, help="local Chinese-CLIP checkpoint directory")
        parser.add_argument("--device", default="cpu", help="cpu or cuda:0")


def load_cases(path):
    with path.open(encoding="utf-8-sig") as stream:
        cases = [json.loads(line) for line in stream if line.strip()]
    ids = [c["case_id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case ID in manifest")
    return cases


def save_record(directory, case, **fields):
    name = case["case_id"]
    if not name or any(c not in "-_." and not c.isalnum() for c in name):
        raise ValueError(f"invalid case ID: {name}")
    path = directory / (name + ".json")
    with atomic_open(path, "w", encoding="utf-8") as stream:
        json.dump(dict(case=case, **fields), stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(path, flush=True)


def run(args):
    if args.action == "mine":
        from .mining import mine
        count = 0
        with atomic_open(args.output, "w", encoding="utf-8") as stream:
            for case in mine(args.split, args.tracks, args.sequence, args.labels, args.radius, args.per_sequence):
                stream.write(json.dumps(case, ensure_ascii=False) + "\n")
                count += 1
        print(f"{count} cases -> {args.output}")
        return
    if args.action in ("index", "search"):
        from .case_search import SceneEncoder, build_index, search
        encoder = SceneEncoder(args.model_dir, args.device)
        if args.action == "index":
            cases = load_cases(args.manifest)
            build_index(cases, args.split, encoder, args.output)
            print(f"{len(cases)} clips -> {args.output}")
        else:
            for match in search(args.index, encoder, args.query, args.top_k):
                print(json.dumps(match, ensure_ascii=False))
        return
    cases = load_cases(args.manifest)
    selection = [args.case_id] if args.action == "review" else args.case_id
    if selection:
        missing = set(selection) - {case["case_id"] for case in cases}
        if missing:
            raise ValueError(f"unknown case IDs: {sorted(missing)}")
        cases = [case for case in cases if case["case_id"] in selection]
    for case in cases:
        if args.action == "review":
            if not args.note.strip():
                raise ValueError("review note cannot be blank")
            save_record(args.output, case, verdict=args.verdict, note=args.note)
        else:
            from .case_analysis import describe
            result = describe(case, args.split, args.endpoint, args.model)
            save_record(args.output, case, model=args.model, **result)

"""Loopback-only case browser for a labelled DanceTrack regression set."""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from .baseline import VARIANTS
from .review import ReviewSet

WEB = Path(__file__).with_name("web")
ASSETS = {"/": ("index.html", "text/html"), "/viewer.css": ("viewer.css", "text/css"),
          "/viewer.js": ("viewer.js", "text/javascript")}


class Viewer:
    def __init__(self, args):
        self.book = ReviewSet(args.config)
        self.encoder = None
        self.weights_hash = None
        self.search_lock = Lock()
        self.replay_lock = Lock()
        if args.semantic:
            import numpy as np
            from .case_search import SceneEncoder

            with np.load(self.book.paths["index"], allow_pickle=False) as index:
                if json.loads(index["cases"].item()) != list(self.book.cases.values()):
                    raise ValueError("index and event manifest differ, rebuild the index")
            self.encoder = SceneEncoder(self.book.paths["model_dir"], args.device)
        if args.rerun:
            from experiments.prepare_ablation import digest
            self.weights_hash = digest(self.book.paths["reid_weights"])

    def ranking(self, query):
        from .case_search import search
        if self.encoder is None or not query.strip() or len(query) > 256:
            raise ValueError("invalid semantic search")
        with self.search_lock:
            hits = search(self.book.paths["index"], self.encoder, query, len(self.book.cases))
        return [{"case_id": hit["case_id"], "score": hit["score"]} for hit in hits]

    def replay(self, key, label):
        variants = [v for v in VARIANTS if v[0] == label]
        case = self.book.cases[key]
        if not self.weights_hash or not variants:
            raise ValueError("replay unavailable for this variant")
        # Tracker IDs use a process-wide counter, so two runs must never overlap.
        with self.replay_lock:
            from experiments.regression import rerun
            result = rerun(self.book, [case], variants, self.weights_hash)[key][label]
        return dict(equal=result == self.book.clips[key][label], old=result["old"], new=result["new"])


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, data, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "private, max-age=3600" if mime.startswith("image/") else "no-store")
        self.end_headers()
        self.wfile.write(data)

    def reply(self, obj, status=200):
        self.send_bytes(json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def do_GET(self):
        self.dispatch(False)

    def do_POST(self):
        self.dispatch(True)

    def dispatch(self, post):
        expected = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != expected or (post and self.headers.get("Origin") != f"http://{expected}"):
            self.send_error(403)
            return
        url = urlsplit(self.path)
        app = self.server.viewer
        book = app.book
        try:
            params = {k: v[0] for k, v in parse_qs(url.query, max_num_fields=4).items()}
            if post:
                if url.path != "/api/replay" or not app.weights_hash:
                    self.send_error(404)
                    return
                self.reply(app.replay(params["id"], params["variant"]))
            elif url.path in ASSETS:
                name, mime = ASSETS[url.path]
                self.send_bytes((WEB / name).read_bytes(), mime + "; charset=utf-8")
            elif url.path == "/api/cases":
                self.reply(dict(cases=[book.summary(key) for key in book.cases],
                                semantic=app.encoder is not None, rerun=bool(app.weights_hash)))
            elif url.path == "/api/clip":
                key = params["id"]
                self.reply(dict(tracks=book.clips[key], target=book.targets[key]))
            elif url.path == "/api/frame":
                path = book.image(params["id"], int(params["frame"]))
                self.send_bytes(path.read_bytes(), "image/png" if path.suffix.lower() == ".png" else "image/jpeg")
            elif url.path == "/api/search":
                self.reply(app.ranking(params["q"]))
            else:
                self.send_error(404)
        except (KeyError, FileNotFoundError):
            self.reply({"error": "未找到片段、帧或缓存文件，请核对实验路径。"}, 404)
        except (ValueError, OverflowError) as exc:
            self.reply({"error": str(exc)}, 400)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # A browser may cancel a pending image when changing cases.
        except Exception as exc:
            print(f"{url.path}: {exc}", file=sys.stderr, flush=True)
            self.reply({"error": "计算失败，请查看服务端日志。"}, 500)


def serve(args):
    viewer = Viewer(args)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.viewer = viewer
        print(f"MotionRecall: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

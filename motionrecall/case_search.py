"""Text-to-clip retrieval with Chinese-CLIP and an exact cosine FAISS index."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from PIL import Image

from .files import atomic_open


class SceneEncoder:
    def __init__(self, model_dir, device):
        import torch
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor

        self.device = device
        self.processor = ChineseCLIPProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = ChineseCLIPModel.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=False
        ).to(device).eval()
        digest = hashlib.sha256()
        for name in ("config.json", "preprocessor_config.json", "vocab.txt", "pytorch_model.bin"):
            with (model_dir / name).open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"):
            path = model_dir / name
            if path.exists():
                digest.update(name.encode())
                digest.update(path.read_bytes())
        self.signature = digest.hexdigest()
        self.torch = torch

    def images(self, images):
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            return self.model.get_image_features(**inputs).float().cpu().numpy()

    def text(self, query):
        inputs = self.processor(text=[query], return_tensors="pt", truncation=True,
                                max_length=self.model.config.text_config.max_position_embeddings).to(self.device)
        with self.torch.inference_mode():
            return self.model.get_text_features(**inputs).float().cpu().numpy()


def normalized(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 1e-8).any():
        raise ValueError("invalid CLIP vector")
    return np.ascontiguousarray(vectors / norms)


def pack_vectors(vectors):
    import faiss

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return faiss.serialize_index(index)


def nearest(packed, query, count, k):
    import faiss

    index = faiss.deserialize_index(packed)
    if index.ntotal != count:
        raise ValueError("inconsistent index and manifest")
    return index.search(query, min(k, count))


def build_index(cases, split, encoder, output):
    if not cases:
        raise ValueError("cannot index an empty case manifest")
    pooled = []
    for case in cases:
        images = []
        for key in case["keyframes"]:
            with Image.open(split / key["path"]) as source:
                images.append(source.convert("RGB"))
        features = normalized(encoder.images(images))
        pooled.append(features.mean(axis=0))
    # FAISS and PyTorch wheels can load incompatible OpenMP runtimes on Windows.
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        packed = pool.submit(pack_vectors, normalized(pooled)).result()
    # Keep row order and its associated index together across interrupted rebuilds.
    with atomic_open(output, "wb") as stream:
        np.savez_compressed(stream, index=packed, encoder=encoder.signature,
                            cases=json.dumps(cases, ensure_ascii=False))


def search(path, encoder, query, k):
    if not query.strip() or k < 1:
        raise ValueError("provide a non-empty query and a positive result count")
    with np.load(path, allow_pickle=False) as data:
        if data["encoder"].item() != encoder.signature:
            raise ValueError("query model differs from the model used to index the clips")
        cases = json.loads(data["cases"].item())
        packed = data["index"]
    vector = normalized(encoder.text(query))
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        scores, rows = pool.submit(nearest, packed, vector, len(cases), k).result()
    return [dict(score=float(score), **cases[row]) for score, row in zip(scores[0], rows[0])]

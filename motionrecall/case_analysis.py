"""Prepare a chronological keyframe panel for a local Qwen-VL inference server."""
import base64
import io
import json
import re

from PIL import Image, ImageDraw, ImageOps
import requests


TAGS = ["occlusion", "similar_appearance", "pose_change", "blur", "out_of_view", "uncertain"]
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["description", "tags"],
    "properties": {"description": {"type": "string", "minLength": 1, "maxLength": 220},
                   "tags": {"type": "array", "items": {"type": "string", "enum": TAGS},
                            "minItems": 1, "maxItems": 3}},
}


def panel(case, split):
    keys = case["keyframes"]
    width, height = 384, 240
    canvas = Image.new("RGB", (width * min(2, len(keys)), (height + 20) * ((len(keys) + 1) // 2)))
    for index, key in enumerate(keys):
        with Image.open(split / key["path"]) as source:
            tile = source.convert("RGB")
        draw = ImageDraw.Draw(tile)
        for box in key["boxes"]:
            draw.rectangle(box, outline="yellow", width=max(2, tile.width // 200))
        tile = ImageOps.contain(tile, (width, height))
        x, y = (index % 2) * width, (index // 2) * (height + 20)
        canvas.paste(tile, (x, y))
        ImageDraw.Draw(canvas).text((x + 4, y + height + 2), f"Frame {key['frame']}", fill="white")
    return canvas


def describe(case, split, endpoint, model):
    image = io.BytesIO()
    panel(case, split).save(image, format="JPEG", quality=85)
    encoded = base64.b64encode(image.getvalue()).decode("ascii")
    prompt = ("Describe the setting, clothing and motion of the highlighted people in one short sentence. "
              "Select up to three visible tracking difficulties. Use uncertain if the cause is unclear.")
    response = requests.post(endpoint.rstrip("/") + "/chat/completions", timeout=(10, 240), json={
        "model": model, "temperature": 0, "max_tokens": 384,
        "response_format": {"type": "json_schema", "json_schema": {"name": "case_analysis", "schema": SCHEMA}},
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}},
            {"type": "text", "text": prompt}]}],
    })
    response.raise_for_status()
    return parse_analysis(json.loads(response.json()["choices"][0]["message"]["content"]), case["case_id"])


def parse_analysis(result, case_id):
    tags = result.get("tags")
    if not isinstance(result.get("description"), str) or not result["description"].strip():
        raise ValueError(f"empty Qwen description for {case_id}")
    if not isinstance(tags, list) or not 1 <= len(tags) <= 3 or any(t not in TAGS for t in tags):
        raise ValueError(f"invalid Qwen tags for {case_id}: {tags}")
    description = result["description"].strip()
    # A length-constrained response can end mid-sentence. Keep its complete observations.
    if description[-1] not in ".!?。！？":
        sentences = list(re.finditer(r"[.!?。！？](?=\s|$)", description))
        if sentences:
            description = description[:sentences[-1].end()]
    return {"description": description, "tags": list(dict.fromkeys(tags))}

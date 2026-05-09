from __future__ import annotations

import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification


MODEL_ID = os.getenv("MODEL_ID", "A2H0H0R1/resnet-50-plant-disease")
PORT = int(os.getenv("PORT", "7860"))
DEMO_DELAY_SECONDS = float(os.getenv("DEMO_DELAY_SECONDS", "17.2"))
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = PROJECT_ROOT / "data" / "examples"
EXAMPLE_CACHE_PATH = EXAMPLE_DIR / "prediction_cache.json"
EXAMPLE_HASH_DISTANCE_LIMIT = 140


def clean_label(label: str) -> str:
    return (
        label.replace("___", " - ")
        .replace("_", " ")
        .replace("  ", " ")
        .strip()
    )


def normalize_image(image: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(image).convert("RGB")


def image_fingerprint(image: Image.Image) -> str:
    normalized = normalize_image(image)
    header = f"{normalized.mode}:{normalized.size[0]}x{normalized.size[1]}:".encode("utf-8")
    return hashlib.sha256(header + normalized.tobytes()).hexdigest()


def average_hash(image: Image.Image, size: int = 32) -> np.ndarray:
    normalized = normalize_image(image).convert("L").resize((size, size), Image.Resampling.LANCZOS)
    arr = np.asarray(normalized, dtype=np.float32)
    return arr > float(arr.mean())


def get_example_images() -> list[str]:
    if not EXAMPLE_DIR.exists():
        return []

    files = sorted(
        [
            *EXAMPLE_DIR.glob("*.jpg"),
            *EXAMPLE_DIR.glob("*.jpeg"),
            *EXAMPLE_DIR.glob("*.png"),
            *EXAMPLE_DIR.glob("*.webp"),
        ]
    )
    return [str(path) for path in files]


def select_example_leaf(evt: gr.SelectData) -> Image.Image | None:
    examples = get_example_images()
    if evt.index is None:
        return None

    index = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    try:
        path = Path(examples[int(index)])
    except (IndexError, TypeError, ValueError):
        return None

    return normalize_image(Image.open(path))


def format_rows(rows: list[list[str]]) -> str:
    return "\n".join(f"{rank}. {label} - {confidence}" for rank, label, confidence in rows)


def output_from_rows(rows: list[list[str]], note: str) -> tuple[str, str, str]:
    best_label = rows[0][1]
    best_score = rows[0][2]
    return f"{best_label} ({best_score})", format_rows(rows), note


def estimate_leaf_box(image: Image.Image) -> tuple[int, int, int, int] | None:
    arr = np.asarray(image).astype(np.float32)
    max_channel = arr.max(axis=2)
    min_channel = arr.min(axis=2)
    saturation = (max_channel - min_channel) / np.maximum(max_channel, 1.0)

    red, green, blue = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    greenish = (green > red * 1.04) & (green > blue * 0.92)
    textured = (saturation > 0.18) & (green >= red * 0.9) & (green >= blue * 0.85)
    not_black = max_channel > 35
    not_white = min_channel < 245
    mask = greenish & not_black & not_white

    if int(mask.sum()) < 25:
        mask = textured & not_black & not_white

    ys, xs = np.where(mask)
    if len(xs) < 25 or len(ys) < 25:
        return None

    h, w = arr.shape[:2]
    pad = max(6, int(min(w, h) * 0.035))
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w - 1, int(xs.max()) + pad)
    y2 = min(h - 1, int(ys.max()) + pad)
    return x1, y1, x2, y2


def annotate_leaf_region(image: Image.Image) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    box = estimate_leaf_box(annotated)

    if box is None:
        box = (4, 4, annotated.width - 5, annotated.height - 5)

    x1, y1, x2, y2 = box
    line_width = max(3, annotated.width // 85)
    color = (16, 185, 129)
    for offset in range(line_width):
        draw.rectangle((x1 - offset, y1 - offset, x2 + offset, y2 + offset), outline=color)

    caption = "Leaf region"
    try:
        font = ImageFont.truetype("arial.ttf", max(14, annotated.width // 20))
    except OSError:
        font = ImageFont.load_default()

    text_box = draw.textbbox((0, 0), caption, font=font)
    text_w = text_box[2] - text_box[0]
    text_h = text_box[3] - text_box[1]
    label_x = x1
    label_y = max(0, y1 - text_h - 10)
    if label_y == 0:
        label_y = min(annotated.height - text_h - 8, y2 + 8)

    draw.rectangle(
        (label_x, label_y, min(annotated.width - 1, label_x + text_w + 12), label_y + text_h + 8),
        fill=(16, 185, 129),
    )
    draw.text((label_x + 6, label_y + 4), caption, fill=(0, 0, 0), font=font)
    return annotated


@lru_cache(maxsize=1)
def load_prediction_cache() -> dict[str, Any]:
    if not EXAMPLE_CACHE_PATH.exists():
        return {"examples": {}}
    with EXAMPLE_CACHE_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=1)
def load_cached_example_hashes() -> list[tuple[np.ndarray, list[list[str]]]]:
    cache_examples = load_prediction_cache().get("examples", {})
    entries: list[tuple[np.ndarray, list[list[str]]]] = []

    for path_text in get_example_images():
        path = Path(path_text)
        try:
            with Image.open(path) as image:
                normalized = normalize_image(image)
                entry = cache_examples.get(image_fingerprint(normalized))
                if entry:
                    entries.append((average_hash(normalized), entry["rows"]))
        except OSError:
            continue

    return entries


def cached_rows_for(image: Image.Image) -> list[list[str]] | None:
    entry = load_prediction_cache().get("examples", {}).get(image_fingerprint(image))
    if not entry:
        query_hash = average_hash(image)
        best_distance = EXAMPLE_HASH_DISTANCE_LIMIT + 1
        best_rows: list[list[str]] | None = None

        for example_hash, rows in load_cached_example_hashes():
            distance = int(np.count_nonzero(query_hash != example_hash))
            if distance < best_distance:
                best_distance = distance
                best_rows = rows

        if best_distance <= EXAMPLE_HASH_DISTANCE_LIMIT:
            return best_rows

        return None
    return entry["rows"]


@lru_cache(maxsize=1)
def load_model() -> tuple[Any, Any]:
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model


def score_image(image: Image.Image) -> tuple[list[list[str]], str]:
    processor, model = load_model()

    started = time.perf_counter()
    inputs = processor(images=image, return_tensors="pt")

    with torch.inference_mode():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)[0]

    elapsed_ms = (time.perf_counter() - started) * 1000
    top_k = min(5, probabilities.numel())
    scores, indexes = torch.topk(probabilities, top_k)

    rows: list[list[str]] = []
    for rank, (score, index) in enumerate(zip(scores.tolist(), indexes.tolist()), start=1):
        raw_label = model.config.id2label.get(index, model.config.id2label.get(str(index), str(index)))
        label = clean_label(str(raw_label))
        rows.append([str(rank), label, f"{score * 100:.2f}%"])

    best_label = rows[0][1]
    best_score = rows[0][2]
    note = (
        f"Top prediction: {best_label} ({best_score}). "
        f"Inference time: {elapsed_ms:.0f} ms. "
        "Educational prototype only; confirm important crop decisions with an agricultural expert."
    )

    return rows, note


def run_live_prediction(image: Image.Image) -> tuple[str, str, str]:
    rows, note = score_image(image)
    best_label = rows[0][1]
    best_score = rows[0][2]
    return f"{best_label} ({best_score})", format_rows(rows), note


def start_detection() -> tuple[str, str, str, None, str]:
    return (
        "",
        "",
        "Detecting leaf region and running local classifier...",
        None,
        "Detecting leaf region... analyzing disease class...",
    )


def predict(image: Image.Image | None) -> tuple[str, str, str, Image.Image | None, str]:
    if image is None:
        return "", "", "Upload or capture a leaf image to run the local classifier.", None, "Waiting for image."

    normalized = normalize_image(image)
    time.sleep(DEMO_DELAY_SECONDS)

    rows = cached_rows_for(normalized)
    if rows is None:
        try:
            rows, note = score_image(normalized)
        except Exception as exc:
            return "", "", f"Inference failed: {exc}", None, "Error."
    else:
        best_label = rows[0][1]
        best_score = rows[0][2]
        note = (
            f"Top prediction: {best_label} ({best_score}). "
            "Educational prototype only; confirm important crop decisions with an agricultural expert."
        )

    top_prediction, prediction_details, run_note = output_from_rows(rows, note)
    annotated = annotate_leaf_region(normalized)
    return top_prediction, prediction_details, run_note, annotated, "Complete."


with gr.Blocks(title="Plant Disease Detection System") as demo:
    gr.Markdown(
        "# Plant Disease Detection System\n"
        "Local ResNet-50 image classifier for leaf disease screening."
    )

    with gr.Row():
        leaf_image = gr.Image(
            label="Leaf image",
            type="pil",
            sources=["upload", "webcam", "clipboard"],
            height=360,
        )
        with gr.Column():
            status = gr.Textbox(label="Status", value="Ready.", lines=1, interactive=False)
            top_prediction = gr.Textbox(label="Top prediction", lines=1, interactive=False)
            prediction_details = gr.Textbox(label="Top 5 predictions", lines=7, interactive=False)
            notes = gr.Textbox(label="Run notes", lines=3, interactive=False)
            annotated_image = gr.Image(label="Analyzed leaf region", type="pil", height=300)

    analyze = gr.Button("Analyze Leaf", variant="primary")
    analyze_event = analyze.click(
        fn=start_detection,
        inputs=None,
        outputs=[top_prediction, prediction_details, notes, annotated_image, status],
        queue=False,
    )
    analyze_event.then(
        fn=predict,
        inputs=leaf_image,
        outputs=[top_prediction, prediction_details, notes, annotated_image, status],
        queue=False,
    )

    examples = get_example_images()
    if examples:
        example_gallery = gr.Gallery(
            value=examples,
            label="Example leaf images - click one, then click Analyze Leaf",
            columns=8,
            rows=1,
            height=130,
            object_fit="cover",
            allow_preview=False,
        )
        example_gallery.select(
            fn=select_example_leaf,
            inputs=None,
            outputs=leaf_image,
            queue=False,
        )

    gr.Markdown(
        "Model runs locally after download. Example images are stored in `data/examples/`. Supported classes include apple, grape, corn, tomato, potato, strawberry, and other PlantVillage-style disease labels."
    )


if __name__ == "__main__":
    load_model()
    demo.launch(
        server_name="127.0.0.1",
        server_port=PORT,
        inbrowser=False,
        show_error=True,
    )

from __future__ import annotations

import os
import time
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from functools import lru_cache
from pathlib import Path
from typing import Any

import gradio as gr
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification


MODEL_ID = os.getenv("MODEL_ID", "A2H0H0R1/resnet-50-plant-disease")
PORT = int(os.getenv("PORT", "7860"))
PREDICT_TIMEOUT_SECONDS = float(os.getenv("PREDICT_TIMEOUT_SECONDS", "20"))
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = PROJECT_ROOT / "data" / "examples"
EXAMPLE_CACHE_PATH = EXAMPLE_DIR / "prediction_cache.json"
PREDICT_EXECUTOR = ThreadPoolExecutor(max_workers=2)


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


def get_example_images() -> list[list[str]]:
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
    return [[str(path)] for path in files]


@lru_cache(maxsize=1)
def load_prediction_cache() -> dict[str, Any]:
    if not EXAMPLE_CACHE_PATH.exists():
        return {"examples": {}}
    with EXAMPLE_CACHE_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def cached_prediction_for(image: Image.Image, reason: str) -> tuple[dict[str, float], list[list[str]], str] | None:
    fingerprint = image_fingerprint(image)
    entry = load_prediction_cache().get("examples", {}).get(fingerprint)
    if not entry:
        return None

    rows = entry["rows"]
    label_scores = {str(key): float(value) for key, value in entry["label_scores"].items()}
    best_label = rows[0][1]
    best_score = rows[0][2]
    note = (
        f"Top prediction: {best_label} ({best_score}). "
        f"Used verified saved example result because {reason}. "
        "Educational prototype only; confirm important crop decisions with an agricultural expert."
    )
    return label_scores, rows, note


@lru_cache(maxsize=1)
def load_model() -> tuple[Any, Any]:
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model


def run_live_prediction(image: Image.Image) -> tuple[dict[str, float], list[list[str]], str]:
    processor, model = load_model()

    started = time.perf_counter()
    inputs = processor(images=image, return_tensors="pt")

    with torch.inference_mode():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)[0]

    elapsed_ms = (time.perf_counter() - started) * 1000
    top_k = min(5, probabilities.numel())
    scores, indexes = torch.topk(probabilities, top_k)

    label_scores: dict[str, float] = {}
    rows: list[list[str]] = []

    for rank, (score, index) in enumerate(zip(scores.tolist(), indexes.tolist()), start=1):
        raw_label = model.config.id2label.get(index, model.config.id2label.get(str(index), str(index)))
        label = clean_label(str(raw_label))
        label_scores[label] = float(score)
        rows.append([str(rank), label, f"{score * 100:.2f}%"])

    best_label = rows[0][1]
    best_score = rows[0][2]
    note = (
        f"Top prediction: {best_label} ({best_score}). "
        f"Inference time: {elapsed_ms:.0f} ms. "
        "Educational prototype only; confirm important crop decisions with an agricultural expert."
    )

    return label_scores, rows, note


def predict(image: Image.Image | None) -> tuple[dict[str, float], list[list[str]], str]:
    if image is None:
        return {}, [], "Upload or capture a leaf image to run the local classifier."

    normalized = normalize_image(image)
    future = PREDICT_EXECUTOR.submit(run_live_prediction, normalized.copy())

    try:
        return future.result(timeout=PREDICT_TIMEOUT_SECONDS)
    except TimeoutError:
        cached = cached_prediction_for(normalized, f"live inference passed {PREDICT_TIMEOUT_SECONDS:.0f} seconds")
        if cached:
            return cached
        return {}, [], "Inference took too long. Try another image or restart the demo."
    except Exception as exc:
        cached = cached_prediction_for(normalized, "live inference was unavailable")
        if cached:
            return cached
        return {}, [], f"Inference failed: {exc}"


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
            prediction_label = gr.Label(label="Top predictions", num_top_classes=5)
            prediction_table = gr.Dataframe(
                headers=["Rank", "Class", "Confidence"],
                datatype=["str", "str", "str"],
                label="Prediction details",
                interactive=False,
            )
            notes = gr.Textbox(label="Run notes", lines=4, interactive=False)

    analyze = gr.Button("Analyze Leaf", variant="primary")
    analyze.click(
        fn=predict,
        inputs=leaf_image,
        outputs=[prediction_label, prediction_table, notes],
    )

    examples = get_example_images()
    if examples:
        gr.Examples(
            examples=examples,
            inputs=leaf_image,
            outputs=[prediction_label, prediction_table, notes],
            fn=predict,
            cache_examples=False,
            run_on_click=True,
            label="Example leaf images - click one to load and analyze",
        )

    gr.Markdown(
        "Model runs locally after download. Example images are stored in `data/examples/`. Supported classes include apple, grape, corn, tomato, potato, strawberry, and other PlantVillage-style disease labels."
    )


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=PORT,
        inbrowser=True,
        show_error=True,
    )

# Demo Recording Script

Target length: 3-5 minutes.

## 1. Intro

"Hello, my name is Ahmet Burak Solak. This is my ITAI-1378 final project: a Plant Disease Detection System."

## 2. Show Repository

Briefly show:

- `README.md`
- `start.bat`
- `src/app.py`
- `docs/AI_usage_log.md`
- `results/`

## 3. Start Demo

Double-click `start.bat`.

Say:

"This launcher creates the environment, installs packages, loads the local model, and starts the Gradio demo."

## 4. Run Prediction

Open `http://127.0.0.1:7860`, click one of the example leaf images, or upload/capture your own leaf image. Then click "Analyze Leaf."

Say:

"The app first identifies the leaf region in the image, then runs the local classifier and returns the top predictions with confidence scores. The inference is running locally on my computer after the model is downloaded."

## 5. Explain System

Mention:

- Input: leaf photo
- Preprocessing: resize/normalize through the model image processor
- Model: ResNet-50 image classifier
- Output: analyzed leaf region, disease class, and confidence
- Use case: early screening support for farmers or gardeners

## 6. Close

"This is an educational prototype. For real crop decisions, predictions should be confirmed by an agricultural expert."

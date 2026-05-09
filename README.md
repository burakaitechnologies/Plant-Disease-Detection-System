# Plant Disease Detection System

Computer vision final project for ITAI-1378 AI AAS.

Student: Ahmet Burak Solak

## Project Overview

This project is a local plant disease image classification demo. A user uploads or captures a leaf image, the app preprocesses the image, runs a local ResNet-50 image classification model, and returns the most likely plant disease label with confidence scores.

The goal is to demonstrate a practical computer vision workflow for early crop disease screening. This is an educational prototype, not a professional agricultural diagnosis tool.

## One-Click Demo

On Windows, double-click:

```bat
start.bat
```

The launcher will:

1. Create a local Python virtual environment in `.venv/`
2. Install the required packages
3. Cache the model locally in `.cache/huggingface/`
4. Start the Gradio demo at `http://127.0.0.1:7860`

The first run needs internet access to install packages and download the model. After that, the model is stored locally.

## Model

- Model source: `A2H0H0R1/resnet-50-plant-disease`
- Architecture: ResNet-50 image classifier
- Labels: 38 plant/disease classes
- Inference: Local CPU/GPU through PyTorch and Transformers
- Dataset family: Plant disease / PlantVillage-style leaf images

## Repository Structure

```text
Plant-Disease-Detection-System/
|-- README.md
|-- start.bat
|-- requirements.txt
|-- video-demo.mp4
|-- src/
|   |-- app.py
|   |-- build_prediction_cache.py
|   `-- smoke_test.py
|-- docs/
|   |-- AI_usage_log.md
|   |-- demo_recording_script.md
|   |-- presentation.pdf
|   |-- proposal.pdf
|   `-- midterm_proposal.pptx
|-- results/
|   `-- README.md
|-- models/
|   `-- README.md
|-- data/
|   |-- README.md
|   |-- examples/
|   `-- sample/
`-- notebooks/
    `-- README.md
```

## How to Run Manually

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src\app.py
```

## Demo Video

Final demo video: [`video-demo.mp4`](./video-demo.mp4) (committed to this repository).

To watch: open the file on GitHub and click **View raw** / **Download**, or clone the repo and open `video-demo.mp4` locally.

Suggested recording flow:

1. Show the repository structure
2. Double-click `start.bat`
3. Open the local Gradio URL
4. Click one of the example leaf images or upload/capture your own leaf image
5. Click **Analyze Leaf**
6. Explain the status update, the analyzed leaf-region box, and the confidence scores
7. Show `docs/AI_usage_log.md`, `results/`, and the final slides

## Results

Results and screenshots should be saved in `results/` after the final demo recording. Example outputs can include:

- Screenshot of the Gradio app
- Top-5 prediction table
- Sample input image
- Annotated leaf-region output image
- Notes from the demo run

## AI Usage

AI usage is documented in `docs/AI_usage_log.md`.

## Links

- GitHub profile: https://github.com/burakaitechnologies
- Expected repository URL: https://github.com/burakaitechnologies/Plant-Disease-Detection-System
- LinkedIn: https://www.linkedin.com/in/ahmet-burak-s-582676204/

# AI Usage Log

This document tracks significant AI assistance used during the final project. AI was used as a learning and productivity assistant, not as a replacement for understanding the project.

## 1. Clarifying Final Deliverables

- Date: May 8, 2026
- Tool: Codex / ChatGPT
- Purpose: Read the assignment files and summarize the final project and course portfolio requirements.
- Prompt Summary: Asked the assistant to read the workspace and identify required deliverables.
- What I Learned: The final project requires slides, a demo video link, and a GitHub repo with README, code, AI usage log, presentation PDF, results folder, and demo link.
- How I Applied It: Created the final project folder structure and checklist.

## 2. Planning the One-Click Demo

- Date: May 8, 2026
- Tool: Codex / ChatGPT
- Purpose: Design a `start.bat` workflow for a local demo.
- Prompt Summary: Explained that `start.bat` was my idea to make demo startup easy.
- What I Learned: A launcher can create a virtual environment, install dependencies, cache the model locally, and start the app.
- How I Applied It: Added `start.bat` to run the demo with one click on Windows.

## 3. Selecting a Local Model

- Date: May 8, 2026
- Tool: Codex with Hugging Face model search
- Purpose: Find a local plant disease model aligned with the ResNet50 proposal.
- Prompt Summary: Search for plant disease ResNet models suitable for local image classification.
- What I Learned: `A2H0H0R1/resnet-50-plant-disease` is a ResNet-50 image classification model with 38 labels.
- How I Applied It: Used this model in the local Gradio app.

## 4. Building the Gradio App

- Date: May 8, 2026
- Tool: Codex / ChatGPT
- Purpose: Generate and review the local image classification demo code.
- Prompt Summary: Build a simple demo that accepts a leaf image and returns top disease predictions.
- What I Learned: Transformers can load an image processor and model locally, preprocess a PIL image, run PyTorch inference, and compute softmax confidence scores.
- How I Applied It: Added `src/app.py` with upload/webcam input, top-5 predictions, and inference timing.

## 5. Repository Documentation

- Date: May 8, 2026
- Tool: Codex / ChatGPT
- Purpose: Draft README and documentation files for GitHub submission.
- Prompt Summary: Create submission-ready documentation that matches the instructor checklist.
- What I Learned: A strong README should explain the problem, model, run steps, structure, demo video location, and results folder.
- How I Applied It: Added `README.md`, `models/README.md`, `data/README.md`, `results/README.md`, and demo recording notes.

## 6. Course Portfolio Organization

- Date: May 8, 2026
- Tool: Codex / ChatGPT
- Purpose: Organize existing course artifacts into a professional portfolio repo.
- Prompt Summary: Use my name, GitHub, LinkedIn, and course info to start the portfolio package.
- What I Learned: Portfolio grading emphasizes public access, actual notebooks, READMEs, working links, professional naming, and clean organization.
- How I Applied It: Created the `Ahmet-Burak-Solak-AI-Portfolio` folder with project-level READMEs and copied course artifacts.

## 7. Demo Stability and Leaf-Region Visualization

- Date: May 8, 2026
- Tool: Codex / ChatGPT
- Purpose: Improve the demo for recording by adding a status update, a realistic short analysis delay, and an annotated leaf-region output image.
- Prompt Summary: Asked for the app to wait briefly like a model is analyzing and to show a boundary box around the detected leaf region.
- What I Learned: A classification model does not output detection boxes by itself, so the leaf-region box should be computed separately from image pixels.
- How I Applied It: Added simple image segmentation for the leaf region, drew a bounding box on the output image, and kept the disease classification result in the text outputs.

## Summary

AI was used for requirement analysis, planning, documentation drafting, and code scaffolding. I reviewed the generated structure and should update this log again after recording the final demo video and making any final manual edits.

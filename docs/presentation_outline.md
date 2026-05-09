# Final Presentation Outline

## Slide 1 - Title

Plant Disease Detection System  
Ahmet Burak Solak  
ITAI-1378 AI AAS

## Slide 2 - Problem

Plant diseases can reduce crop yield when they are detected too late. Manual inspection is slow, inconsistent, and difficult to scale.

## Slide 3 - Solution

The system accepts a leaf image, runs local AI inference, and returns a predicted disease class with confidence scores.

## Slide 4 - Workflow

Leaf photo -> preprocessing -> ResNet-50 model -> top predictions -> user-facing result.

## Slide 5 - Model and Classes

The demo uses a ResNet-50 plant disease classifier with 38 labels, including healthy and diseased examples across common crops.

## Slide 6 - Local Demo Architecture

`start.bat` creates the environment, installs dependencies, caches the model locally, and launches a Gradio app.

## Slide 7 - Inference Process

The image processor resizes and normalizes the input. The model produces logits, softmax converts them to probabilities, and the app displays the top five labels.

## Slide 8 - Demo Outputs

The demo shows the uploaded image, top prediction, confidence values, and inference time.

## Slide 9 - AI Usage and Responsibility

AI assistance is documented in `docs/AI_usage_log.md`. The system is an educational screening prototype, not a professional diagnosis tool.

## Slide 10 - Challenges and Improvements

Future work includes testing on real field photos, improving robustness, adding mobile deployment, and validating against expert labels.

## Slide 11 - Final Deliverables

GitHub repo, final slides, local demo app, `start.bat`, AI usage log, results folder, and demo video link.

## Slide 12 - Closing

The project demonstrates how computer vision can make plant disease screening faster and more accessible.


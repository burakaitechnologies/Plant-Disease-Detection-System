# Models

The demo uses a local Hugging Face cache instead of committing large model files to GitHub.

Default model:

- `A2H0H0R1/resnet-50-plant-disease`
- ResNet-50 image classifier
- 38 plant disease labels

When `start.bat` runs for the first time, the model downloads into:

```text
.cache/huggingface/
```

That cache folder is ignored by Git because model weights are large.


# Data

The full PlantVillage-style dataset is not included in this repository because public datasets can be large and should not be re-uploaded to GitHub.

For this final demo, users can click one of the included examples in the Gradio interface or upload their own leaf image.

## Dataset Notes

- Dataset type: labeled plant leaf images
- Typical source: PlantVillage / plant disease image classification datasets
- Task: image classification
- Example classes: apple scab, black rot, cedar apple rust, healthy leaves, tomato diseases, grape diseases, corn diseases, potato diseases

## Sample Folder

`data/sample/synthetic_leaf_smoke_test.png` is a simple generated image used only to verify that the app accepts image input and runs inference. For the final video, use a real leaf photo if possible.

## Example Folder

`data/examples/` contains real leaf images downloaded from the Hugging Face Dataset Viewer API for `A2H0H0R1/plant-disease`. These images appear as clickable examples in the Gradio frontend. Click an example, then click **Analyze Leaf**.

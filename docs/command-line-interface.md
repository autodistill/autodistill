You can use Autodistill with a command line interface (CLI). 

The CLI allows you to run inference on a model or auto-label a folder of imageswihout writing a labeling script.

## Installation

To install the CLI, install the Autodistill Python package:

```bash
pip install autodistill
```

The CLI accepts several arguments:

- `images`: The path to the folder of images you want to label.
- `--base`: The base model you want to use for labeling. This can be any model from the [Autodistill Model Zoo](/model-zoo).
- `--target`: The target model you want to use to train a model with your labeled dataset.
- `--ontology`: The ontology you want to use for labeling. This must be a mapping of text prompts to send to a model to the label you want to save in your dataset. For example, `{"acoustic guitar": "guitar"}` will send the text prompt `acoustic guitar` to the model, then save the label as `guitar` in your dataset.
- `--output`: The path to the folder where you want to save your labeled dataset.

Here is an example:

```bash
autodistill images --base="grounding_dino" --target="yolov8" --ontology '{"prompt": "label"}' --output="./dataset"
```

This command labels the `.jpg` images in `images` with Grounding DINO and uses the labeled images to train a YOLOv8 model. Grounding DINO uses the "prompt" to identify objects and saves them as "label" in `dataset`. You can specify as many prompts and labels as you want.

To label a directory of PNG images, add `--extension .png`. You can omit the leading dot and write `--extension png`.

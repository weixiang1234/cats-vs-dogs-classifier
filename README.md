# Cats vs Dogs

Drop a pet photo into your browser or try one of four examples to see a prediction and both class scores. The local Flask app processes photos in memory and works offline after setup.

![The running app classifies a golden retriever as a dog and displays both scores](docs/preview.webp)

## Run locally

On Linux with Python 3.12 and `venv`, install the CPU build of PyTorch and the other dependencies in `.venv`.

```sh
sh setup.sh
```

**Train once if you don’t have a checkpoint.** Weights are excluded from the repository. Training downloads [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) and the ImageNet weights (about 860 MB), then saves the model to `~/.cache/cats-vs-dogs/resnet18.safetensors`.

```sh
.venv/bin/python -m classifier.train
```

**Start the app** with your saved model.

```sh
.venv/bin/python app.py
```

Open [127.0.0.1:8000](http://127.0.0.1:8000). Choose a still JPEG, PNG or WebP of one pet, up to 10 MB and 24 megapixels.

For JSON output, use the command line. Both interfaces accept `--weights PATH` for a checkpoint saved elsewhere.

```sh
.venv/bin/python -m classifier.predict static/examples/tabby.jpg
```

## How it works

The app corrects orientation, converts to RGB, resizes to 224 × 224 pixels, scales values to 0–1 and normalizes each channel using ImageNet statistics.

An ImageNet-pretrained ResNet-18 extracts 512 features. The model uses transfer learning to fit a new single-output layer on pet photos, then fine-tunes that layer and the final residual stage together.

A sigmoid converts the output to a dog score. A score of 50% or higher predicts dog. The cat score is the remainder. The model always picks one, even for unrelated images.

[Model, dataset and asset credits](NOTICE.md)

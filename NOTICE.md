# Credits and usage terms

## Model and training images

- [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) by O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar, *Cats and Dogs* (2012). The publisher lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The original photographers retain copyright. Training uses the species labels, splits the public training set, and resizes and normalizes the photos in memory.
- [ResNet](https://arxiv.org/abs/1512.03385) by K. He, X. Zhang, S. Ren and J. Sun. TorchVision provides the model implementation and Oxford-IIIT Pet loader under the [BSD 3-Clause License](https://github.com/pytorch/vision/blob/main/LICENSE). Training starts from TorchVision’s [ResNet-18 IMAGENET1K_V1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) weights (`resnet18-f37072fd.pth`), replaces the final layer and fine-tunes the last residual stage.

The repository excludes the training data and both sets of weights. Permission to redistribute the ImageNet weights or the fine-tuned checkpoint has not been established. See [TorchVision’s pretrained model notice](https://github.com/pytorch/vision#pre-trained-model-license) and the dataset terms above. Dependency licenses apply separately.

## Example photos

These four photos from Wikimedia Commons are dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). They appear in the interface and [screenshot](docs/preview.webp) and serve as integration checks.

| File in `static/examples/` | Photograph | Creator |
| --- | --- | --- |
| `tabby.jpg` | [Orange tabby cat](https://commons.wikimedia.org/wiki/File:Orange_tabby_cat-932269.jpg) | Leroy_Skalstad |
| `retriever.jpg` | [Golden retriever](https://commons.wikimedia.org/wiki/File:Golden-retriever-1827903_1920.jpg) | RetyiRetyi |
| `grey.jpg` | [Portrait of a cat](https://commons.wikimedia.org/wiki/File:Portrait_of_a_cat1.jpg) | Pavel Kovalev |
| `collie.jpg` | [Border collie at the beach](https://commons.wikimedia.org/wiki/File:Border-collie-dog-1365525954Aa6.jpg) | Karen Arnold |

## Interface

[Bricolage Grotesque](https://fontsource.org/fonts/bricolage-grotesque) is copyright 2022 The Bricolage Grotesque Project Authors. The Latin variable font is included under the [SIL Open Font License 1.1](static/fonts/OFL.txt).

The [cat and dog illustration](static/pets.webp) was generated for this interface with OpenAI ImageGen. It is decorative and is excluded from training and evaluation.

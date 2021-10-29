# timm-sequence-net
Extension of PyTorch Image Models (https://github.com/rwightman/pytorch-image-models ).

- [Introduction](#introduction)
- [TODO](#todo)
- [Train, Validation, Inference Scripts](#train-validation-inference-scripts)
- [Licenses](#licenses)
- [Citing](#citing)

## Introduction
Py**T**orch **Im**age **M**odels **S**equence **N**et (`timmsn`) is a an extension of PyTorch Image Models (https://github.com/rwightman/pytorch-image-models ).
Its purpose is to extend all the wonderful parts of PyTorch Image Models to work similar to SequenceNet.
SequenceNet is the internal name of a package I built to perform classification of sequences, such as dates, names, etc., i.e. where not one but multiple elements (in a "sequence") are present on an image.
I realized that integrating SequenceNet with PyTorch Image Models would be a significant benefit, and later realized directly extending PyTorch Image Models would be even better.
This was the start of PyTorch Image Models Sequence Net.

Most of what `timmsn` is able to do, it is able to do by relying on PyTorch Image Models.
Thanks to Ross Wightman and all the contributors of PyTorch Image Models for their amazing work.

PyTorch Image Models Sequence Net is at a very early stage in development and is under heavy development.
Changed which are not backward compatible are to be expected.

## TODO

- [ ] Prediction/Inference: Need to grab part of the PredictDataset code.
- [ ] Models: Proper integration is not trivial, as just changing the last layer to, e.g., SequenceEstimator is likely not optimal for all models: Probably not good for ViTs, that might require class token for each sequence element.
- [ ] Augmentation: Several data augmentation techniques/regularizations need to be changed, such as MixUp. These can potentially be changed, i.e. MixUp seperately for each element of sequence.
- [ ] Structuring: Consider moving a lot of argparse, setup, etc. code to somewhere - maybe even in `timmsn`. This also leaves train, test, etc. script more similar to PyTorch Image Models.
- [ ] Parsers: Allow for .csv or similar, where one column of each element in sequence, as labels.
- [ ] Experiments with initial transform as ResizePad, or other method to handler images of very different aspect ratios.

## Train, Validation, Inference Scripts
TODO.

## Licenses

### Code
TODO.

### Pretrained Weights
From PyTorch Image Models:
"So far all of the pretrained weights available here are pretrained on ImageNet with a select few that have some additional pretraining (see extra note below). ImageNet was released for non-commercial research purposes only (https://image-net.org/download). It's not clear what the implications of that are for the use of pretrained weights from that dataset. Any models I have trained with ImageNet are done for research purposes and one should assume that the original dataset license applies to the weights. It's best to seek legal advice if you intend to use the pretrained weights in a commercial product."

#### Pretrained on more than ImageNet
From PyTorch Image Models:
"Several weights included or references here were pretrained with proprietary datasets that I do not have access to. These include the Facebook WSL, SSL, SWSL ResNe(Xt) and the Google Noisy Student EfficientNet models. The Facebook models have an explicit non-commercial license (CC-BY-NC 4.0, https://github.com/facebookresearch/semi-supervised-ImageNet1K-models, https://github.com/facebookresearch/WSL-Images). The Google models do not appear to have any restriction beyond the Apache 2.0 license (and ImageNet concerns). In either case, you should contact Facebook or Google with any questions."

## Citing

Remember that the work of Ross Wightman, the author of PyTorch Image Models (https://github.com/rwightman/pytorch-image-models ), is what this repository relies on.
Consider if your citation should in fact be a citation of PyTorch Image Models.
If you want to cite this repository, you can use the BibTeX below.

### BibTeX

```bibtex
@misc{tsdj2021timmsn,
  author = {Torben Skov Dyg Johansen},
  title = {timm-sequence-net},
  year = {2021},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/TorbenSDJohansen/timm-sequence-net}}
}
```
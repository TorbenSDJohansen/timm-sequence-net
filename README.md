# timm-sequence-net
Extension of PyTorch Image Models (https://github.com/rwightman/pytorch-image-models ).

- [Introduction](#introduction)
- [TODO](#todo)
- [Installation](#installation)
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
Changes which are not backward compatible are to be expected.

## TODO

- [x] Prediction/Inference: Need to grab part of the PredictDataset code.
- [ ] Models: Proper integration is not trivial, as just changing the last layer to, e.g., SequenceEstimator is likely not optimal for all models: Probably not good for ViTs, that might require class token for each sequence element.
- [ ] Augmentation: Several data augmentation techniques/regularizations need to be changed, such as MixUp. These can potentially be changed, i.e. MixUp seperately for each element of sequence.
- [ ] Structuring: Consider moving a lot of argparse, setup, etc. code to somewhere - maybe even in `timmsn`. This also leaves train, test, etc. script more similar to PyTorch Image Models.
- [ ] Parsers: Allow for .csv or similar, where one column of each element in sequence, as labels.
- [ ] Experiments with initial transform as ResizePad, or other method to handle images of very different aspect ratios.
- [ ] Results for comparing/benchmarking models. Maybe suite of (b)datasets.
- [ ] Some way of making configs easily - maybe GUI for making those.
- [ ] Transfer learning from our datasets. Idea: Add new models with `timm` model registry, and then point to our weights. But maybe also simpler option, not relying on adding model to repository. Check if '--initial-checkpoint' can serve this purpose.

## Installation

After making sure all dependencies are installed, use the following code to install `timmsn`.
```
$ cd location/of/timm-sequence-net
$ pip install -e .
```

Note that `timmsn` is particularly useful with `bdatasets`.
To install it, use the following code:
```
$ cd location/of/bdatasets
$ pip install -e .
```

## Train, Validation, Inference Scripts
TODO.

## Licenses
See Pytorch Image Models: https://github.com/rwightman/pytorch-image-models#licenses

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
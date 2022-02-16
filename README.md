# timm-sequence-net
Extension of PyTorch Image Models (https://github.com/rwightman/pytorch-image-models ).

- [Introduction](#introduction)
- [Clone Repository and Prepare Environment](#clone-repository-and-prepare-environment)
- [TODO](#todo)
- [Train, Validation, Inference Scripts](#train-evaluation-prediction-scripts)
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

## Clone Repository and Prepare Environment
To get started, first clone the repository locally:
```
git clone https://github.com/TorbenSDJohansen/timm-sequence-net
```

Then prepare an environment (here using conda and the name `timmsn`):
```
conda create -n timmsn numpy pandas pillow scikit-learn tensorboard opencv matplotlib
conda activate timmsn
conda install pytorch=1.9 torchvision=0.10 torchaudio cudatoolkit=10.2 -c pytorch
pip install imutils timm
```

After making sure all dependencies are installed, use the following code to install `timmsn`.
```
pip install path/to/timm-sequence-net
```

Note that `timmsn` is particularly useful with `bdatasets`.
To install it, use the following code:
```
pip install path/to/bdatasets
```

## TODO

- [x] Prediction/Inference: Need to grab part of the PredictDataset code.
- [ ] Integrate formatters in timmsn.data.formatters
- [ ] Models: Proper integration is not trivial, as just changing the last layer to, e.g., SequenceEstimator is likely not optimal for all models: Probably not good for ViTs, that might require class token for each sequence element.
- [ ] Augmentation: Several data augmentation techniques/regularizations need to be changed, such as MixUp. These can potentially be changed, i.e. MixUp seperately for each element of sequence.
- [ ] Structuring: Consider moving a lot of argparse, setup, etc. code to somewhere - maybe even in `timmsn`. This also leaves train, test, etc. script more similar to PyTorch Image Models.
- [ ] Parsers: Allow for .csv or similar, where one column of each element in sequence, as labels.
- [ ] Experiments with initial transform as ResizePad, or other method to handle images of very different aspect ratios.
- [ ] Results for comparing/benchmarking models. Maybe suite of (b)datasets.
- [ ] Some way of making configs easily - maybe GUI for making those.
- [ ] Transfer learning from our datasets. Idea: Add new models with `timm` model registry, and then point to our weights. But maybe also simpler option, not relying on adding model to repository. Check if '--initial-checkpoint' can serve this purpose.
- [ ] Avoid double-loading weights when using pretrained and then overriding by checkpoint.
- [ ] Improve example cfgs, for example add the initial logging of images part.
- [ ] Change raw links to prettier format.
- [ ] Have --checkpoint serve as --resume when training if --resume not specified.
- [ ] Transfer learning experiments: Which learning rate, how many steps, disable weight decay, disable or lower other regularization, disable or lower augmentation? See EfficientNetV2 paper as starting point.
- [ ] (Maybe) Some of way controlling training length and potentially length of warmup by specifying number of steps. Not too difficult to do approximately, provided OK to use this only to implicitly control current epochs args. This is useful if using, e.g., fixed 10k steps TL settings.
- [ ] Make use of the args.yaml file in experiment folder for easily resuming training, evaluating, etc.
- [ ] Requirements file for installation.

## Train, Evaluation, Prediction Scripts
This repository also includes scripts for training models, evaluating models, and using models for prediction.
In all cases, there are many arguments and more arguments will be added over time.
Not all of them are particularly important but instead rather niche.
However, if you would like to see all arguments see `argparser.py` and the comments therein.

Rather than manually trying to set all arguments, it is recommended to use a configuration file, of which there are some useful examples in `./cfgs/`.
In that folder, it is explained how to use configuration files, and also which other arguments should be provided.
Before continuing, it is useful to read all the information in there.

Below it is shown (note that `bdatasets` is required for this) how to:
1) Train an EfficientNetV2-S on dates from Danish death certificates we labelled internally of the sequence DD-M-YYYY, using 5% of the training data for evaluation while training at resolution 160x352.
2) Evaluating the model on the corresponding test split.
3) Using the model to predict.
```
$ python train.py --dataset bdatasets.dc_manual_dates_ddmyyyy --bdatasets-evalset train-split-0.05 --input-size 3 160 352 --output Z:\faellesmappe\tsdj\SequenceNetV2-tutorial --experiment effnet-v2 --config cfgs/efficientnetv2_s.yaml
$ python evaluate.py --dataset bdatasets.dc_manual_dates_ddmyyyy --input-size 3 160 352 --output Z:\faellesmappe\tsdj\SequenceNetV2-tutorial --experiment effnet-v2 --config cfgs/efficientnetv2_s.yaml --checkpoint Z:\faellesmappe\tsdj\SequenceNetV2-tutorial\effnet-v2\last.pth.tar
$ python predict.py --dataset bdatasets.dc_manual_dates_ddmyyyy --input-size 3 160 352 --output Z:\faellesmappe\tsdj\SequenceNetV2-tutorial --experiment effnet-v2 --config cfgs/efficientnetv2_s.yaml --checkpoint Z:\faellesmappe\tsdj\SequenceNetV2-tutorial\effnet-v2\last.pth.tar
```

To resume training from a checkpoint, simply add `--resume path/to/checkpoint/name-of-checkpoint.pth.tar` to the training example above.

To evaluate the model just trained on another dataset (in this case dates form Danish death certificates labelled by the Danish National Archive; `bdatasets.dc_na_dates_ddmyyyy`), use the command below:
```
$ python evaluate.py --dataset bdatasets.dc_na_dates_ddmyyyy --input-size 3 160 352 --output Z:\faellesmappe\tsdj\SequenceNetV2-tutorial --experiment effnet-v2 --config cfgs/efficientnetv2_s.yaml --checkpoint Z:\faellesmappe\tsdj\SequenceNetV2-tutorial\effnet-v2\last.pth.tar
```
Note that this saves the evaluation output in the same output folder as the model.
See the comments in `./cfgs/` on how to change this, if desired.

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

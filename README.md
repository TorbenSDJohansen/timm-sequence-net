# timm-sequence-net
Extension of [PyTorch Image Models](https://github.com/huggingface/pytorch-image-models), with a focus on transcription of hand and/or machine written text.

- [Introduction](#introduction)
- [Clone Repository and Prepare Environment](#clone-repository-and-prepare-environment)
- [Train, Validation, Inference Scripts](#train-evaluation-prediction-scripts)
- [TODO](#todo)
- [License](#licenses)
- [Citing](#citing)

## Introduction
Py**T**orch **Im**age **M**odels **S**equence **N**et (`timmsn`) is a an extension of [PyTorch Image Models](https://github.com/huggingface/pytorch-image-models).
Its main purpose is to create a library for transcription of hand and/or machine written text from images.
The "**S**equence **N**et"-part of the name refers to the aim typically being to transcribe some sequence (e.g., a name or a date) from an image.

Most of what `timmsn` is able to do, it is able to do by relying on [PyTorch Image Models](https://github.com/huggingface/pytorch-image-models).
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
conda create -n timmsn python=3.11
conda activate timmsn
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c
conda install numpy pandas pillow scikit-learn opencv matplotlib pyyaml
pip install imutils timm
```

After making sure all dependencies are installed, use the following code to install `timmsn`.
```
pip install path/to/timm-sequence-net
```

Note that some options may require additional packages installed (such as `wandb`).

## Train, Evaluation, and Prediction Scripts
This repository includes scripts for [training](train.py) models, [evaluating](evaluate.py) models, and using models for [prediction](predict.py).
See [`argparser.py`](argparser.py) or use `python train.py -h` for a full list of options.
Note that [`cfgs/`](cfgs/) provides some default configuration files; you can specify using one of these with the option `--config cfgs/config.yaml`.

The following example deals with handwritten name transcription, using the [HANA Database](https://www.kaggle.com/datasets/sdusimonwittrock/hana-database) ([paper](https://www.sciencedirect.com/science/article/pii/S0014498322000511), [GitHub](https://github.com/TorbenSDJohansen/HANA)).
Simply download the database and run the following command to train a seq2seq ViT-based model to transcribe last names using 2x GPUs:
```
python -m torch.distributed.launch --nproc_per_node=2 train.py ^
--formatter lastword ^
--experiment EXPERIMENT-FOLDER-NAME ^
--output path/to/output/folder ^
--input-size 3 80 522 ^
--epochs 90 ^
--data_dir path/to/HANA/database ^
--dataset HANA ^
--config ./cfgs/deit3_b_s2s.yaml
```
The [configuration file used](cfgs/deit3_b_s2s.yaml) results in a [DeiT III](https://arxiv.org/abs/2204.07118)-based model (specifically, a ViT-B model pre-trained on IN21k -> IN1k) as the encoder and uses a transformer decoder to transcribe the content of the image.
Note that, by default, the test split of a dataset will be used to evaluate the model after each epoch.
To instead use, e.g., five percent of the training split, you can specify `--evalset train-split-0.05`.

Using a configuration file is not required and is only meant as a convinience.
The above model can also be created by directly specifying all arguments (e.g., `--classifier seq2seq_l3_h8_512`).

To evaluate the model on the test split run the following command:
```
python evaluate.py ^
--config path/to/output/folder/EXPERIMENT-FOLDER-NAME/args.yaml ^
--checkpoint path/to/output/folder/EXPERIMENT-FOLDER-NAME/last.pth.tar ^
--output path/to/eval/output
```

To use the model to transcribe images in some folder `path/to/new/images` run the following command:
```
python evaluate.py ^
--config path/to/output/folder/EXPERIMENT-FOLDER-NAME/args.yaml ^
--checkpoint path/to/output/folder/EXPERIMENT-FOLDER-NAME/last.pth.tar ^
--output path/to/transcription/output ^
--predict-folders path/to/new/images
```

## TODO

- [ ] Parsers: Allow for .csv or similar, where one column of each element in sequence, as labels.
- [ ] Results for comparing/benchmarking models. Maybe suite of (b)datasets.
- [ ] Transfer learning from our datasets. Idea: Add new models with `timm` model registry, and then point to our weights.
- [ ] Transfer learning experiments: Which learning rate, how many steps, disable weight decay, disable or lower other regularization, disable or lower augmentation? See EfficientNetV2 paper as starting point.
- [ ] (Maybe) Some of way controlling training length and potentially length of warmup by specifying number of steps. Not too difficult to do approximately, provided OK to use this only to implicitly control current epochs args. This is useful if using, e.g., fixed 10k steps TL settings.
- [ ] Consider if imutils is truly needed or can be removed. Believe only used in MontageMaker.
- [ ] Tests: (1) Losses, (2) formatters, (3) load data and check some, (4) ...
- [ ] (From BYU-packages) Add arg to control image file types and gracefully (adding .root attr) handle corrupt image files.

## License
The code is licensed under Apache 2.0.

## Citing
Note that much of this repository relies on work by Ross Wightman, the author of [PyTorch Image Models](https://github.com/huggingface/pytorch-image-models).
Consider if your citation should be a citation of PyTorch Image Models.
If you want to cite this repository, you can use the BibTeX below.

### BibTeX

```bibtex
@misc{tsdj2023timmsn,
  author = {Torben Skov Dyg Johansen},
  title = {timm-sequence-net},
  year = {2023},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/TorbenSDJohansen/timm-sequence-net}}
}
```

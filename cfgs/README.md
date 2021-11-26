# Configurations

This folder includes some configurations that may be useful for training models.
These can be used to override default values of arguments.
The default arguments are not particularly helpful, and so these configurations serve the purpose of useful default values.
To use one of the configuration files, use the argument `--config path/to/config/config.yaml`.
Note that not all required settings for training models are in these configuration files, as they differ from task to task.

Note that you do not have to specify arguments in the command line and can instead add them to a configuration file you create.
You can use the configuration files in here as a starting point: Copy them and modify them as needed.
Then use the argument `--config path/to/config/config.yaml` to use the new configuration file.

Note that arguments provided in the command line will always override those in a configuration file.

## Arguments

Below the arguments are discussed - both those required and the rest.

### Dataset

Most obviously, the required dataset for training the model is required.
This can be specified in different ways.
The suggested approach is the use of a SequenceNet-style dataset.
This is most easily done by using the `bdatasets` package.
See its documentation on how to add a dataset.

Once a dataset has been added, it can be accessed through the `--dataset` argument.
To use the dataset of dates from Danish death certificates we labelled internally of the sequence DD-M-YYYY, called dc_manual_dates_ddmyyyy, specify  `--dataset.dc_manual_dates_ddmyyyy`.

While training, evaluation is performed after each epoch.
When using  `bdatasets`, you can control what data to use for this purpose.
The default is to use the test data, which may not be the best split to use, especially if multiple runs are performed.
Thus you way want to use, e.g., 5% of the training data as the split for this.
This can be accomplished using the command `--bdatasets-evalset train-split-0.05`.

Note that if the number of classes is not specified as an argument, an attempt to resolve it using the dataset is tried.

Note that when using a `bdatasets` dataset and the formatter for the labels is not specified as an argument, an attempt to resolve it using the dataset is tried.

### Other required arguments

* `--num-classes`: For a sequence of three elements, the first two with five and the third with 11 options, use `--num-classes 5 5 11`. Will attempt to resolve if not provided.
* `--output`: The folder to store all output. You may want to run multiple experiments in one folder to, e.g., use multiple models.
* `--experiment`: A subfolder to store the specifics for this run. Will create experiment name based on date and model name if not specified.
* `--input-size`: The image size at which you want to train. If you want to train at 160x352, use `--input-size 3 160 352`.

When resuming training you also need to specify from which checkpoint.
* `--checkpoint`: The checkpoint to resume training from. 

### Other noteworthy arguments

* `--model`: Use this to experiment with other models. To see which models are available, use the `list_models()` function from `bdatasets`.
* `--batch-size`: Specify the batch size.
    * `--lr`: When changing the batch size, it is recommended to also change to learning rate. As a rule of thumb, double the learning rate when you double the batch size.
* `--epochs`: For very large datasets, the default number of epochs might be too large (and the other way around for small datasets). 
    * `--warmup-epochs`: If changing the number of epochs, you may also want to change the number of warmup epochs. For example, if training for very few epochs, using 10 for warmup might be too many. Consider lowering it in this case.

Finally, note that in some more niche cases, you may want to explicitly control the formatter.
An example of such a case is when you have trained a model on a dataset with sequence length <img src="https://render.githubusercontent.com/render/math?math=X"> and you then want to use it on a dataset with default formatter leading to a sequence length <img src="https://render.githubusercontent.com/render/math?math=Y">, <img src="https://render.githubusercontent.com/render/math?math=X\neq Y">.
You can then manually change it using the command below:
* `--bdatasets-formatter`: Specify the formatter to use for a `bdatasets` dataset. To see a list of available formatters, us the `list_formatters()` function from `bdatasets.formatters`.

### Remaining arguments

There are many arguments and arguments will be added over time.
Not all of them are particularly important but instead rather niche.
However, if you would like to see all arguments see `argparser.py` and the comments therein.

## Beyond training: Evalutation and prediction

Evaluating a trained model or using a trained model to predict follows the same format as training.
Indeed, it is valid to use **exactly** the same arguments and/or configuration file.
However, do note one important thing: Specifying `--checkpoint` as discussed above is needed to actually load the trained model. 

By not changing anything (but making sure to specify the checkpoint) and using a `bdatasets` dataset, the following occurs depending on whether `evaluate.py` or `predict.py` is specified:
* `evaluate.py`: Inside the folder for the run (as determined by `--output` and `--experiment`; see above for more details), an evaluation subfolder is created. Plots, a montage, and predictions (with labels) are created and saved there:
    * `cer_acc.png`: Plot of trade-off between certainty and accuracy.
    * `cov_acc.png`: Plot of trade-off between coverage and accuracy.
    * `montage.png`: Montage of (right) correct predictions and (left) incorrect predictions.
    * `preds.csv`: Dataset with filename, prediction, label, and probability measure of prediction for each (image, label)-pair part of the data used for evaluation.
* `predict.py`: Inside the folder for the run (as determined by `--output` and `--experiment`; see above for more details), a predict subfolder is created. A montage and predictions are created and saved there.
    * `montage.png`: Montage of predictions.
    * `preds.csv`: Dataset with filename, prediction, and probability measure of prediction for each image part of the data used for prediction.

Although it is not necessary to change other arguments, there are cases where one might want to.
The most common arguments that might require specification are listed and discussed below:
* `--output`: To save output somewhere else, change the output folder. Note that a subfolder with the experiment name (as dictated by `--experiment`) is still created and results saved therein.
* `--batch-size`: To speed up prediction, use as large a batch size as possible.
* `--input-size`: Some models perform better when evaluated at a larger resolution than they are trained on.
* `--return-individual-probs`: In file with predictions (`preds.csv`), also include probability measure for each individual element in the sequence (rather than only the overall probability for the entire sequence).

Below is only relevant for evaluation and not prediction:
* `--eval-plots-omit-most-occ`: In plots (`cer_acc.png` and `cov_acc.png`), also add lines where the most common *k* unique labels are omitted. This is useful to evaluate performance in imbalanced data, such as when one class makes up a large share of all sequences.





































































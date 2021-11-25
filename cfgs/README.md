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

* **--num-classes**: For a sequence of three elements, the first two with five and the third with 11 options, use `--num-classes 5 5 11`. Will attempt to resolve if not provided.
* **--output**: The folder to store all output. You may want to run multiple experiments in one folder to, e.g., use multiple models.
* **--experiment**: A subfolder to store the specifics for this run. Will create experiment name based on date and model name if not specified.
* **--input-size**: The image size at which you want to train. If you want to train at 160x352, use `--input-size 3 160 352`.

When resuming training you also need to specify from which checkpoint.
* **--checkpoint**: The checkpoint to resume training from. 

### Other important arguments

* **--model**: Use this to experiment with other models. To see which models are available, use the `list_models()` function from `timmsn`.
* **--batch-size**: Specify the batch size.
    * **--lr**: When changing the batch size, it is recommended to also change to learning rate. As a rule of thumb, double the learning rate when you double the batch size.
* **--epochs**: For very large datasets, the default number of epochs might be too large (and the other way around for small datasets). 
    * **--warmup-epochs**: If changing the number of epochs, you may also want to change the number of warmup epochs. For example, if training for very few epochs, using 10 for warmup might be too many. Consider lowering it in this case.

* **--bdatasets-formatter**: 

### Remaining arguments

There are many arguments and arguments will be added over time.
Not all of them are particularly important but instead rather niche.
However, if you would like to see all arguments see `argparser.py` and the comments therein.

## Beyond training: Evalutation and prediction

TODO
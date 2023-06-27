# Configuration Files
This folder includes some configurations that may be useful for training models.
These can be used to override default values of arguments.
To use one of the configuration files, add the argument `--config path/to/config/config.yaml`.
Note that not all required settings for training models are in these configuration files, as they differ from task to task.

You do not have to specify arguments in the command line and can instead add them to a configuration file you create.
You can use the configuration files here as a starting point: Copy them and modify as needed.
Then use the argument `--config path/to/config/your-own-config.yaml` to use the new configuration file you created.

Note that arguments provided in the command line will always override those in a configuration file.

## Arguments Not Covered in Configuration Files
Some arguments are, on purpose, not specified in the configuration files here.
Those retain to the dataset used and the location used to store the model.
* `--data_dir`: The root folder where dataset(s) are stored.
* `--dataset`: Subfolders of `--data_dir` where dataset(s) are stored. If multiple arguments provided, attempt to combine multiple datasets (i.e., folders within `--data_dir`).
* `--output`: The root folder to store output.
* `--experiment`: The subfolder within `--output` to store output. Technically not required: Will create experiment name based on date and model name if not specified.
* `--input-size`: The image size at which you want to train. If you want to train at 160x352, use `--input-size 3 160 352`.

Note that when making your own configuration files you have the option to also provide these arguments.
However, for the default configuration files there is little sense in providing default arguments to the above options.

### Beyond Training: Evalutation and Prediction

Evaluating a trained model or using a trained model to predict follows the same format as training.
However, some additional arguments are required in addition to the ones discussed above.
* `--checkpoint`: The model checkpoint you want to use for evaluation/prediction.
* `--output`: A *different* value for `--output` than the one used for training is required. It must be an as-of-yet not existent folder (which will then automatically be created). All output from evaluation/prediction is written to this folder. It no longer refers to a location where the model is stored (that is covered by `--checkpoint`).

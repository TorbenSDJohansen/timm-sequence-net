# timm-sequence-net
 Adopt timm to be compatible with SequenceNet.

# TODO

1) Change models. This is not trivial, as just changing the last layer to, e.g., SequenceEstimator is likely not optimal for all models:
    * Probably not good for ViTs, that might require class token for each sequence element.
    * -> Might want to re-implement all models.
2) Several data augmentation techniques/regularizations need to be changed, such as MixUp:
    * -> These can potentially be changed, i.e. MixUp seperately for each element of sequence.
3) How to perform predictions? Need to grab part of the PredictDataset code..
4) SequenceNet-style datasets and models integration. Probably two methods:
    * Only dataset info - MAYBE include image size, potentially let both options be available.
    * Dataset and some model info: But how much and how to transfer? Some things are easy though..
5) Image transform defaults are not suitable: Crops small area, leaving out text, and hflips. Some ideas:
    * Maybe use current, but with settings restricting these.
    * Alternatively implement maybe "new" transform_factory.py more suitable. But this would integrate less well...
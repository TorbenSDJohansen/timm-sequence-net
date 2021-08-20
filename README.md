# timm-sequence-net
 Adopt timm to be compatible with SequenceNet.

# TODO

1) Implement loss.
2) Change models. This is not trivial, as just changing the last layer to, e.g., SequenceEstimator is likely not optimal for all models:
    * -> Probably not good for ViTs, that might require class token for each sequence element.
    ** -> Might want to re-implement all models.
3) Several data augmentation techniques/regularizations need to be changed, such as MixUp:
    * -> These can potentially be changed, i.e. MixUp seperately for each element of sequence.
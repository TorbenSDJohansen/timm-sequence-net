# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


from .sequence_cross_entropy import (
    SequenceCrossEntropy,
    LabelSmoothingSequenceCrossEntropy,
    SoftTargetSequenceCrossEntropy,
    )
from .ctc import CTCLoss
from .seq2seq import Seq2SeqCrossEntropy, LabelSmoothingSeq2SeqCrossEntropy

# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

"""


from . import legacy
from .abstract_formatter import AbstractFormatter
from .letterseq import LetterSeqFormatter
from .charseq import (
    construct_map,
    CharSeqFormatter,
    CharSeqSepFormatter,
    CharSeqSepSubsetFormatter,
    )
from .classification import (
    construct_classification_map,
    ClassificationFormatter,
    )

from .factory import create_formatter
from .registry import (
    is_formatter,
    formatter_entrypoint,
    list_formatters,
    register_formatter,
    register_legacy_formatter,
    )

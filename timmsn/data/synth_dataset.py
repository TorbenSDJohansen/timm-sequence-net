# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

"""


import logging
import os
import random

from io import BytesIO
from typing import List, Tuple, Union

from torch.utils import data
from PIL import Image, ImageFont, ImageDraw

import numpy as np

from .parsers import SynthParser


_logger = logging.getLogger(__name__)

def get_default_fonts() -> List[Union[str, os.PathLike]]:
    font_dir = 'C:/Windows/Fonts'

    fonts = [
        'Candara.ttf',
        'Candarab.ttf',
        'Candarai.ttf',
        'Candaral.ttf',
        'Candarali.ttf',
        'Candaraz.ttf',
        'Gabriola.ttf',
        'Inkfree.ttf',
        'LeelUIsl.ttf',
        'LeelaUIb.ttf',
        'LeelawUI.ttf',
        'Nirmala.ttf',
        'NirmalaB.ttf',
        'NirmalaS.ttf',
        'Sitka.ttc',
        'SitkaB.ttc',
        'SitkaI.ttc',
        'SitkaZ.ttc',
        'YuGothB.ttc',
        'YuGothL.ttc',
        'YuGothM.ttc',
        'YuGothR.ttc',
        'arial.ttf',
        'arialbd.ttf',
        'arialbi.ttf',
        'ariali.ttf',
        'ariblk.ttf',
        'bahnschrift.ttf',
        'calibri.ttf',
        'calibrib.ttf',
        'calibrii.ttf',
        'calibril.ttf',
        'calibrili.ttf',
        'calibriz.ttf',
        'cambria.ttc',
        'cambriab.ttf',
        'cambriai.ttf',
        'cambriaz.ttf',
        'codicon.ttf',
        'comic.ttf',
        'comicbd.ttf',
        'comici.ttf',
        'comicz.ttf',
        'consola.ttf',
        'consolab.ttf',
        'consolai.ttf',
        'consolaz.ttf',
        'constan.ttf',
        'constanb.ttf',
        'constani.ttf',
        'constanz.ttf',
        'corbel.ttf',
        'corbelb.ttf',
        'corbeli.ttf',
        'corbell.ttf',
        'corbelli.ttf',
        'corbelz.ttf',
        'cour.ttf',
        'courbd.ttf',
        'courbi.ttf',
        'couri.ttf',
        'ebrima.ttf',
        'ebrimabd.ttf',
        'elusiveicons-webfont.ttf',
        'fontawesome4.7-webfont.ttf',
        'fontawesome5-brands-webfont.ttf',
        'fontawesome5-regular-webfont.ttf',
        'fontawesome5-solid-webfont.ttf',
        'framd.ttf',
        'framdit.ttf',
        'gadugi.ttf',
        'gadugib.ttf',
        'georgia.ttf',
        'georgiab.ttf',
        'georgiai.ttf',
        'georgiaz.ttf',
        'gulim.ttc',
        'himalaya.ttf',
        'impact.ttf',
        'javatext.ttf',
        'l_10646.ttf',
        'lucon.ttf',
        'malgun.ttf',
        'malgunbd.ttf',
        'malgunsl.ttf',
        'materialdesignicons5-webfont.ttf',
        'materialdesignicons6-webfont.ttf',
        'micross.ttf',
        'mingliu.ttc',
        'mingliub.ttc',
        'mmrtext.ttf',
        'mmrtextb.ttf',
        'monbaiti.ttf',
        'msgothic.ttc',
        'msjh.ttc',
        'msjhbd.ttc',
        'msjhl.ttc',
        'msyh.ttc',
        'msyhbd.ttc',
        'msyhl.ttc',
        'msyi.ttf',
        'mvboli.ttf',
        'ntailu.ttf',
        'ntailub.ttf',
        'pala.ttf',
        'palab.ttf',
        'palabi.ttf',
        'palai.ttf',
        'phagspa.ttf',
        'phagspab.ttf',
        'phosphor.ttf',
        'remixicon.ttf',
        'segoepr.ttf',
        'segoeprb.ttf',
        'segoesc.ttf',
        'segoescb.ttf',
        'segoeui.ttf',
        'segoeuib.ttf',
        'segoeuii.ttf',
        'segoeuil.ttf',
        'segoeuisl.ttf',
        'segoeuiz.ttf',
        'seguibl.ttf',
        'seguibli.ttf',
        'seguiemj.ttf',
        'seguihis.ttf',
        'seguili.ttf',
        'seguisb.ttf',
        'seguisbi.ttf',
        'seguisli.ttf',
        'seguisym.ttf',
        'simsun.ttc',
        'sylfaen.ttf',
        'tahoma.ttf',
        'tahomabd.ttf',
        'taile.ttf',
        'taileb.ttf',
        'times.ttf',
        'timesbd.ttf',
        'timesbi.ttf',
        'timesi.ttf',
        'trebuc.ttf',
        'trebucbd.ttf',
        'trebucbi.ttf',
        'trebucit.ttf',
        'verdana.ttf',
        'verdanab.ttf',
        'verdanai.ttf',
        'verdanaz.ttf',
        ]
    font_paths_all = [os.path.join(font_dir, font) for font in fonts]
    font_paths = []

    for font_path in font_paths_all:
        try:
            with open(font_path, 'rb') as file:
                bytes_font = BytesIO(file.read())

            ImageFont.truetype(bytes_font)
            font_paths.append(font_path)
        except OSError:
            pass

    if len(font_paths) == 0:
        raise OSError(f'Not able to locate any useable fonts at {font_dir}')

    return font_paths


class SynthDataset(data.Dataset):
    def __init__(
            self,
            parser: SynthParser,
            font_paths: List[Union[str, os.PathLike]] = None,
            image_size: Tuple[int, int] = None,
            transform=None,
            target_transform=None,
            ):
        self.parser = parser
        self.font_paths = font_paths if font_paths else get_default_fonts()

        self.image_size = image_size # Must be [width, height]-format
        self.transform = transform
        self.target_transform = target_transform

        # Below needs self.image_size for initialization, but this is not gua-
        # ranteed to be other than None yet -> initialize later
        self.fonts = None
        self.base_image = None

        # Max num times warning with too small image size is raised (pr worker)
        self._max_num_report_warning = 10
        self._num_warnings_raised = 0

    def init_fonts(self):
        min_size = int(0.1 * self.image_size[1])
        max_size = int(0.5 * self.image_size[1])

        self.fonts = []

        for font_path in self.font_paths:
            for _ in range(10):
                with open(font_path, 'rb') as file:
                    bytes_font = BytesIO(file.read())

                size = random.randint(min_size, max_size)
                self.fonts.append(ImageFont.truetype(bytes_font, size))

    def init_base_image(self) -> np.ndarray:
        self.base_image = 255 * np.ones((*self.image_size[::-1], 3), dtype=np.uint8)

    def get_pos(self, draw: ImageDraw, label: str, font: ImageFont) -> Tuple[int, int]:
        *_, width, height = draw.textbbox((0, 0), text=label, font=font)

        range_width = self.image_size[0] - width
        range_height = self.image_size[1] - height

        if range_width <= 0 or range_height <= 0: # Non-strict to allow random.randint call
            range_width = max(1, range_width)
            range_height = max(1, range_height)

            if self._num_warnings_raised < self._max_num_report_warning:
                _logger.warning(f'Image size {self.image_size} too small for text {label}')
                self._num_warnings_raised += 1

        pos_width = random.randint(0, range_width)
        pos_height = random.randint(0, range_height)

        return pos_width, pos_height

    def get_color(self) -> Tuple[int, int, int, int]:
        return (0, 0, 0, 255)

    def draw(self, image: Image, label: str):
        draw = ImageDraw.Draw(image)

        font = random.choice(self.fonts)
        pos = self.get_pos(draw, label, font)
        color = self.get_color()

        draw.text(pos, label, fill=color, font=font)

    def get_background(self) -> Image:
        return Image.fromarray(self.base_image)

    def post_draw_transform(self, image: Image) -> Image:
        return image

    def get_image(self, label: str) -> Image:
        if self.base_image is None:
            self.init_base_image()

        if self.fonts is None:
            self.init_fonts()

        image = self.get_background()
        self.draw(image, label)
        image = self.post_draw_transform(image)

        return image

    def __getitem__(self, index: int):
        label = self.parser[index]

        image = self.get_image(label)
        target = self.parser.label_to_target(label)

        if self.transform is not None:
            image = self.transform(image)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return image, target

    def __len__(self) -> int:
        return len(self.parser)


class SynthDatasetMosaic(SynthDataset):
    rotate_range = [-10, 10]
    min_tile_size = [25, 25]

    # FIXME probably need to re-implement get_pos to ensure not near border,
    # as otherwise cannot rotate and keep text within boundaries

    def get_color(self, channels: int = 4) -> Tuple[int, ...]:
        return tuple(random.choices(range(256), k=channels))

    def get_random_one_color(self, size: Tuple[int, int, int]) -> np.ndarray:
        color = np.array(self.get_color(channels=3))

        return np.ones(size) * color

    def get_random_color_pixels(self, size: Tuple[int, int, int]) -> np.ndarray:
        return 255 * np.random.random(size)

    def get_mosaic(self, size: Tuple[int, int, int]) -> np.ndarray:
        randomness = random.random()

        # if size smaller than min_tile_size, do not call self
        if size[0] <= self.min_tile_size[0] and size[1] <= self.min_tile_size[1]: # TODO consider if AND vs OR call... both makes sense
            if randomness < 0.5:
                return self.get_random_one_color(size)

            return self.get_random_color_pixels(size)

        # otherwise split in two by longest axis and treat each half as its own
        # original image and then concatenate to obtain mosaic
        cut_ratio = max(min(randomness, 0.9), 0.1)
        cut_first_axis = size[0] > size[1]

        if cut_first_axis:
            cut_at = int(cut_ratio * size[0])
            size_1 = (cut_at, size[1], 3)
            size_2 = (size[0] - cut_at, size[1], 3)
        else:
            cut_at = int(cut_ratio * size[1])
            size_1 = (size[0], cut_at, 3)
            size_2 = (size[0], size[1] - cut_at, 3)

        image_1 = self.get_random_background(size_1)
        image_2 = self.get_random_background(size_2)

        image = np.concatenate([image_1, image_2], axis=1 - cut_first_axis)

        return image

    def get_random_background(self, size: Tuple[int, int, int]) -> np.ndarray:
        randomness = random.random()

        if randomness < 0.33:
            image = self.get_random_one_color(size)
        elif randomness < 0.67:
            image = self.get_random_color_pixels(size)
        else:
            image = self.get_mosaic(size)

        return image

    def get_background(self) -> Image:
        size = (*self.image_size[::-1], 3)

        image = self.get_random_background(size)
        image = image.astype(np.uint8)

        return Image.fromarray(image)

    def post_draw_transform(self, image) -> Image:
        angle = random.randint(*self.rotate_range)

        return image.rotate(angle=angle)


def create_synth_dataset(parser: SynthParser, dataset: str) -> SynthDataset:
    if dataset.endswith('mosaic'):
        return SynthDatasetMosaic(parser)

    return SynthDataset(parser)

""" Setup

Inspired by timm.
"""
from setuptools import setup, find_packages
from codecs import open
from os import path

here = path.abspath(path.dirname(__file__))

# Get the long description from the README file
with open(path.join(here, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()

exec(open('timmsn/version.py').read())
setup(
    name='timmsn',
    version=__version__,
    description='pytorch-image-models extension for sequences.',
    author='Torben Skov Dyg Johansen',
    author_email='tsdj@sam.sdu.dk',
    url='https://github.com/TorbenSDJohansen/timm-sequence-net',
    packages=find_packages(exclude=['cfgs', 'docs', 'examples', 'helpers', 'tests']),
)

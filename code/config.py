"""Folders and shared settings of the paper analysis."""
import os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.environ.get('HAOR_OUT', f'{ROOT}/results')
S1 = os.environ.get('HAOR_WORK', f'{ROOT}/work')          # contains geocoded/ (54 GB, not in the repository)
S1_MOVE = os.environ.get('S1_RESULTS', f'{ROOT}/data/sentinel1'); NISAR = f'{ROOT}/data/nisar'
SUNAMGANJ, JAMALGANJ = (91.3992, 25.0665), (91.237, 25.000)
TRACKS = ('T041A', 'T150D'); SEED = 1
CLASSES = {50: 'Built-up', 10: 'Trees', 40: 'Cropland', 30: 'Grassland', 90: 'Herbaceous wetland', 80: 'Permanent water'}
def out(script): p = f'{OUT}/{os.path.basename(script)[:-3]}'; os.makedirs(p, exist_ok=True); return p
def xy(lon, lat):
    from pyproj import Transformer; return Transformer.from_crs(4326, 32646, always_xy=True).transform(lon, lat)

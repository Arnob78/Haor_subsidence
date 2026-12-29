"""ALL FOLDERS AND SETTINGS ARE HERE. The other scripts read them from this file.

GEOCODED   images on one map grid (54 GB, made with COMPASS 0.5.6, not in the repository). Set it with the variable HAOR_WORK. Needed only for step 4.
RESULTS    output of steps 4 and 5. The repository already contains these files. Set S1_RESULTS to write somewhere else.
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEOCODED = os.path.join(os.environ.get('HAOR_WORK', f'{ROOT}/work'), 'geocoded')
RESULTS = os.environ.get('S1_RESULTS', f'{ROOT}/data/sentinel1')

# Tracks: name -> image pieces (the first piece is used where two overlap)
TRACKS = {'T041A': ['T041A_B086063_IW1', 'T041A_B086062_IW1'],        # satellite flying north, looking east
          'T150D': ['T150D_B320968_IW1']}                             # satellite flying south, looking west
JAMALGANJ = (91.237, 25.000)                                          # longitude, latitude
WAVELENGTH = 0.05546576                                               # metres (C-band)

# Step 4: phase history of every 40 m cell
STEP = (4, 8)            # one cell = 4 rows x 8 columns = 40 x 40 m
WINDOW = (8, 16)         # pixels averaged for each cell = 80 x 80 m
LONG_PAIR_DAYS = 300     # quality is judged only on image pairs at least this far apart
NOISE_COHERENCE = 0.20   # coherence below this is what pure noise gives, so it gets no weight

# Step 5: movement
MIN_QUALITY = 0.60       # 0 = noise, 1 = perfect; cells below this are not used
MAX_LINK_M = 4000        # neighbouring cells are compared over at most this distance (long enough to reach the next village)
RATE_LIMIT = 12          # mm/year along the look direction, largest rate difference searched between two cells.
                         # KEEP BELOW 13.8: with November-April images only, a rate that is 27.7 mm/year wrong looks almost the same
HEIGHT_LIMIT = 40        # metres, largest height error searched between neighbours
MIN_LINK_COHERENCE = 0.50   # links below this are not used. Pure noise reaches at most about 0.30 with 150 dates (measured)
EXTRA_LINKS = 12            # extra links from each cell to random cells 0.3-4 km away, so every village is tied to others many times
MIN_VILLAGE_LINKS = 10      # a village (cells closer than 250 m) needs at least this many agreeing links to other villages, else it is removed
MIN_CELL_COHERENCE = 0.60   # a cell is used only if its best link to a cell nearby (85-1500 m) is at least this good

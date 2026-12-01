"""System-wide dimensions. All lengths are in mm.

These constants define the grid, the marble, the track cross-section and the
peg/socket fit that every part shares. Changing one here changes it everywhere,
so parts made before and after the change may no longer fit together.

Part-specific dimensions (lift geometry, switch, tipper, ...) live at the top
of the module that defines that part.
"""
import numpy as np

# --- grid -------------------------------------------------------------------
CELL = 40.0          # grid pitch: one cell is 40 x 40 mm
HU = 8.0             # height unit "u"

# --- marble -----------------------------------------------------------------
MARBLE_R = 8.0       # 16 mm marble
MARBLE_G = 5.36      # mass of one 16 mm glass marble, g (used for tipper balance)
PLA = 1.24e-3        # filament density, g/mm^3 (used for tipper balance)

# --- track cross-section ----------------------------------------------------
CH_R = 9.5           # channel radius (19 mm wide)
HALF_W = 13.0        # half width of a track tile
WALL_H = 11.0        # wall height above the channel floor (straights)
WALL_H_CURVE = 13.0  # wall height above the channel floor (curves)
STEP = 0.6           # each inlet sits this far below the outlet feeding it
CURVE_R = 60.0       # centreline radius of the 90 degree curve

# --- fit / tolerance --------------------------------------------------------
END_GAP = 0.15       # shaved off each tile end and part edge
PEG_R, PEG_H = 4.9, 5.0     # peg radius and height
SOCK_R, SOCK_D = 5.1, 5.6   # socket radius and depth (0.2 mm radial clearance)
RISER_W = 26.0       # side length of a single-cell riser column

S2 = 0.70710678      # 1/sqrt(2), used for 45 degree chamfers

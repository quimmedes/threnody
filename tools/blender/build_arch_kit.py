"""Build kit_arch.glb (corridor modules + rooms). Deterministic; pieces are cached as .blend in ARCH_CACHE.

    python3 tools/blender/build_arch_kit.py                 # build all pieces, export
    python3 tools/blender/build_arch_kit.py corr_rib corr_t # rebuild only these (others from cache), export
    python3 tools/blender/build_arch_kit.py --export        # export from cache only
Build corr_straight_a first: the other corridor pieces use it as a neighbour occluder for the Mask AO bake.
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arch_build import *
import arch_corridor as AC
import arch_rooms as AR

G = Group('arch', 'kit_arch.glb')
SA = 'corr_straight_a'
S4 = [(None, T(0, 0, -4.0)), (None, T(0, 0, 4.0))]
NB = [(SA, T(0, 0, -4.0)), (SA, T(0, 0, 4.0))]
EXIT = AC.M_EXIT

G.reg('corr_straight_a', lambda: AC.corr_straight('corr_straight_a', 11), S4)
G.reg('corr_straight_b', lambda: AC.corr_straight_b(), NB)
G.reg('corr_straight_c', lambda: AC.corr_straight_c(), NB)
G.reg('corr_rib', lambda: AC.corr_rib(), [(SA, T(0, 0, -4.0)), (SA, T(0, 0, 0.0))])
G.reg('corr_corner', lambda: AC.corr_corner(), [(SA, T(0, 0, -4.0)), (SA, EXIT)])
G.reg('corr_t', lambda: AC.corr_t(), [(SA, T(0, 0, -4.0)), (SA, T(0, 0, 4.0)), (SA, EXIT)])
G.reg('corr_end', lambda: AC.corr_end(), [(SA, T(0, 0, -4.0))])
G.reg('corr_vent', lambda: AC.corr_vent(), NB)
DOOR_AT = lambda M: [('doors:door_frame', M), ('doors:door_leaf_l', M), ('doors:door_leaf_r', M)]
if hasattr(AR, 'airlock_room'):
    G.reg('airlock_room', lambda: AR.airlock_room(), [(SA, T(0, 0, 3.0)), ('doors:airlock_door', T(0, 0, -3.0))] + DOOR_AT(T(0, 0, 3.0)), ao=1.0)
if hasattr(AR, 'junction_room'):
    JE = T(6, 0, 0) @ Ry(math.pi / 2)
    G.reg('junction_room', lambda: AR.junction_room(), [(SA, T(0, 0, 6.0)), (SA, T(0, 0, -10.0)), (SA, JE), ('corr_rib', T(0, 0, -6.0))]
          + DOOR_AT(T(0, 0, 6.0)) + DOOR_AT(JE), ao=1.4, samples=32)
if hasattr(AR, 'tram_platform'): G.reg('tram_platform', lambda: AR.tram_platform(), [(SA, T(0, 0, -12.0)), ('corr_rib', T(0, 0, -8.0))], ao=1.4, samples=32)

if __name__ == '__main__':
    G.main()

"""Build kit_hall.glb (Smelting Bay hall shell: walls, pillar, pit floor, roof truss, cantilever ledge).
Deterministic; cached per piece in ARCH_CACHE.

    python3 tools/blender/build_arch_hall.py                    # build all, export
    python3 tools/blender/build_arch_hall.py hall_pillar        # rebuild one (others from cache), export
    python3 tools/blender/build_arch_hall.py --export           # export from cache only

Occluders (AO only, never exported): neighbouring wall modules, pit-floor tiles, the corridor/door behind the
door variant and the junction room behind the window variant (build kit_arch / kit_doors first).
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arch_build import *
import arch_hall as H

G = Group('hall', 'kit_hall.glb')
W, PF = 'hall_wall_10m', 'hall_pit_floor_10m'
NEIGH = [(W, T(-10.0, 0, 0)), (W, T(10.0, 0, 0))]
FLOOR = [(PF, T(x, 0, 5.0)) for x in (-10.0, 0.0, 10.0)]

G.reg(PF, lambda: H.hall_pit_floor_10m(), [(None, T(-10.0, 0, 0)), (None, T(10.0, 0, 0)), (None, T(0, 0, 10.0)), (None, T(0, 0, -10.0))],
      ao=0.6, samples=24)
G.reg(W, lambda: H.hall_wall(W), [(None, T(-10.0, 0, 0)), (None, T(10.0, 0, 0))] + FLOOR, ao=1.0, samples=24)
G.reg('hall_wall_10m_door', lambda: H.hall_wall('hall_wall_10m_door', 'door'),
      NEIGH + FLOOR + [('arch:corr_straight_a', T(0, 24.0, -4.0)), ('doors:door_frame', T(0, 24.0, 0.0))], ao=1.0, samples=24)
G.reg('hall_wall_10m_window', lambda: H.hall_wall('hall_wall_10m_window', 'window'),
      NEIGH + FLOOR + [('arch:junction_room', T(0, 24.0, -6.0) @ Ry(math.pi / 2))], ao=1.0, samples=24)
G.reg('hall_pillar', lambda: H.hall_pillar(), [(PF, T(sx * 5.0, 0, sz * 5.0)) for sx in (-1, 1) for sz in (-1, 1)], ao=1.0, samples=24)
G.reg('hall_truss_40m', lambda: H.hall_truss_40m(), [], ao=0.6, samples=24)
G.reg('hall_ledge_12m', lambda: H.hall_ledge_12m(), [(W, T(x, -20.0, 0)) for x in (-10.0, 0.0, 10.0)], ao=0.8, samples=24)

if __name__ == '__main__':
    G.main()

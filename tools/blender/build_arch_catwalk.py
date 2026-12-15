"""Build kit_catwalk.glb (catwalks, platform, stairs, ladder). Deterministic; cached per piece in ARCH_CACHE.

    python3 tools/blender/build_arch_catwalk.py                 # build all, export
    python3 tools/blender/build_arch_catwalk.py catwalk_4m      # rebuild one (others from cache), export
    python3 tools/blender/build_arch_catwalk.py --export        # export from cache only
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arch_build import *
import arch_catwalk as CW

G = Group('catwalk', 'kit_catwalk.glb')
C4 = 'catwalk_4m'
G.reg('catwalk_4m', lambda: CW.catwalk_4m(), [(None, T(0, 0, -4.0)), (None, T(0, 0, 4.0))], ao=0.5, samples=32)
G.reg('catwalk_platform_4x4', lambda: CW.catwalk_platform_4x4(), [(C4, T(0, 0, -4.0)), (C4, T(0, 0, 4.0)), (C4, T(2, 0, 2) @ Ry(math.pi / 2)),
                                                                   (C4, T(-2, 0, 2) @ Ry(-math.pi / 2))], ao=0.6, samples=32)
G.reg('catwalk_rail_gate', lambda: CW.catwalk_rail_gate(), [], ao=0.3, samples=24)
G.reg('catwalk_corner', lambda: CW.catwalk_corner(), [(C4, T(0, 0, -4.0)), (C4, T(1, 0, 1) @ Ry(math.pi / 2))], ao=0.5, samples=32)
G.reg('catwalk_t', lambda: CW.catwalk_t(), [(C4, T(0, 0, -4.0)), (C4, T(0, 0, 2.0)), (C4, T(1, 0, 1) @ Ry(math.pi / 2))], ao=0.5, samples=32)
G.reg('catwalk_stairs', lambda: CW.catwalk_stairs(), [(C4, T(0, 0, -4.0)), (C4, T(0, 2, 4.0))], ao=0.5, samples=32)
G.reg('ladder_4m', lambda: CW.ladder_4m(), [], ao=0.3, samples=24)
G.reg('catwalk_rail_lamp', lambda: CW.catwalk_rail_lamp(), [(C4, Ry(-math.pi / 2) @ T(-0.9, -0.35, -2.0))], ao=0.15, samples=24)

if __name__ == '__main__':
    G.main()

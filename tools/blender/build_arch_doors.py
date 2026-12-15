"""Build kit_doors.glb: door_frame, door_leaf_l, door_leaf_r, door_lock_panel, airlock_door (see arch_doors.py).

    python3 tools/blender/build_arch_doors.py [pieces...] [--export]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arch_build import *
import arch_doors as AD

G = Group('doors', 'kit_doors.glb')
G.reg('door_leaf_l', lambda: AD.door_leaf('door_leaf_l', -1, 103), ao=0.5)
G.reg('door_leaf_r', lambda: AD.door_leaf('door_leaf_r', 1, 104), ao=0.5)
G.reg('door_frame', lambda: AD.door_frame(), [('door_leaf_l', np.eye(4)), ('door_leaf_r', np.eye(4))], ao=0.7)
G.reg('door_lock_panel', lambda: AD.door_lock_panel(), ao=0.3)
G.reg('airlock_door', lambda: AD.airlock_door(), ao=0.8)

if __name__ == '__main__':
    G.main()

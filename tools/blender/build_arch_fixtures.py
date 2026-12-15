"""Build kit_fixtures.glb (lights, pipes, trays, wall boxes) -- see arch_fixtures.py for each origin convention.

    python3 tools/blender/build_arch_fixtures.py [pieces...] [--export]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arch_build import *
import arch_fixtures as AF

G = Group('fixtures', 'kit_fixtures.glb')
G.reg('light_strip', lambda: AF.light_strip(), ao=0.2)
G.reg('light_cage', lambda: AF.light_cage(), ao=0.15)
G.reg('light_highbay', lambda: AF.light_highbay(), ao=0.3)
G.reg('light_warning', lambda: AF.light_warning(), ao=0.15)
G.reg('pipe_straight_4m', lambda: AF.pipe_straight_4m(), [(None, T(0, 0, -4.0)), (None, T(0, 0, 4.0))], ao=0.3)
G.reg('pipe_elbow', lambda: AF.pipe_elbow(), ao=0.3)
G.reg('pipe_vertical_4m', lambda: AF.pipe_vertical_4m(), [(None, T(0, -4.0, 0)), (None, T(0, 4.0, 0))], ao=0.3)
G.reg('valve_wheel', lambda: AF.valve_wheel(), ao=0.2)
G.reg('cable_tray_4m', lambda: AF.cable_tray_4m(), [(None, T(0, 0, -4.0)), (None, T(0, 0, 4.0))], ao=0.2)
G.reg('vent_grille_wall', lambda: AF.vent_grille_wall(), ao=0.15)
G.reg('junction_box', lambda: AF.junction_box_piece(), ao=0.2)
G.reg('fuse_panel', lambda: AF.fuse_panel(), ao=0.25)
G.reg('sign_plate', lambda: AF.sign_plate(), ao=0.1)

if __name__ == '__main__':
    G.main()

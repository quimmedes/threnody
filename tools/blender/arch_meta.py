"""Per-piece metadata (three.js coordinates, metres): connection points [x,y,z, dx,dy,dz] (dir = outward facing
direction of the opening) + notes. Exported as glTF node extras `kit_conn` and used by build_arch_doc.py."""

C4 = 4.0
META = {
    # ------------------------------------------------------------------ corridors (kit_arch.glb)
    'corr_straight_a': dict(conn={'in': [0, 0, 0, 0, 0, -1], 'out': [0, 0, C4, 0, 0, 1]},
        notes='Base module. +X wall = variant A (conduit channel y 1.0-1.48), -X wall = variant B (pipe recess y 1.96-2.56, '
              'low conduits y 0.6-0.88). Mid portal frame at z=2 (inner face on clear boundary). Light rail x=0, bottom y=3.15.'),
    'corr_straight_b': dict(conn={'in': [0, 0, 0, 0, 0, -1], 'out': [0, 0, C4, 0, 0, 1]},
        notes='Variant: maintenance alcove in +X wall (z 2.2-3.8, 0.55 m deep), wall louvre vents on -X wall, one dented/bent '
              'panel (+X wall, z 0.1-1.9) with a peeled corner, hanging cable loop.'),
    'corr_straight_c': dict(conn={'in': [0, 0, 0, 0, 0, -1], 'out': [0, 0, C4, 0, 0, 1]},
        notes='Variant: observation window in the +X wall, glass pane 2.2 x 1.2 m (z 0.9-3.1, y 1.05-2.25) in a heavy frame '
              '(M_Glass child-free, same mesh). Nothing is modelled behind the glass (void) - place a room/hall behind it.'),
    'corr_rib': dict(conn={'at': [0, 0, 0, 0, 0, 1]},
        notes='Heavy ring frame, z in [-0.175, 0.175]. Place at any module joint with the SAME transform as the piece that '
              'starts at that joint. Inner faces exactly on the clear boundary; 12 mm hazard threshold plate on the floor.'),
    'corr_corner': dict(conn={'in': [0, 0, 0, 0, 0, -1], 'out': [2, 0, 2, 1, 0, 0]},
        notes='90 deg turn toward +X. Next piece at exit: position (2,0,2), rotation.y = +PI/2. For a walker heading +Z, +X is '
              'on the LEFT (three.js right-handed); traverse it backwards for the opposite turn (rotate, never mirror). '
              'Clear space: x in [-1.5,2], z in [0,3.5] minus the inner corner x>1.5,z<0.5.'),
    'corr_t': dict(conn={'in': [0, 0, 0, 0, 0, -1], 'out': [0, 0, C4, 0, 0, 1], 'branch': [2, 0, 2, 1, 0, 0]},
        notes='T junction: through along +Z, branch toward +X (exit at (2,0,2), rotation.y = +PI/2). Branch mouth framed by a '
              'portal at x in [1.5,1.72]. Branch services dive into floor/ceiling at x~1.3.'),
    'corr_end': dict(conn={'in': [0, 0, 0, 0, 0, -1]},
        notes='Dead end: end wall face (panel plane) at z=3.72, clear space ends at z=3.6. Sealed circular hatch, valve, '
              'junction box. Services turn into floor/ceiling.'),
    'corr_vent': dict(conn={'in': [0, 0, 0, 0, 0, -1], 'out': [0, 0, C4, 0, 0, 1], 'vent': [-1.5, 1.3, 1.0, 1, 0, 0]},
        notes='Like straight_a; vent opening on the -X wall: x=-1.5, z in [0.6,1.4], y in [1.0,1.6] (0.8 x 0.6, sill at '
              '1.0 m). Duct goes 0.8 m into the wall then drops into a shaft. Child node corr_vent_grille: origin = opening '
              'centre (-1.54, 1.3, 1.0), faces +X; detach and push along +X to blow it off.'),
}

META.update({
    # ------------------------------------------------------------------ rooms (kit_arch.glb)
    'airlock_room': dict(conn={'door': [0, 0, 3, 0, 0, 1], 'hatch': [0, 0, -3, 0, 0, -1]},
        notes='6 x 6 x 4 m pressure chamber, origin floor centre. Doorways 3.04 x 3.02 centred in the +-Z walls (panel planes '
              '|x|,|z| = 2.85; nominal boundary 3.0 where the corridors/door frames join). door_frame + leaves at (0,0,3); '
              'airlock_door at (0,0,-3). Lockers, harness bench, console, pressure vessels, purge ring, beacon (engine light '
              'at (0,3.6,0)).'),
    'junction_room': dict(conn={'south': [0, 0, -6, 0, 0, -1], 'north': [0, 0, 6, 0, 0, 1], 'east': [6, 0, 0, 1, 0, 0]},
        notes='12 x 12 x 7 m hub, origin floor centre; panel planes at 5.85 (corridors/doors join at the nominal boundary 6). '
              'Open doorways (3.04 x 3.02) centred in -Z (portal surround envelops the corr_rib), +Z and +X (door frames). '
              '-X wall: observation window z +-3.9, y 1.1-3.9, mullions z +-1.3, wall kept within x >= -5.92 (hall_wall_10m_window '
              'back face sits behind it). Mezzanine along +X: deck top y 3.5, x 3.4-5.85 (cut back to x 5.42 over the +X door '
              'for |z| < 2.95); stair x 2.1-3.3 rising +Z from z 0.6 to 4.5, landing to z 5.42. Red beacon hangs at '
              '(4.5, 3.25, -3); ceiling lamp lens y 6.64; switchgear on the deck at the +Z end. Under-deck caged bulkhead '
              'lamps face down from the joists: lit amber lenses at (4.7, 3.33, +-4.9), dead ones at (4.7, 3.33, +-2.4); '
              'cable tray under the deck at x 3.78.'),
    'tram_platform': dict(conn={'door': [0, 0, -8, 0, 0, -1]},
        notes='Origin floor centre; 16 m along Z, deck x -4..4 (top y 0). Corridor doorway 3.04 x 3.02 centred in the -Z end '
              'wall (panel plane z -8; corridor ends at z -8 with a corr_rib there). Back wall +X (panel x 4), +Z end closed. '
              'Track trench on -X: edge x -4 (rubber gap strip), trench floor y -1.62, rails x -5.7 +- 0.72 with the rail top at '
              'y -1.3 = tram_car origin (car floor +1.3 flush with the deck): car at local (-5.7, -1.3, 0) yaw 90. Tunnel portals '
              'x -7.7..-4, y up to 4.3 in both end walls, 4 m dark capped stubs; collision blocks the portals. End barriers on '
              'the edge at |z| 6.88-7.7. Ceiling y 6, lamp lens y 5.65 at (0,0); amber caged lamp at (3.84, 3, 6). Centre band '
              'x +-1 from the doorway to z 0 kept clear.'),
    # ------------------------------------------------------------------ doors (kit_doors.glb)
    'door_frame': dict(conn={'at': [0, 0, 0, 0, 0, 1]},
        notes='Door plane z = 0, origin on the floor at the opening centre; place at a corridor/room joint like a corr_rib. '
              'Clear opening x +-1.30, y 0.022-2.80; leaf slot |z| < 0.14; pockets to |x| 2.80; faces at |z| 0.30 (both '
              'faces identical: lamp sockets at (1.9, 2.92, +-0.30)). In corridors the frame beyond |x| 1.62 is hidden in the walls.'),
    'door_leaf_l': dict(notes='Left leaf, x in [-1.42, 0]; origin = frame origin. Open: position.x -= 1.32.'),
    'door_leaf_r': dict(notes='Right leaf, x in [0, 1.42]; origin = frame origin. Open: position.x += 1.32.'),
    'door_lock_panel': dict(notes='Access panel, origin on the floor below it, back plane z = 0, faces +z (panel y 1.0-1.66).'),
    'airlock_door': dict(conn={'at': [0, 0, 0, 0, 0, 1]},
        notes='Sealed octagonal pressure hatch in a bulkhead plate filling a 3 x 3 doorway centred at x 0, z 0; room side +z.'),
    # ------------------------------------------------------------------ fixtures (kit_fixtures.glb)
    'light_strip': dict(notes='Origin = mount on the bottom of the corridor light rail: place at (0, 3.15, z); 1.6 m along z; '
                              'emissive tube at y -0.16.'),
    'light_cage': dict(notes='Wall bulkhead lamp; origin wall-mount centre, back plane z = 0, faces +z (reaches z 0.195). Small '
                             'emissive core (r 0.034, z 0.075-0.147) inside a frosted M_GlassFrosted globe (r 0.078), 3 mm bare-steel '
                             'guard; put its point light >= 0.3 m in front of the globe.'),
    'light_highbay': dict(notes='Hall high-bay; origin = top suspension point (rod goes 2.5 m up). Frosted M_GlassFrosted '
                                'diffuser across the reflector mouth (y -0.512..-0.53, r 0.40), light guard at y -0.55.'),
    'light_warning': dict(notes='Rotating beacon on a horizontal surface (dome +y); child light_warning_rotor spins about local y.'),
    'pipe_straight_4m': dict(conn={'in': [0, 0, 0, 0, 0, -1], 'out': [0, 0, 4, 0, 0, 1]}, notes='3-pipe bundle along +z, axis at origin.'),
    'pipe_elbow': dict(conn={'in': [0, 0, 0, 0, 0, -1], 'out': [1, 0, 1, 1, 0, 0]}, notes='90 deg bend; exit (1,0,1), rotation.y = +PI/2.'),
    'pipe_vertical_4m': dict(conn={'in': [0, 0, 0, 0, -1, 0], 'out': [0, 4, 0, 0, 1, 0]},
                             notes='Vertical bundle y 0..4 on stand-off brackets; wall plane at z = -0.25.'),
    'cable_tray_4m': dict(conn={'in': [0, 0, 0, 0, 0, -1], 'out': [0, 0, 4, 0, 0, 1]},
                          notes='0.5 m ladder tray along z 0..4, origin at the tray bottom centre; hanger rods 0.6 m up.'),
    'valve_wheel': dict(notes='Wall gate valve: base on the wall (z = 0), hand wheel R 0.2 facing +z.'),
    'vent_grille_wall': dict(notes='0.8 x 0.5 louvred wall vent; back plane z = 0, centred, faces +z.'),
    'junction_box': dict(notes='0.4 x 0.5 x 0.18 junction box, back plane z = 0, centred, faces +z; conduits 0.4 m up/down.'),
    'fuse_panel': dict(notes='0.7 x 1.0 breaker cabinet, back plane z = 0, centre at origin, faces +z.'),
    'sign_plate': dict(notes='Blank 0.6 x 0.3 stencil plate on stand-offs; back plane z = 0, centred, faces +z.'),
    # ------------------------------------------------------------------ catwalks (kit_catwalk.glb)
    'catwalk_4m': dict(conn={'in': [0, 0, 0, 0, 0, -1], 'out': [0, 0, 4, 0, 0, 1]},
        notes='1.6 m grating walkway, deck top y 0, z 0..4; railing line x +-0.79 (top rail 1.07, mid 0.55, kick 0.14), posts '
              'at z 0.25 / 2.25. Hanger rods at x +-0.95, z 1 / 3, rising to y 2 (outside the rails; nothing crosses the '
              'walkway). Deck continuous to both ends.'),
    'catwalk_platform_4x4': dict(conn={'s': [0, 0, 0, 0, 0, -1], 'n': [0, 0, 4, 0, 0, 1], 'e': [2, 0, 2, 1, 0, 0], 'w': [-2, 0, 2, -1, 0, 0]},
        notes='Deck x -2..2, z 0..4, origin at the -Z edge centre. Railing gaps 1.7 m centred on every edge: close unused ones '
              'with catwalk_rail_gate at the gap centre (yaw 0 for edges along X, 90 for edges along Z).'),
    'catwalk_rail_gate': dict(notes='Fixed railing filler for a 1.7 m platform gap; origin at the gap centre, spans local x +-0.85.'),
    'catwalk_corner': dict(conn={'in': [0, 0, 0, 0, 0, -1], 'out': [1, 0, 1, 1, 0, 0]},
        notes='2 x 2 m corner cell; next piece at (1,0,1) with rotation.y = +PI/2.'),
    'catwalk_t': dict(conn={'in': [0, 0, 0, 0, 0, -1], 'out': [0, 0, 2, 0, 0, 1], 'branch': [1, 0, 1, 1, 0, 0]},
        notes='Through z 0..2 plus a +X branch at (1,0,1) (rotation.y = +PI/2).'),
    'catwalk_stairs': dict(conn={'in': [0, 0, 0, 0, 0, -1], 'out': [0, 2, 4, 0, 0, 1]}, notes='Rises 2 m over 4 m along +z (10 treads).'),
    'ladder_4m': dict(notes='Origin at the bottom centre, climbing face toward -z, wall brackets reach z +0.2; 4 m tall with cage.'),
    'catwalk_rail_lamp': dict(notes='Emergency path lamp: origin = globe centre (place at deck + 0.35, 0.9 m off the catwalk '
                                    'centreline); clamp reaches 0.11 m toward local -z onto the kick plate, so local +z points '
                                    'away from the centreline. Keep clear of the catwalk_4m hanger rods (local z 1 / 3).'),
    # ------------------------------------------------------------------ hall (kit_hall.glb)
    'hall_wall_10m': dict(conn={'left': [-5, 0, 0, -1, 0, 0], 'right': [5, 0, 0, 1, 0, 0]},
        notes='10 x 40 m wall module, origin bottom centre, interior face +z (plating at z 0, back skin to z -0.1). Tiles '
              'along x every 10 m; half ribs at |x| 4-5 form a 2 m rib (z to 0.35) at each joint with truss corbels '
              '(top y 37.26). Lower belt y 14.4-15.0, capital belt 36-37.2; service ledge at y 12. Band y 20-22 (arm carriage '
              'over the ledges) stays within z 0.17 between ribs. Control booth |x| < 1.45, y 30.4-32.4, out to z 1.4 (roof '
              'lip 1.52): window band y 31.15-32.05, glass z 1.33-1.34 split by one 40 mm centre post; behind it a 0.9 m deep '
              'lit room (ceiling y 32.3, rising behind the window head): rear wall face z 0.42 carrying an M_WindowBacklight '
              'panel (|x| < 1.32, y 31.21-32.24, z 0.425) and '
              'a small M_ScreenDisplay (x -1.17..-0.73, y 31.55-31.83); silhouettes between backlight and glass (desk with two '
              'monitor backs, cabinet at the right, chair back, hanging lamp shade, sagging cable). Same booth on _door.'),
    'hall_wall_10m_door': dict(conn={'left': [-5, 0, 0, -1, 0, 0], 'right': [5, 0, 0, 1, 0, 0], 'door': [0, 24, 0, 0, 0, -1]},
        notes='As hall_wall_10m with a 3.04 x 3.02 opening (|x| 1.52, y 24-27.02) for a catwalk deck at y 24; heavy surround '
              'z 0..0.42 envelops the corr_rib; door_frame fits at (0, 24, 0); corridor continues toward -z.'),
    'hall_wall_10m_window': dict(conn={'left': [-5, 0, 0, -1, 0, 0], 'right': [5, 0, 0, 1, 0, 0]}, notes='As hall_wall_10m with an 8 x 3 m window (|x| < 4, sill y 25, head y 28), glass at '
                                       'z 0.08, mullions x +-1.3 (aligned with junction_room placed at (0,24,-6) yaw 90).'),
    'hall_pillar': dict(notes='3 x 3 x 40 m built-up column, origin bottom centre; plinth 4.2 m (y < 1.4); capital above y 35. '
                              'Between y 23.5 and 26.5 everything stays within 1.74 m of the axis (per axis).'),
    'hall_pit_floor_10m': dict(notes='10 x 10 m abyss floor tile, top y 0, origin tile centre; tiles seamlessly (drain channel '
                                     'along its -Z edge, rails along x at z 1.55 / 2.45). Glowing cracks use M_Molten.'),
    'hall_truss_40m': dict(notes='Riveted roof truss spanning local z -20..20, chords at y +-1.1, origin at its centre. Bearing '
                                 'shoes sit 1.45 m below the origin: place at y = wall base + 38.71 over a wall joint.'),
    'hall_ledge_12m': dict(notes='Cantilever ledge: 12 m along x (centred), 5 m deep along +z from the wall face z 0, deck top '
                                 'y 0 (wall-local y 20). Rail trenches z 0.08-0.72 / 4.28-4.92 (0.78 deep) take arm_rail '
                                 '(placed at z 2.5) flush with the deck; knee braces reach y -4.1; beacon at (0, 2.55, 0.2).'),
})

"""The standard set: every part `python -m marblerun build` makes.

Each entry is (file name, generator, parameters). The file goes to
stl/<generator folder>/<file name>.stl. To add a standard part, add a line
here. Custom one-off sizes don't need an entry; use `make` instead.
"""
CATALOG = [
    # base
    ('baseplate_4x4',        'baseplate',      dict(width=4, length=4)),
    ('baseplate_clip',       'baseplate_clip', dict()),
    # risers
    ('riser_1u',             'riser',          dict(height=1)),
    ('riser_2u',             'riser',          dict(height=2)),
    ('riser_4u',             'riser',          dict(height=4)),
    ('riser_8u',             'riser',          dict(height=8)),
    ('riser_1x2_1u',         'riser',          dict(length=2, height=1)),
    ('riser_1x2_2u',         'riser',          dict(length=2, height=2)),
    ('riser_1x2_4u',         'riser',          dict(length=2, height=4)),
    ('riser_1x2_8u',         'riser',          dict(length=2, height=8)),
    # track
    ('track_short_40',       'track_straight', dict(length=1, drop=1)),
    ('track_straight_80',    'track_straight', dict(length=2, drop=1)),
    ('track_straight_160',   'track_straight', dict(length=4, drop=2)),
    ('track_steep_80',       'track_straight', dict(length=2, drop=3)),
    ('track_curve_right',    'track_curve',    dict(direction='right')),
    ('track_curve_left',     'track_curve',    dict(direction='left')),
    ('track_wave_160',       'track_wave',     dict()),
    ('track_stairs_80',      'track_stairs',   dict()),
    ('track_merge_left',     'track_merge',    dict(side='left')),
    ('track_merge_right',    'track_merge',    dict(side='right')),
    # features
    ('helix',                'helix',          dict()),
    ('vortex_funnel',        'vortex_funnel',  dict()),
    ('hopper',               'hopper',         dict()),
    ('hopper_gate',          'hopper_gate',    dict()),
    # mechanisms
    ('switch_tile',          'switch_tile',    dict()),
    ('switch_rocker',        'switch_rocker',  dict()),
    ('paddle_tile',          'paddle_tile',    dict()),
    ('paddle_wheel',         'paddle_wheel',   dict()),
    ('tipper_frame',         'tipper_frame',   dict()),
    ('tipper_tray_3',        'tipper_tray',    dict(marbles=3)),
    ('tipper_tray_2_seesaw', 'tipper_tray',    dict(marbles=2)),
    ('axle_pin',             'axle_pin',       dict()),
    # lift
    ('lift_base',            'lift_base',      dict()),
    ('lift_tower',           'lift_tower',     dict()),
    ('lift_screw',           'lift_screw',     dict()),
    ('lift_riser_1u',        'lift_riser',     dict(height=1)),
    ('lift_riser_2u',        'lift_riser',     dict(height=2)),
    ('lift_riser_4u',        'lift_riser',     dict(height=4)),
]

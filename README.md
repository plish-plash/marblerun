# Modular marble run

A modular marble run for 16 mm glass marbles, built on a 40 mm grid, with a motorised screw lift that keeps it running.

## Print settings

- 0.2 mm layers, PLA or PETG.
- No supports, except for `vortex_funnel`. Every part prints in the orientation it is saved in.
- `vortex_funnel` has a stepped underside, so it needs supports under its raised cells. Supports on the build plate only are enough.

| Parts | Walls | Infill | Notes |
|---|---|---|---|
| `track/`, `lift/` | 3 | 15 % | `lift_screw` (156 mm) and `lift_tower` (158 mm) need that much Z height. Use a brim on both. Print the screw upright. |
| `base/`, `risers/` | 2 | 8-10 % | |
| `features/`, `switch_tile` | 2 | 8-10 % | These are large solids and get heavy at higher infill. The vortex is about 285 cm³ gross. |
| `switch_rocker`, `paddle_wheel`, `tipper_tray` | any | any | These are thin enough to come out at 100 % infill anyway. Print them slowly. |
| `axle_pin` | any | any | Print it flat side down. The paddle wheel needs one. |
| `hopper_gate` | any | any | Print it flat. |

**Fit:** the peg/socket clearance is 0.2 mm radial. If pegs are tight, change `SOCK_R` in [marblerun/config.py](marblerun/config.py) and regenerate.

**Tipper balance:** the tray balance assumes 16 mm glass marbles (about 5.4 g) and PLA. With steel balls or very different marbles the trip point moves. Set `MARBLE_G` (and `PLA` for the filament density) in [marblerun/config.py](marblerun/config.py) and regenerate the tray to move the cups.

## How the system works

- **Grid:** 40 mm cells. **Height unit (u):** 8 mm.
- Everything locates on 10 mm pegs (on the baseplate and on top of every riser) and sockets (on the underside of every part).
- Every part has an inlet and an outlet height, measured in units above its own underside. The outlet is almost always 1u. A part drops marbles by (inlet − outlet) units, so the next part sits that many units lower.
- Support each part so that its inlet is level with the outlet feeding it. Equivalently, a part's underside sits at (its outlet height above the baseplate, in u) − 1. Stack risers under every socket to reach that height.
- Marbles run from the high end to the low end. Each inlet sits 0.6 mm below the outlet feeding it, so a joint never presents an uphill step.

## Parts

Inlet/outlet heights are in units above the part's own underside.

### `base/`: foundation
![Two baseplates joined by a clip, and the clip on its own](images/base.png)

| File | Description |
|---|---|
| baseplate_4x4 | 160 × 160 mm peg board |
| baseplate_clip | Joins two adjacent baseplates. It lies on top, with its plugs in the 22 mm holes either side of the seam. Because it sits on a cell boundary, place it where no full-width part (lift base, hopper, or a 1x2 riser across that line) covers it. |

### `risers/`: supports
Risers of any footprint and height can be generated: see [Custom sizes](#custom-sizes).

| File | Description |
|---|---|
| riser_1u / 2u / 4u / 8u | Single-cell stackable supports: 8 / 16 / 32 / 64 mm |
| riser_1x2_1u / 2u / 4u / 8u | Two-cell risers. They are stiffer than two singles and they tie neighbouring baseplates together. |

### `track/`: track sections
![Track sections in table order](images/track.png)

Straight track of any length and drop can be generated: see [Custom sizes](#custom-sizes).

| File | Footprint (cells) | Inlet / outlet | Notes |
|---|---|---|---|
| track_short_40 | 1 × 1 | 2u / 1u | straight |
| track_straight_80 | 1 × 2 | 2u / 1u | straight |
| track_straight_160 | 1 × 4 | 3u / 1u | straight |
| track_steep_80 | 1 × 2 | 4u / 1u | fast ramp |
| track_curve_left / right | 2 × 2 | 2u / 1u | 90° turn, 60 mm radius |
| track_wave_160 | 1 × 4 | 3u / 1u | Two deep dips with a crest between them that climbs back to inlet height. It needs speed, so put a track_steep_80 right before it. A marble arriving faster than one released at the top of that ramp gets a moment of air over the crest. |
| track_merge_left / right | 2 × 3 | 3u / 1u | The main line runs straight through. The side inlet comes in from the left (or right) one row up, also at 3u. |

### `features/`: large effect pieces
![Helix, vortex funnel (top and stepped underside) and hopper; below, the hopper with its gate in, the gate, and the stairs](images/features.png)

| File | Footprint (cells) | Inlet / outlet | Notes |
|---|---|---|---|
| helix | 3 × 3 | 7u / 1u | Full 360° loop. The outlet is in line with the inlet, and the loop sits to the right. |
| vortex_funnel | 3 × 3 | 8u / 1u | The inlet is on the left column and the outlet leaves from the middle column. Its underside is stepped: only the centre cell and the outlet cell reach the bottom, and the other seven cells are 5u up. Under those raised sockets, use risers 5u shorter (or leave them unsupported). Heights are still measured from the lowest underside. |
| hopper | 3 × 2 | 4u / 1u, or pour in | Holds roughly a dozen marbles and releases them single file. |
| hopper_gate | | | Turns the hopper into marble storage while you build. Drop its pin into the square hole in the exit lane, just before the outlet. Pull it out to let the marbles go. |
| stairs | 3 × 3 | 6u / 1u | A block of nine stairs, one per cell, with walls between them. The marble crosses the bottom row, goes up the right column, back along the top row, into the centre and out through the left column, dropping about 3.5 mm at each cell edge. The inlet and outlet are in line on the left column, like the helix. Each floor is a plane tilted 3% toward the next stair, so the marble keeps rolling between drops. |

### `mechanisms/`: moving parts
![Switch, seesaw and paddle wheel, assembled](images/mechanisms.png)

| File | Footprint (cells) | Inlet / outlet | Notes |
|---|---|---|---|
| switch_tile + switch_rocker | 3 × 3 | 3u / 1u | Alternates marbles left and right. The outlets are one cell left and one cell right of the inlet line. |
| paddle_tile + paddle_wheel | 1 × 2 | 3u / 1u | Marbles spin the wheel as they pass. |
| tipper_frame + tipper_tray_2 | 1 × 4 | 5u / 1u | Seesaw: holds one marble and releases both when the next arrives. Keep the cells on either side of it free. For a tipping bucket that waits for more marbles, see `tipper_tray` under [Custom sizes](#custom-sizes). |
| axle_pin | | | For the paddle wheel |

Assembly is described under [Mechanism assembly](#mechanism-assembly).

### `lift/`: motorised screw lift
![The assembled lift from both sides and in section, then lift_base from above and below](images/lift.png)

| File | Description |
|---|---|
| lift_base | Motor mount and marble inlet. The inlet is at 4u (32 mm). |
| lift_tower | Tube with the marble channel and the outlet spout. The outlet is at 20u (160 mm). |
| lift_screw | The auger |
| lift_riser_1u / 2u / 4u | These have the same footprint and pegs as lift_base. Stack them under the lift to raise the inlet and outlet together. |

## Lift

**Hardware**
- An N20 gearmotor (10 × 12 mm body, 3 mm D-shaft) running at roughly 30-100 RPM at your supply voltage. A "6 V 60 RPM" unit on 5 V USB is a good start.
- Two wires and a 5 V supply, such as an old USB cable. No screws are needed.

**Assembly**
1. Solder the wires to the motor. Feed them down through the square pocket in lift_base and out along the groove on the underside.
2. Drop the motor into the pocket, shaft up. It rests on the pocket floor. Add a dab of hot glue if it is loose.
3. Press lift_tower into the collar on the base. It only fits one way. Glue it if it is loose.
4. Drop lift_screw into the tower and turn it until the D-hole seats on the shaft.
5. The screw must turn counter-clockwise, seen from above. If it does not pick up marbles, swap the motor wires.
6. Marbles enter the base from the side with the open channel. They leave the spout at the top travelling in the same direction.

## Mechanism assembly

- **Switch:** drop switch_rocker over the pin with the nose pointing uphill. It should swing freely. If it drags, ream the hole slightly. Each marble pushes a turnstile arm that flips the nose, so marbles alternate left and right. The switch needs marbles spaced about a second apart, which the lift provides.
- **Paddle wheel:** push axle_pin through paddle_wheel and drop it into the two slots in paddle_tile.
- **Seesaw:** drop tipper_tray_2 into tipper_frame with the cups toward the inlet, so the knife edges on its sides sit in the V-grooves in the frame walls. No axle is needed. Put one marble in each side cup as a counterweight. The tray holds one marble against the gate and dumps both when the next one arrives. A tray made with `--marbles 3` or `4` goes in the same frame and holds two or three.
- While the tray is tipped, its raised back end blocks the inlet. A marble that arrives then waits on the inlet and rolls in when the tray comes back, so every marble goes through the tray.

## Demo loop

![Demo loop](images/demo_loop.png)

The marble path runs from the lift outlet through curve_right, steep, straight, curve_right, steep, curve_right, steep, straight, curve_right and short, then back into the lift inlet. The total drop is 16u, which equals the lift's rise.

**Parts:** the three lift parts, 4 track_curve_right, 3 track_steep_80, 2 track_straight_80, 1 track_short_40 and 6 baseplate_4x4.
**Risers:** 14 × 8u, 12 × 4u, 11 × 2u and 9 × 1u.

## Generating parts

Every part is generated by the Python package in [marblerun/](marblerun/). Generating needs Python 3 with numpy and scikit-image. The checks also need scipy, and the renders need Pillow. With [uv](https://docs.astral.sh/uv/), `uv sync` installs all of them into `.venv/` (then prefix commands with `uv run`). Run the commands below from the project folder.

### The standard set
```
python -m marblerun list                  # every generator and its options, then the standard set
python -m marblerun build                 # rebuild every standard part into stl/<folder>/
python -m marblerun build track           # one folder
python -m marblerun build "riser_1x2_*"   # names or wildcard patterns
```
A full build takes about 15 seconds.

### Custom sizes
`make` generates one part with your own parameters. The file goes into that part's folder and is named after the parameters.

```
python -m marblerun make riser --width 2 --length 3 --height 5     # stl/risers/riser_2x3_5u.stl
python -m marblerun make riser --height 3                          # stl/risers/riser_3u.stl
python -m marblerun make track_straight --length 3 --drop 2        # stl/track/track_straight_120_2u.stl
python -m marblerun make lift_riser --height 3                     # stl/lift/lift_riser_3u.stl
python -m marblerun make baseplate --width 2 --length 4            # stl/base/baseplate_2x4.stl
python -m marblerun make riser --help                              # options for any generator
```

| Generator | Options | Notes |
|---|---|---|
| riser | `--width` `--length` (cells), `--height` (u) | Pegs on top of and sockets under every cell. Adjacent cells are joined into one solid block. |
| track_straight | `--length` (cells), `--drop` (u) | The outlet is at 1u and the inlet at (1 + drop)u. The file is named `track_straight_<length in mm>_<drop>u`. |
| lift_riser | `--height` (u) | Lift footprint |
| baseplate | `--width` `--length` (cells) | |
| track_curve, track_merge | `--direction` / `--side` | left or right |
| tipper_tray | `--marbles` | How many marbles it takes to tip it: 2 (the seesaw, the default), 3 or 4. The frame is the same for all of them. |
| axle_pin, paddle_wheel | `--length`, `--blades` | |

Heights and drops accept fractions, but whole units keep everything on the height grid. Every `make` also takes `--name` (file name), `--out` (output folder instead of `stl/`) and `--voxel` (mesh resolution in mm: smaller is smoother but slower).

### Checks and previews
```
python -m marblerun check          # every check below (about 8 minutes, mostly the lift simulation)
python -m marblerun check tracks   # a ball rolls through every special part; moving parts clear their frames
python -m marblerun check lift     # base/tower fit, plus a ball carried through the lift by the turning screw
python -m marblerun check vortex switch   # just the named parts (--list shows them; -v shows progress)
python -m marblerun render         # regenerate every image in images/ (about 25 seconds)
python -m marblerun render demo    # just the demo loop; also prints its parts list
python -m marblerun render track   # just one category: base, track, features, mechanisms or lift
```

To inspect one part or assembly while changing it:
```
python -m marblerun render part switch --cut "y>56" --az -140   # quick look, written to cache/preview_switch.png
python -m marblerun probe thin switch_tile        # anything thinner than 1.2 mm (--min to change)
python -m marblerun probe floor vortex_funnel     # per cell: underside height and the lowest surface above it
python -m marblerun probe ball vortex_funnel --seed 0,2,71.4   # how low a released ball gets, along Y
```
Names can be catalog parts or assemblies (switch, paddle, tipper, lift, baseplates); `--q` poses an assembly's moving part. `render part` takes `--el` below 0 to look from underneath and `--cut` for a section.
Each check prints PASS or FAIL with what it measured, and `check` exits with status 1 if anything fails. Run the checks for the parts you changed, then `render` so the images stay in sync. The category images and their assemblies are defined in [render.py](marblerun/render.py). Meshes are cached in `cache/`, and the cache is rebuilt automatically whenever the geometry code changes.

### How the code is organised
| File | Contents |
|---|---|
| [config.py](marblerun/config.py) | Shared dimensions: grid, height unit, marble, track cross-section, peg/socket fit, marble mass. Changing one here changes every part. |
| [parts/](marblerun/parts/) | The generators, one module per `stl/` folder. Part-specific dimensions (lift height `OUT_U`, screw pitch, motor pocket, switch and tipper geometry) are constants at the top of each module. |
| [catalog.py](marblerun/catalog.py) | The standard set: file name, generator and parameters for each part `build` makes |
| [assemblies.py](marblerun/assemblies.py) | Parts posed together: the switch, paddle wheel, tipper, lift and joined baseplates. Each moving part's pose is a function of its motion (rocker angle, tray tilt, ...). The checks and the images both use these. |
| [sdf.py](marblerun/sdf.py) | Shape primitives: boxes, rounded rectangles, pegs, sockets, channel profiles |
| [registry.py](marblerun/registry.py) | `Shape`, the `@generator` decorator and the generator registry |
| [mesh.py](marblerun/mesh.py) | Marching cubes and the STL writer |
| [checks/](marblerun/checks/), [render.py](marblerun/render.py), [probe.py](marblerun/probe.py) | Geometry checks, preview images, and inspection tools |

Each part is a *signed distance function*: a function of (X, Y, Z) that is negative inside the solid. Unions, intersections and cuts are `min`/`max` combinations, and marching cubes turns the result into a mesh. Track parts share a frame: the inlet is at (0, 0) heading +Y, and the underside is at z = 0.

**Adding a part:** write a function in the relevant `parts/` module that returns a `Shape(sdf, bbox, voxel)`, and decorate it with `@generator(folder=...)`. Give each parameter a type and a default. It then appears in `list` and `make` automatically, with one option per parameter. To include it in `build`, add a line to `catalog.py`. A new module also needs adding to [parts/\_\_init\_\_.py](marblerun/parts/__init__.py). See `riser` in [parts/risers.py](marblerun/parts/risers.py) for a short example.

## Status

Many of the parts have been printed and work well.

Everything was also checked digitally:
- All meshes are watertight.
- No parts interfere with each other.
- A 16 mm ball clears the whole lift path and can travel from inlet to outlet through every track.
- The demo loop closes.
- The switch only releases a ball once the rocker has fully flipped.
- The switch rocker, the trays and the wheel do not collide with their frames through their motion.
- The tray stops the ball at the gate at rest and releases it when tipped.

Friction, bounce and timing are not simulated, so the mechanisms are the parts most likely to need tuning.

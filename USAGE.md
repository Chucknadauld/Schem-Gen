# Schem Gen — quick guide

## The one command

```sh
uv run schemgen convert MODEL -o out/NAME --size 250 --palette survival-cheap --render all --report --install
```

`MODEL` is a `.obj`, `.stl`, `.glb`/`.gltf`, `.png`/`.jpg` (pixel art) or `.vox`. Everything the
run produces goes into **one folder, `out/NAME/`**:

| file | what it is |
|---|---|
| `NAME.litematic` | the schematic. Copy to Minecraft's `schematics/` folder (macOS: `~/Library/Application Support/minecraft/schematics/`, Windows: `%APPDATA%\.minecraft\schematics\`, Linux: `~/.minecraft/schematics/`) or pass `--install`, then load it with Litematica (or `//schem load` in FAWE). |
| `png/iso.png`, `png/top.png`, `png/north …west.png` | previews (`--render all`). Look at these before you place anything. |
| `viewer.html` | always written: open it in a browser and fly around the build (orbit, zoom, layer slider). |
| `report.txt` | what to gather: full shulkers, full stacks, loose blocks per block type, then the total (`--report`). `report.json` is the same data for the tool. |
| `cache_voxels.npz`, `cache_blocks.npz` | intermediates kept by `--cache`; delete freely. |

`-o out/NAME` picks the folder and file name. `-o out/NAME.schem` (or `.litematic`, `.schematic`,
`.nbt`, `.mcfunction`, `.zip`, `.glb`, `.json`) picks the format too; give `-o` several times for several
formats. Without `-o` the folder is named after the model.

## Studio — tweak live, then export

```sh
uv run schemgen studio MODEL --size 250 --palette survival-cheap
```

Opens a page in your browser with the full-size build in 3D (drag to orbit, wheel to zoom) and
controls that re-match the blocks as you move them: rotation, size, mirror, hollow; brightness,
contrast, saturation, gamma, auto levels, quantise, dither, k-means; smoothness, lighting; and a
palette editor (texture swatches, search, all/none/invert, paste a list of blocks you have, a
per-block **bias** slider that makes the matcher use a block more or less, and **save palette**,
which makes it a name you can use with `--palette`). The "Blocks needed" panel updates live.
Anything you change gets a ↺ next to it that puts it back to the value the studio started with
(your config + flags); each section header gets a **reset**, and **reset everything** sits at the top.
**Export full run** writes the normal run folder plus `project.yaml`; re-create the exact result
later with `schemgen convert --config out/NAME/project.yaml`. **Also copy to Minecraft** (on by
default) copies the schematic into your schematics folder too (`export.install_dir` in your config,
shown under the button); an existing file of the same name is left alone unless `install_force: true`.
three.js is bundled, so the studio and `viewer.html` work offline and with ad blockers on.
The 3D view (studio and `viewer.html`) and the PNG previews in `out/NAME/png/` (iso, top, sides,
slices) all draw the build the way Minecraft does: the real block
textures, the game's face brightness (top 1.0, north/south 0.8, east/west 0.6, bottom 0.5) and
smooth-lighting corner shadows, 70° field of view, daytime sky. Untick **Minecraft textures** to
see flat average colours instead (useful for judging the colour match, not what you will get).
For the PNGs the same switch is `--render-colours block` (flat) or `voxel` (the model's own colours).

### Saving favourites
In the studio's **Saved** section (top of the panel), type a name and press **save**: the model
and every setting (rotation, size, colour sliders, palette with your block picks and biases…)
go to `~/.schemgen/projects/NAME.yaml`. Nothing is exported. Later:
```sh
uv run schemgen studio                 # list saved projects
uv run schemgen studio "skull vivid"   # reopen one (quote names with spaces)
```
Inside a running studio, **open** next to a saved name switches to it (another model is fine).
Save again under the same name to update it. A `project.yaml` from **Export full run** opens the
same way: `schemgen studio out/NAME/project.yaml`. Saved projects keep only the look; export and
install settings always follow your config.

### Comparing versions side by side
Start a studio per model or per variant in separate terminals. Each takes the next free port
(8766, 8767, …) and opens its own tab, so you can tile the tabs and compare:
```sh
uv run schemgen studio model.glb                                   # your defaults
uv run schemgen studio model.glb --smoothness 0.8 --palette wool   # a variant
```
Several `convert` runs can also go at once; give each its own `-o out/NAME`.

## Your settings file

`schemgen config init` writes `~/.schemgen/config.yaml` with commented examples. Put your
Minecraft schematics folder, default size, palette or anything else there; flags still win.
`schemgen config show` prints what is in effect. A `schemgen.yaml` in the current folder
layers on top for a project. Saved palettes live in `~/.schemgen/palettes/`.

## Typical workflow

1. **Look first**: `--render all --report` and open `viewer.html` or `png/iso.png`. Too tall/wide? change `--size`.
2. **Wrong way up?** `--pre swap_yz` for Z-up STLs (Thingiverse). Do not use it for `.glb`. `--pre rotate=0,90,0` turns it.
3. **Colours off?** The default already uses a fine colour grid (`quantise 32`). Try `--smoothness 0.5` for flatter textures,
   `--vmod kmeans:clusters=16` for fewer colours, or another palette.
4. **Too many block types to carry?** `--bmod merge_rare:min_count=200`, or `--palette wool`, or
   `--palette-from-counts out/NAME/report.json` to lock a palette you already gathered.
5. **Hollow it** to save blocks: `--vmod hollow_fill:mode=hollow` (the voxelisers already produce shells; `--algorithm solid` fills).
6. **Iterate cheaply**: add `--cache`; re-runs that only change palette/smoothness/block modifiers skip voxelisation.

## Flags

**Size and shape**
- `--size N` — blocks along the constraint axis (default 80). `--axis x|y|z|longest` picks the axis (default y = height);
  `longest` fits the model's longest side to N, so models lying on their side come out the same overall size.
- `--size-xyz W H D` — fit to an exact box instead. `--voxel-size U` — world units per block instead.
- `--pre OP` — mesh ops before voxelising, repeatable: `swap_yz`, `rotate=rx,ry,rz`, `scale=2`, `mirror=x`,
  `center`, `drop_to_floor`, `decimate=target_tris=200000`, `script=file.py`.
- `--algorithm ray|bvh_ray|ncrb|bvh_ray_thickness|solid` — how the surface is sampled (default `ray`; `bvh_ray` same
  result, `ncrb` tighter shell, `bvh_ray_thickness` two-thick walls, `solid` filled).
- `--fill-interior` — fill enclosed interiors. `--no-multisample` — faster, noisier texture sampling.
- `--overlap average|first` — colour when several surfaces hit one block.

**Colours → blocks**
- `--palette NAME|file.json` — allowed blocks. Presets: `all`, `colourful`, `greyscale`, `schematic-friendly`,
  `obsidian-only`, `wool`, `concrete`, `terracotta`, `natural-stone`, `survival-cheap`, `greys-and-blacks`.
  `schemgen palette list|show NAME|preview NAME` to see them.
- `--include GLOB` / `--exclude GLOB` — tweak a palette (`--exclude "*_terracotta"`), repeatable.
- `--palette-from-counts report.json` — palette = the blocks a previous build used.
- `--smoothness 0..2` — higher prefers flat-looking blocks (concrete, wool) over noisy ones (default 0.2).
- Per-block bias lives in palette files (`"bias": {"minecraft:obsidian": -0.1}`, negative = use it more); set it in the studio.
- `--fallable replace_falling|replace_fallable|do_nothing` — what to do with sand/gravel (default: replace ones that would fall).
- `--no-contextual` — match on the block's average colour instead of its visible faces.
- `--colour-space rgb|lab` — distance metric for matching.
- `--lighting --light-threshold N` — swap blocks that would sit in darkness for glowing ones.
- `--atlas FILE` — use another Minecraft version's textures (see below).

**Modifiers** (repeatable, run in order; `name:key=value,key=value`)
- `--vmod` on voxel colours, before matching: `quantise:factor=32` (default), `dither:mode=ordered,magnitude=32` (default),
  `adjust:brightness=0.1,contrast=1.2,saturation=1.3,gamma=1`, `auto_levels`, `noise:scale=0.1,magnitude=20`, `kmeans:clusters=16`, `median_cut:count=16`, `palette_snap:file=colours.txt`,
  `remap:from=#ff0000,to=#0000ff,influence=40`, `hollow_fill:mode=hollow|fill`, `downsample:factor=2`,
  `crop:min=0,0,0,max=50,50,50`, `translate:offset=0,10,0`, `mirror:axis=x`, `rotate90:axis=y,times=1`, `script:path=f.py`.
  `--no-default-vmods` drops the default quantise+dither.
- `--bmod` on finished blocks: `replace:from=*_concrete_powder,to=sand`, `restrict:allow=*_wool`,
  `merge_rare:min_count=200`, `strip_unsupported`, `script:path=f.py`.

**Output**
- `-o PATH` — folder/file as explained above, repeatable for several formats.
- `--mc-version 1.21` — target version written into the file (default 1.20.1). `--no-gzip` — Meteor-style plain NBT.
- `--region-max 256` — split a huge `.litematic` into regions. `--datapack DIR --namespace NS` — with a `.mcfunction` output.
- `--gltf-mode blocks|voxels` — textured or vertex-coloured `.glb`.
- `--render VIEW` (`iso`, `top`, `north`, `south`, `east`, `west`, `all`), `--render-colours block|voxel`, `--scale PX`, `--max-px N`,
  `--no-ao`, `--no-viewer`, `--report`, `--cache`.
- `--install` — copy the schematic straight into Minecraft's schematics folder (`--install-dir DIR` for another launcher,
  `--force` to replace a file with the same name).
- `--config project.yaml` — all of the above as a file; `--dump-config` prints the effective settings in that format.

## Art — text and pictures on a wall or floor

A separate tool for flat builds: words in any font, or a picture, one block thick (or thicker).
Same exporters, previews, report and "copy to Minecraft" as the model pipeline.

```sh
schemgen art-studio "Schem Gen"                 # live editor in the browser (port 8767)
schemgen art "Schem Gen" --font Bangers --height 69 --outline black_concrete --outline-width 2 \
    --facing east --temp netherrack --floor netherrack            # a wall on the west world border
schemgen art "Schem Gen" --corner nw --split 50                  # wraps around the NW border corner
schemgen art --image logo.png --orientation flat --facing northeast --palette wool   # floor art, rotated 45°
schemgen art "HI" --image logo.png --image-mode stencil --fill gold_block --height 30
schemgen fonts list | preview --text "Hello" -o out/fonts.png | install "Rubik Pixels"
```

- **Size**: `--height` (default 69) or `--width`; the other follows the shape of the text (`--size-by height|width`).
  `--stretch` uses both numbers and stretches the design to fit them. Sizes are the whole design, outline included.
  **weight** lowers the ink threshold for bolder letters.
- **Blocks**: `--fill`, `--outline` + `--outline-width` (outside grows, inside eats in), per-letter blocks with
  `--letter-blocks "obsidian|gold_block"` / `--letter-outlines "red_wool|"` (one entry per letter, repeating along the
  text; an empty entry keeps the default; the studio shows a box per letter), `--shadow` + `--shadow-offset X,Y`,
  `--background` + `--padding`, `--back` (layers behind the front when `--depth` > 1). Every one takes a block or a
  weighted mix: `stone*3, cobblestone`. `--seed` reshuffles a mix.
- **Walls**: `--facing` is the way the front points (the west border wall faces east), eight directions; a diagonal is a
  staircase and the design is squashed by 1/√2 so it reads right (`--no-diagonal-compensate` to keep it). `--temp` puts a temp
  block directly in front of every design block, 1:1 (for printing behind the 2b2t world border), `--floor` a strip under it to stand on.
  `--corner nw|ne|sw|se --split N` puts columns `0..N-1` on the wall you read first and the rest on the other wall.
- **Flat**: `--facing` is where the top of the text points; `--view-from below` mirrors a ceiling piece so it reads right.
- **Pictures**: `colour` mode goes through the normal palette/quantise/dither/smoothness; `stencil` mode thresholds the
  picture into the fill block (`--image-threshold`, `--image-invert`). Transparent pixels are air. Text sits on top.
- **Special blocks**: anvils, enchanting table, respawn anchor, heavy core and ender chest are in the atlas (drawn as
  cubes in previews). `schemgen/atlas/data/extra-blocks.json` lists them; `schemgen atlas add --jar CLIENT.jar` refreshes.
- **Fonts**: 106 bundled (bold, graffiti, horror, retro, sci-fi, pixel, script, stencil, western), everything installed on
  your system, anything in `~/.schemgen/fonts/`, and two built-in pixel fonts: `pixel` (5×7) and `pixel 3x5` (the smallest
  readable text, 5 blocks high). Pixel fonts only scale in whole steps (7, 14, 21… or 5, 10, 15…) unless you tick
  stretch; TrueType fonts take any height. `schemgen fonts preview` draws them all.
- Previews: with a temp layer the front view only shows netherrack (as in the game); `png/design.png` shows the design alone,
  and the studio has a "show temp layer + floor" toggle. Saved designs live next to the model projects
  (`schemgen art-studio` lists them; `schemgen art --config out/NAME/project.yaml` reproduces an export).

## Other commands

```sh
schemgen render  out/NAME/NAME.litematic --view iso            # previews of an existing schematic
schemgen report  out/NAME/NAME.litematic                        # block list of an existing schematic
schemgen view    out/NAME/NAME.litematic                        # writes viewer.html next to it
schemgen export  out/NAME/NAME.litematic -o out/NAME/NAME.schem # convert between formats
schemgen palette list | show wool | preview wool                # palettes
schemgen atlas build --jar ~/Library/Application\ Support/minecraft/versions/1.21.4/1.21.4.jar --out atlases/mc1214.atlas.json
schemgen generate --script heart.py -o out/heart --palette wool  # build from a Python script instead of a model
schemgen voxelise MODEL -o v.npz / assign v.npz -o b.npz / export b.npz -o x.litematic   # stage by stage
```

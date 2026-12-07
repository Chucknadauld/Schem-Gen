# Schem Gen — quick guide

Two ways to use it: the **app** in your browser (start here) and the **command line** for
scripted runs. Both make the same things and share your palettes and settings.

## The app

Double-click **Start Schem Gen** (`.bat` on Windows, `.command` on a Mac; see the README), or in
a terminal:

```sh
uv run schemgen
```

Opens the home screen in your browser. Leave the text window open while you work; **Quit Schem
Gen** in the home screen's ⋯ menu (or Ctrl-C, or closing the window) stops it.

- **Turn a 3D model into blocks**: drop a `.glb`, `.gltf`, `.vrm`, `.obj` (with its `.mtl` and
  textures), `.stl`, `.vox` or `.png` anywhere on the page, or a folder or `.zip` of them. It opens
  in a studio. No model at hand? **Try a sample** opens the bundled mannequin or skull.
- **Text or a picture on a wall**: starts a flat design (see [Art](#art--text-and-pictures-on-a-wall-or-floor)).
- **Your projects**: everything you saved or exported, with a picture. Click to reopen; the ⋯ on a
  card renames, duplicates or deletes it. **Open now** lists studios that are still running, so
  closing a tab loses nothing.

Shortcuts straight into a studio: `schemgen studio MODEL` (add any `convert` flag, e.g.
`--size 250 --palette wool`, to set where it starts), `schemgen studio "saved name"`,
`schemgen studio out/NAME/project.yaml`, `schemgen art-studio "Hello"`.
`schemgen studio --list` and `schemgen art-studio --list` print what is saved.

### The model studio

The build is drawn the way Minecraft draws it: real block textures, the game's face brightness and
corner shadows, 70° field of view. Drag to orbit, right-drag to pan, wheel to zoom. Under the
view: camera buttons (3D, Front, Back, Left, Right, Top, Bottom, fit), a **Layers** slider that
cuts the build open, the ground **Grid** (bold line every 16 blocks by default, one chunk) and
**Textures** (off shows flat average colours, for judging the colour match).

The panel on the right has five tabs:

| tab | what is there |
|---|---|
| **Shape** | Size and which side it measures; **Compare sizes** (the model at six sizes from the front, each with a close-up of the face, its block count and whether your stash covers it; click one to use it); each side separately; quarter-turn buttons and fine rotation; stand up a Z-up model; mirror; cut off the bottom or top (e.g. the legs, for a bust: a flat cut at one layer, with or without a floor over the cut, loose bits removed); hollow / fill the inside; surface method. Changes here rebuild the shape when you let go (a few seconds on big models). |
| **Pose** | Bend the model at its joints (see [Posing](#posing)): ready-made poses, dragging joints, rotation rings, mirroring, your own saved poses; adding a skeleton to a model that has none. |
| **Colour** | **Try different looks** (the model built eight ways — auto tone, lights, little dither, contrast, vivid, calm textures — side by side; click one) and **Auto everything**; brightness, contrast, saturation, gamma; **auto tone** (0–100%: fixes dull or dark models without washing skin out, and says what it did); **light & shadows**: drag the sun on the ball, click the spot on the model you want lit, light it from where the camera is, or pick a preset (a sun in the 3D view shows where the light is); colour steps (quantise), dithering, limit colours (k-means). Near-instant. |
| **Blocks** | The palette: pick a ready-made one, then click blocks on or off (right-click selects one without changing it). Search, filter by family, sort by colour. For the selected block, a "use it less / more" slider (the per-block bias). The ⋯ saves the palette, pastes a list of block names, or copies it. Below: calm textures (smoothness), falling blocks, fewest of a kind, and advanced matching. |
| **Materials** | What to gather, in shulker boxes, stacks and blocks, with a search and "copy list". Hover a row for Less / More / ✕ (take that block out of the palette). With a stock palette each row shows how many you own. Notes about the build (stock swaps, falling blocks) appear at the top. |

Most groups have an **Auto** button that picks good settings for this model and says why (for
dithering it measures how far your model's colours sit from your palette's blocks); undo puts
them back.

**Touch up** (under the view, or `P`): paint, add or remove blocks right on the build, or pick a
block from it (Alt-click in any mode). Brush sizes 1–8 blocks; the block can be a mix
(`stone*3, cobblestone`) for a random scatter. Touch-ups are saved with the project, survive a
change of size (they scale with it), and come after every automatic step, but the gravity check
still runs last: painted sand never hangs over air. It works the same in the art studio.
**Before** (hold `B`, or hold the button) shows the build as it was before your last change.

Every number can be typed, dragged up or down, or stepped with ↑ ↓ (Shift = ×10). A ↺ appears
next to anything you changed and puts it back; each group has a **reset**; "Reset everything" is
in the ⋯ menu. **Undo / redo** (⌘Z / ⇧⌘Z) cover every change.

- **Save** (⌘S) keeps the model and every setting under the name in the top bar. Change the name
  and save again to keep a second version.
- **Export** (⌘E) writes the run folder `out/NAME/` (see below) in any of the formats, optionally
  copies the schematic into Minecraft (into the schematics folder or any folder inside it: pick one
  of yours or type a new name), and saves the project. The "done" screen opens the folder,
  the 3D viewer or the preview picture for you.
- Drop another model on a studio to swap the model and keep your colour and block settings.
- Press `?` for all the keys.

### Posing

On the **Pose** tab the view shows the model itself (not the blocks) with its joints as dots:
red on the figure's own left, blue on its right. **Model / Blocks** under the view flips to the
block build and back.

- **Ready-made poses**: click one. They are fitted to whatever skeleton the model has, so the
  same pose works on any humanoid figure. `standing`, `kneeling`, `sitting`, `running`,
  `jumping`, `laying-on-back`, `leaning`… (`schemgen pose list` prints them all).
- **By hand**: drag a joint to swing the bone that leads to it. Drag a hand or a foot and the
  whole arm or leg bends to follow (hold Shift to move only the last bone). Click a joint for
  rotation rings; click empty space (or Esc) to let go. **Straighten** resets one joint,
  **Clear pose** all of them.
- **Mirror** flips the whole pose; **Left → right** / **Right → left** copy one side to the
  other; **Move both sides together** mirrors as you drag.
- **Save this pose…** keeps it under *Your poses* for every model (`~/.schemgen/poses/`).
- **Keep the character's size** (on by default): “Size” keeps measuring the model as it came, so
  a figure that sits or lies down stays the same scale. Off stretches the posed shape to the size.
- Every change can be undone (⌘Z), and the pose is saved with the project.

**A model without a skeleton** (STL, OBJ, most statues and scans): *Add a skeleton* puts sixteen
dots on the model. Drag each onto its joint (hover a dot for its name; the other side follows,
mirrored; a dragged dot lands in the middle of the part under the pointer), check from the side,
then *Build the skeleton*. *Swap left and right* is for a figure that faces away in the Front
view. Schem Gen then works out which part of the model follows which joint by measuring
distances through the body, so a hand resting by the hip still moves with the arm. Limits: parts
that touch in the model are joined (an arm pressed against the body will drag some of the body
along), and a figure that is already in a strong pose can only be moved so far before it looks
wrong. A figure standing with arms and legs apart works best.

**Pose files** are small JSON files, written for “a person” rather than for one model:

```json
{ "format": "schemgen-pose", "version": 1, "name": "kneeling", "label": "Kneeling",
  "group": "Ground", "base": "standing",
  "bones": {
    "right_upper_leg": [-0.08, -0.05, 1],
    "right_lower_leg": [0, -1, 0.02],
    "left_upper_leg": [0.08, -1, 0.05],
    "left_lower_leg": [0, -0.05, -1],
    "upper_arm": [0.15, -0.98, 0.05],
    "head": {"dir": [0, 1, 0], "fwd": [0, 0, 1]} } }
```

Each entry says where a body part points, in the figure's own frame: +X is its left, +Y up, +Z
the way it faces. An arm points from shoulder to elbow, a leg from hip to knee, the spine
upward. A name without `left_`/`right_` means both sides, mirrored. `fwd` adds where the part's
front faces (to turn a head or twist the hips); `{"quat": [x, y, z, w]}` is an exact rotation
(what the editor saves). Parts that are not listed follow their parent; `"base"` starts from
another pose and `"head": null` un-lists a part of it. Body parts: `hips`, `spine`, `chest`,
`upper_chest`, `neck`, `head`, and per side `shoulder`, `upper_arm`, `lower_arm`, `hand`,
`upper_leg`, `lower_leg`, `foot`, `toes`. The stock poses are in `schemgen/poses/`; a file in
`~/.schemgen/poses/` with the same name replaces a stock one.

### Saved things live in `~/.schemgen/`

`projects/` (saved projects and their pictures), `palettes/` (your palettes, usable as
`--palette NAME`), `poses/` (your poses, usable as `--pose NAME`), `models/` (models you
dropped in), `fonts/`, `images/`, and `config.yaml`.

## The command line

```sh
uv run schemgen convert MODEL -o out/NAME --size 250 --palette survival-cheap --hollow --render all --report --install
```

`MODEL` is a `.obj`, `.stl`, `.glb`/`.gltf`/`.vrm`, `.png`/`.jpg` (pixel art) or `.vox`. Everything the
run produces goes into **one folder, `out/NAME/`**:

| file | what it is |
|---|---|
| `NAME.litematic` | the schematic. Copy to Minecraft's `schematics/` folder (macOS: `~/Library/Application Support/minecraft/schematics/`, Windows: `%APPDATA%\.minecraft\schematics\`, Linux: `~/.minecraft/schematics/`) or pass `--install`, then load it with Litematica (or `//schem load` in FAWE). |
| `viewer.html` | always written: open it in a browser and fly around the build (same view and buttons as the studio). `--open` opens it for you. |
| `project.yaml` | every setting of the run. `schemgen convert --config out/NAME/project.yaml` repeats it exactly; `schemgen studio out/NAME/project.yaml` opens it for live tweaking. |
| `png/iso.png`, `png/top.png`, `png/north …west.png` | previews (`--render all`). |
| `report.txt` | what to gather: full shulkers, full stacks, loose blocks per block type, then the total (`--report`). `report.json` is the same data for the tool. |
| `cache_voxels.npz`, `cache_blocks.npz` | intermediates kept by `--cache`; delete freely. |

`-o out/NAME` picks the folder and file name. `-o out/NAME.schem` (or `.litematic`, `.schematic`,
`.nbt`, `.mcfunction`, `.zip`, `.glb`, `.json`) picks the format too; give `-o` several times for several
formats. Without `-o` the folder is named after the model. Several runs can go at once; give
each its own `-o`.

**Batch** (home screen, or `schemgen batch`): many models built with one look, the settings of a
saved project (or what a new studio starts with) minus that project's rotation, pose and
touch-ups. Each model gets its own `out/NAME/` and is saved as a project to open and touch up:

```sh
uv run schemgen batch ~/Downloads/statues/ --like braid_woman --size 220 --install --folder gooner
```

`schemgen --help` is the overview; `schemgen convert --help` (and every other command) lists its
options with examples.

## Typical workflow

1. **Look first**: open it in the studio, or `--render all --report --open`. Too tall/wide? change the size.
2. **Wrong way up?** "Stand it up" / `--swap-yz` for Z-up STLs (Thingiverse). Do not use it for `.glb`.
   Quarter-turn buttons / `--rotate 0,90,0` turn it.
3. **Colours off?** The default already uses a fine colour grid (`quantise 32`). Try more "calm textures" /
   `--smoothness 0.5`, "limit colours" / `--colours 16`, or another palette.
4. **Too many block types to carry?** "Fewest of a kind" / `--min-per-block 200`, or `--palette wool`, or
   `--palette-from-counts out/NAME/report.json` to lock a palette you already gathered.
5. **Hollow it** to save blocks: the Hollow switch / `--hollow` (`--algorithm solid` or "fill the inside" fills).
6. **Iterate cheaply** on the command line: add `--cache`; re-runs that only change palette/smoothness/block
   steps skip voxelisation.

## Flags

**The model**
- `--rotate X,Y,Z` — degrees around each axis. `--swap-yz` — stand up a Z-up model. `--mirror x|y|z`.
- `--pose NAME|file.pose.json` — put a model that has a skeleton (a rigged `.glb`/`.vrm`, or a project
  whose skeleton you placed in the studio) in a pose before it becomes blocks. `schemgen pose list`
  shows the names, `schemgen pose show NAME` prints one, `schemgen pose path` is where yours are kept.
  In a project file: `preprocess: [{pose: kneeling}]`. The pose always applies to the model as
  imported, before turning or mirroring; `size` keeps meaning the unposed model's size
  (`{pose: {pose: kneeling, keep_scale: false}}` to fit the posed shape instead).
- `--pre STEP` — any other mesh step, repeatable, in order: `scale=2`, `translate=0,10,0`, `center`,
  `drop_to_floor`, `decimate=target_tris=200000`, `script=file.py` (also `swap_yz`, `rotate=rx,ry,rz`, `mirror=x`).

**Size and shape**
- `--size N` — blocks along the side `--axis` picks (default 80). `--axis x|y|z|longest` (default y = height);
  `longest` fits the model's longest side to N, so models lying on their side come out the same overall size.
- `--size-xyz W H D` — fit to an exact box instead. `--voxel-size U` — model units per block instead.
- `--hollow` — keep only the outer shell. `--fill-interior` — fill enclosed interiors.
- `--algorithm ray|bvh_ray|ncrb|bvh_ray_thickness|solid` — how the surface is sampled (default `ray`; `bvh_ray` same
  result, `ncrb` tighter shell, `bvh_ray_thickness` two-thick walls, `solid` filled).
- `--no-multisample` — faster, noisier texture sampling. `--overlap average|first` — colour when several surfaces hit one block.

**Colours**
- `--colours N` — reduce the model to N colours before matching.
- `--bmod line_inside:block=crying_obsidian` (`,layers=2` for more) — plate the inside of a hollow shell with one
  layer of a block, right behind the outer shell (studio: Shape tab → Inside → “Line the inside with”).
- `--good-lighting [AMOUNT]` — soft light from all around and above baked into the colours (step `good_light:amount=1`),
  so the shape shows from every side; `--light FROM,HEIGHT` is a single lamp instead.
- `--vmod` — colour/voxel steps, repeatable, in order (`name:key=value,key=value`): `quantise:factor=32` (default),
  `dither:mode=ordered,magnitude=32` (default), `adjust:brightness=0.1,contrast=1.2,saturation=1.3,gamma=1`,
  `auto_tone:strength=1` (dull/dark models brighter without washing out; `auto_levels` is the older plain stretch),
  `good_light:amount=1`, `less_pink:amount=1` / `less_yellow:amount=1` (pinkish / yellowish skin toward a warm skin hue; other colours untouched), `light:azimuth=-35,elevation=35,strength=0.4`, `noise:scale=0.1,magnitude=20`, `kmeans:clusters=16`, `median_cut:count=16`,
  `palette_snap:file=colours.txt`, `remap:from=#ff0000,to=#0000ff,influence=40`, `hollow_fill:mode=hollow|fill`,
  `cut:below=0.45,above=0` (cut off that share of the height: flat, cut face closed, broken-off bits removed;
  `cap=false` / `tidy=false` turn those off), `downsample:factor=2`, `crop:min=0,0,0,max=50,50,50`, `translate:offset=0,10,0`, `mirror:axis=x`,
  `rotate90:axis=y,times=1`, `script:path=f.py`. `--no-default-vmods` drops the default quantise+dither.
  `--colours` and `--hollow` are shortcuts for `kmeans` and `hollow_fill`; they replace a step of the same name.

**Blocks**
- `--palette NAME|file.json` — allowed blocks. Presets: `all`, `colourful`, `greyscale`, `schematic-friendly`,
  `obsidian-only`, `wool`, `concrete`, `terracotta`, `natural-stone`, `survival-cheap`, `greys-and-blacks`, plus
  the ones you saved. `schemgen palette list|show NAME|preview NAME` to see them. A mistyped name suggests the closest.
- `--include GLOB` / `--exclude GLOB` — tweak a palette (`--exclude "*_terracotta"`), repeatable.
- `--palette-from-counts report.json` — palette = the blocks a previous build used.
- `--smoothness 0..2` — higher prefers flat-looking blocks (concrete, wool) over noisy ones (default 0.2).
- `--min-per-block N` — block types used fewer than N times are swapped for the nearest block that stays.
- Per-block bias lives in palette files (`"bias": {"minecraft:obsidian": -0.1}`, negative = use it more); set it in the studio.
- `--fallable replace_falling|replace_fallable|do_nothing` — what to do with sand/gravel (default: replace ones that would fall).
- `--no-contextual` — match on the block's average colour instead of its visible faces.
- `--colour-space rgb|lab` — distance metric for matching.
- `--lighting --light-threshold N` — swap blocks that would sit in darkness for glowing ones.
- `--atlas FILE` — use another Minecraft version's textures (see below).
- `--bmod` — steps on the finished blocks: `replace:from=*_concrete_powder,to=sand`, `restrict:allow=*_wool`,
  `merge_rare:min_count=200` (same as `--min-per-block`), `strip_unsupported`, `script:path=f.py`.

**Output**
- `-o PATH` — folder/file as explained above, repeatable for several formats.
- `--mc-version 1.21` — target version written into the file (default 1.20.1). `--no-gzip` — Meteor-style plain NBT.
- `--region-max 256` — split a huge `.litematic` into regions. `--datapack DIR --namespace NS` — with a `.mcfunction` output.
- `--gltf-mode blocks|voxels` — textured or vertex-coloured `.glb`.
- `--render VIEW` (`iso`, `top`, `north`, `south`, `east`, `west`, `all`), `--render-colours block|voxel`, `--scale PX`, `--max-px N`,
  `--no-ao`, `--no-viewer`, `--report`, `--cache`, `--open`.
- `--install` — copy the schematic straight into Minecraft's schematics folder (`--install-dir DIR` for another launcher,
  `--force` to replace a file with the same name).
- `--config project.yaml` — all of the above as a file; `--dump-config` prints the effective settings in that format.

## Art — text and pictures on a wall or floor

A separate tool for flat builds: words in any font, or a picture, one block thick (or thicker).
Same exporters, previews, materials list and "copy to Minecraft" as the model pipeline.

In the app: **Text or a picture on a wall** on the home screen, or `schemgen art-studio "Schem Gen"`.
Its tabs:

| tab | what is there |
|---|---|
| **Text** | The words; set the height or the width (the other follows) or stretch to both; the font list shows your own text in every font, with a search and categories; boldness, letter gap, line gap, alignment. |
| **Picture** | Drop a picture on the page or choose one; use it as coloured blocks (palette, colour steps, dithering, calm textures) or as a one-block stencil (ink cut-off, invert); picture size; move the text over it. |
| **Blocks** | Click a block field to pick from a searchable grid; "Mix several" scatters more than one block with weights. Letters, outline (width, outside/inside), a different block per letter (click a letter, or type a repeating pattern), shadow, background and margin, thickness and the layers behind. |
| **Placement** | Wall or floor/ceiling; a compass for which way it faces; wrap around a world-border corner and where to turn; temp layer and floor strip for printing behind the border. |
| **Materials** | What to gather. |

"Face on" under the view looks straight at the design. With a temp layer or floor strip, a
**Temp layer + floor** button shows or hides them (hidden by default so you can see the design;
in the game they cover it from the front).

On the command line:

```sh
schemgen art "Schem Gen" --font Bangers --height 69 --outline black_concrete --outline-width 2 \
    --facing east --temp netherrack --floor netherrack            # a wall on the west world border
schemgen art "Schem Gen" --corner nw --split 50                  # wraps around the NW border corner
schemgen art --image logo.png --orientation flat --facing northeast --palette wool   # floor art, rotated 45°
schemgen art "HI" --image logo.png --image-mode stencil --fill gold_block --height 30
schemgen art "Chuck" --image logo.png --image-place right --image-blocks "red_wool,yellow_wool" \
    --add-text "0mode;font=pixel;height=7;fill=gold_block;place=below"   # picture beside the text, a second text under it
schemgen fonts list | preview --text "Hello" -o out/fonts.png | install "Rubik Pixels"
```

- **Size**: `--height` (default 69) or `--width`; the other follows the shape of the text (`--size-by height|width`).
  `--stretch` uses both numbers and stretches the design to fit them. Sizes are the whole design, outline included.
  `--weight` lowers the ink threshold for bolder letters (the studio's Boldness slider is the same thing, turned round).
- **Blocks**: `--fill`, `--outline` + `--outline-width` (outside grows, inside eats in), per-letter blocks with
  `--letter-blocks "obsidian|gold_block"` / `--letter-outlines "red_wool|"` (one entry per letter, repeating along the
  text; an empty entry keeps the default), `--shadow` + `--shadow-offset X,Y`,
  `--background` + `--padding`, `--back` (layers behind the front when `--depth` > 1). Every one takes a block or a
  weighted mix: `stone*3, cobblestone`. `--seed` reshuffles a mix.
- **Walls**: `--facing` is the way the front points (the west border wall faces east), eight directions; a diagonal is a
  staircase and the design is squashed by 1/√2 so it reads right (`--no-diagonal-compensate` to keep it). `--temp` puts a temp
  block directly in front of every design block, 1:1 (for printing behind the 2b2t world border), `--floor` a strip under it to stand on.
  `--corner nw|ne|sw|se --split N` puts columns `0..N-1` on the wall you read first and the rest on the other wall.
- **Flat**: `--facing` is where the top of the text points; `--view-from below` mirrors a ceiling piece so it reads right.
- **Pictures**: `colour` mode goes through the normal palette/quantise/dither/smoothness; `stencil` mode thresholds the
  picture into the fill block (`--image-threshold`, `--image-invert`). Transparent pixels are air. Text sits on top.
  `--image-blocks "a,b,c"` limits a colour picture to those blocks (instead of the palette); `--image-fill` gives a
  stencil picture its own block, `--image-outline` / `--image-outline-width` its own outline (−1 = the letters' width).
- **Layout**: `--image-place behind|left|right|above|below` + `--image-gap N` puts the picture next to the text;
  `--image-offset X,Y` and `--text-offset X,Y` then move either one (right, down; negative = left, up).
- **More text**: `--add-text "WORDS;key=value;…"` (repeatable) adds another text with its own `font`, `height`, `fill`,
  `outline`, `outline_width`, `align`, `weight`, `letter_spacing`, `line_spacing`. Each goes `place=below|above|left|right|over`
  everything before it, `gap=N` blocks away, then `offset=X,Y` moves it; `\n` starts a new line. In a config file
  these are the `art.texts:` list; in the studio, "More text" on the Text tab.
- **Special blocks**: anvils, enchanting table, respawn anchor, heavy core and ender chest are in the atlas (drawn as
  cubes in previews). `schemgen/atlas/data/extra-blocks.json` lists them; `schemgen atlas add --jar CLIENT.jar` refreshes.
- **Fonts**: 106 bundled (bold, graffiti, horror, retro, sci-fi, pixel, script, stencil, western), everything installed on
  your system, anything in `~/.schemgen/fonts/`, and two built-in pixel fonts: `pixel` (5×7) and `pixel 3x5` (the smallest
  readable text, 5 blocks high). Pixel fonts only scale in whole steps (7, 14, 21… or 5, 10, 15…) unless you
  stretch; TrueType fonts take any height. `schemgen fonts preview` draws them all.
- Previews: with a temp layer the front view only shows netherrack (as in the game); `png/design.png` shows the design alone.
  Saved designs live next to the model projects on the home screen (`schemgen art --config out/NAME/project.yaml`
  reproduces an export).

## Your settings file

`schemgen config init` writes `~/.schemgen/config.yaml` with commented examples. Put your
Minecraft schematics folder, default size, palette or anything else there; flags still win.
`schemgen config show` prints what is in effect. A `schemgen.yaml` in the current folder
layers on top for a project. In the app, "also copy into Minecraft" uses `export.install_dir`
from here (an existing file of the same name is left alone unless `install_force: true`), and
`studio.hollow: true` (the default) starts new model studios hollow.

## Other commands

```sh
schemgen render  out/NAME/NAME.litematic --view iso            # previews of an existing schematic
schemgen report  out/NAME/NAME.litematic                        # materials list of an existing schematic
schemgen view    out/NAME/NAME.litematic                        # writes viewer.html next to it
schemgen export  out/NAME/NAME.litematic -o out/NAME/NAME.schem # convert between formats
schemgen palette list | show wool | preview wool                # palettes
schemgen palette from-stash EXPORT.json --save-as stash         # a palette from a chest-tracker export, with stock counts
schemgen atlas build --jar ~/Library/Application\ Support/minecraft/versions/1.21.4/1.21.4.jar --out atlases/mc1214.atlas.json
schemgen generate --script heart.py -o out/heart --palette wool  # build from a Python script instead of a model
schemgen voxelise MODEL -o v.npz / assign v.npz -o b.npz / export b.npz -o x.litematic   # stage by stage
```

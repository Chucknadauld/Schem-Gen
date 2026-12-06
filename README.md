# Schem Gen

Turn a 3D model, a picture or a line of text into a Minecraft schematic.

Schem Gen is a scriptable Python recreation of the
[ObjToSchematic](https://github.com/LucasDower/ObjToSchematic) conversion engine: 3D model →
voxels → Minecraft blocks → `.litematic` / `.schem` / `.nbt` / `.mcfunction` / glTF, with PNG
previews, a 3D viewer and a block report counted in shulker boxes. It is numpy-first and built
for large builds (hundreds of blocks per axis, millions of voxels). Targets Minecraft Java 1.20+.

![The sample skull converted at 120 blocks long](docs/img/skull.png)

- **The app**, in your browser: drop a model in and tweak it live in 3D (size, colours, which
  blocks), put it in a **pose**, or design text and picture walls; save projects, export in any format.
- **Poses**: bend a figure before it becomes blocks. 56 ready-made poses (kneeling, sitting,
  running, dancing, runway struts, leaps…), or drag the joints yourself. Works on rigged models
  and, after you place a few joints, on plain ones.
- **`schemgen convert`**: model → schematic, 3D viewer, previews and a materials list in one command.
- **`schemgen art`**: flat text and picture builds (walls, floors, ceilings) in any of 106 bundled fonts.
- **Palettes**: build only from the blocks you have; presets, globs, your chest stock, or a
  palette made from a previous build's report.
- **Python hooks** at every stage, mirroring ObjToSchematic's Lua scripting API.

![Text built from gold blocks with a black concrete outline](docs/img/art.png)

## Get it running (no terminal needed)

You do not need to know Python or the command line. Schem Gen sets itself up the first time
you start it (it downloads about 150 MB once; after that it starts in a second and works offline).

1. **[Download Schem Gen](https://github.com/Chucknadauld/Schem-Gen/releases/latest/download/Schem-Gen.zip)**
   (the newest version; older ones are on the [Releases page](https://github.com/Chucknadauld/Schem-Gen/releases))
   and unzip it. Put the folder somewhere it can stay, such as Documents.
2. Open the folder and double-click the start file for your computer:

   | | |
   |---|---|
   | **Windows** | `Start Schem Gen.bat`. Windows may ask before running a downloaded file: on “Windows protected your PC” click **More info**, then **Run anyway**; on a security warning click **Run**. |
   | **Mac** | `Start Schem Gen.command`. The first time, macOS refuses to open a file it did not come with: open **System Settings → Privacy & Security**, scroll down, and click **Open Anyway** next to its name (on macOS 14 and older: right-click the file, choose **Open**, then **Open**). |
   | **Linux** | run `./start-schem-gen.sh` |

3. A window with some text opens and stays open: that is Schem Gen running. Your browser then
   opens the app. Drop a 3D model on the page, or click **Mannequin** under “Try a sample”.
4. When you are done, choose **Quit Schem Gen** in the **⋯** menu on the home page (or just
   close the text window).

The first start also puts a **Schem Gen** shortcut on your Desktop (Windows and Mac), so next
time you can start it from there. Your builds are saved in `Documents/Schem Gen/out`, one folder
per build; the Export screen has a button that opens it and can copy the schematic straight
into Minecraft's `schematics` folder.

**Mac shortcut that skips the security question**: open the Terminal app, paste this line and
press Return. It downloads Schem Gen into `~/Schem-Gen` and starts it; the same line updates it later.

```sh
curl -fsSL https://raw.githubusercontent.com/Chucknadauld/Schem-Gen/main/install.sh | sh
```

**Updating**: download the newest release with the same link and replace the old folder. Your saved projects, palettes
and poses live in a separate folder (`.schemgen` in your home folder) and are kept.

**Something not working?** The text window says what went wrong; copy what it shows into an
[issue](https://github.com/Chucknadauld/Schem-Gen/issues). To remove Schem Gen, delete its
folder (everything it downloaded is inside it) and, if you like, `Documents/Schem Gen` and `.schemgen`.

## Where to get models

Schem Gen opens `.glb`, `.gltf`, `.vrm`, `.fbx`, `.obj`, `.dae` (Collada, also zipped `.zae`),
`.3mf` (with its print colours), `.amf`, `.stl` (also coloured STL), `.ply` and `.off` (scans),
`.3ds`, `.pmx` / `.pmd` (MikuMikuDance), `.vox` (MagicaVoxel) and pictures (`.png`, `.jpg`,
`.bmp`, `.gif`, `.webp`, `.tga`, `.tif`), also inside a `.zip` (or `.rar` / `.7z`, even one inside
the zip, as Sketchfab downloads often are). Blender files (`.blend`, from any Blender 2.8 to
5.x) open with or without Blender. When [Blender](https://www.blender.org) is installed and is at
least as new as the file, Schem Gen runs it in the background (with the file's own scripts turned
off) to convert the file, with every modifier applied. Otherwise Schem Gen reads the file itself:
the visible meshes, shape keys, the pose (Armature modifier), Mirror modifiers, and the colour or
texture (packed or beside the file) each material shows, followed through node groups. Other
modifiers are skipped and listed in a note. USD (`.usd`, `.usdz`) and Alembic (`.abc`) need
Blender. Set `SCHEMGEN_BLENDER` to the Blender program if it isn't found by itself. Not readable: Max / Maya /
Cinema 4D / SketchUp project files and CAD (STEP) files: export those as `.glb`, `.fbx` or `.obj`.
Good places to look:
[Sketchfab](https://sketchfab.com) (tick *Downloadable*; add *Rigged* if you want to pose it),
[Mixamo](https://www.mixamo.com) and [VRoid Hub](https://hub.vroid.com) for rigged characters,
[Thingiverse](https://www.thingiverse.com) and [Printables](https://www.printables.com) for
statues (STL files: tick “Stand it up” on the Shape tab). Check each model's licence before
you share a build made from it.

## For terminal users

Needs Python 3.11 or newer, or [uv](https://docs.astral.sh/uv/) (which fetches Python itself).

```sh
git clone https://github.com/Chucknadauld/Schem-Gen.git
cd Schem-Gen
uv sync                      # or: pip install -e .
uv run schemgen --help
```

Or straight from GitHub: `pip install git+https://github.com/Chucknadauld/Schem-Gen.git`.

Try it:

```sh
uv run schemgen                               # the app: drop samples/skull.obj onto the page
uv run schemgen studio samples/mannequin.glb  # or open a model straight in the studio
uv run schemgen convert samples/skull.obj -o out/skull --render all --report --open
uv run schemgen convert samples/mannequin.glb -o out/kneel --pose kneeling --size 120
```

## The app

`schemgen` serves a local page (nothing leaves your computer) with a home screen and two studios.
The **model studio** shows the build exactly as Minecraft will draw it and re-matches the blocks
as you change things: Shape (size, rotation, hollow), Pose, Colour, Blocks (the palette, block by
block) and Materials (what to gather, in shulker boxes). The **art studio** does the same for
text and pictures on walls and floors. Both have undo, saved projects with thumbnails, and an
export dialog that writes any of the formats and can copy the schematic into Minecraft.

### Posing

![The Pose tab: the sample mannequin in the “hero landing” pose, joints shown as dots](docs/img/pose.jpg)

The **Pose** tab shows the model itself with its joints as dots. Click a ready-made pose, or
pose by hand: drag a joint to swing the bone that leads to it, drag a hand or a foot and the
whole arm or leg follows, click a joint for rotation rings. Mirror the pose, copy one side to
the other, save your own poses for other models, and flip between **Model** and **Blocks** to
see how it comes out. The figure keeps its scale: a statue that is 120 blocks tall standing is
120 blocks long laying down.

- **Rigged models** (a `.glb`, `.gltf` or `.vrm` with a skeleton: Mixamo, VRoid, Sketchfab's
  “rigged” filter) can be posed straight away.
- **Plain models** (STL, OBJ, most statues) need a skeleton first: *Add a skeleton* shows
  sixteen dots that you drag onto the hips, knees, elbows and so on, and Schem Gen works out
  which part of the model follows which joint. This works best on a figure standing with its
  arms and legs apart; parts that are fused together in the model stay fused.
- `samples/mannequin.glb` is a simple posable figure to try it on.

A pose is a small JSON file (`schemgen/poses/*.pose.json`; yours are in `~/.schemgen/poses/`)
written for “a person”, so the same file fits any humanoid skeleton. On the command line:
`schemgen convert model.glb --pose kneeling`, `schemgen pose list`.

## CLI

```sh
# model → schematic, previews and a materials list
schemgen convert model.stl -o build.litematic \
  --size 250 --swap-yz --rotate 0,90,0 --hollow \
  --palette obsidian-only --smoothness 0.2 --colours 16 --min-per-block 200 \
  --render all --report --open

# the same thing spelled out step by step (every stage is scriptable)
schemgen convert model.stl -o build.litematic \
  --axis y --size 250 --algorithm bvh_ray --multisample --overlap average \
  --pre swap_yz --pre rotate=0,90,0 --pre center \
  --vmod quantise:factor=32 --vmod dither:mode=ordered,magnitude=32 \
  --palette obsidian-only --smoothness 0.2 --fallable replace_falling \
  --render all --report

schemgen convert --config buddha.yaml          # the same run as a project file
schemgen convert model.obj --dump-config       # print the effective config (YAML)

# stage by stage
schemgen voxelise model.obj -o model.vf_voxels.npz --size 120
schemgen assign model.vf_voxels.npz -o model.vf_blocks.npz --palette wool --smoothness 0.5
schemgen export model.vf_blocks.npz -o model.litematic -o model.schem

# look before you place
schemgen render build.litematic --view iso --view top --render-colours block
schemgen report build.litematic
schemgen palette list | show wool | preview survival-cheap -o sheet.png
```

Every run writes into **one folder**: `-o out/NAME` (or `-o out/NAME.litematic`) produces
`out/NAME/NAME.litematic` plus `viewer.html`, `project.yaml` (every setting, to repeat the run or
open it in the studio), `png/iso.png`/`top.png`/…, `slices/`, `report.json` and the `cache_*.npz`
files; without `-o` the folder is named after the model. `render`, `report` and `view` on an
existing schematic write next to it in the same way.

Inputs: `.obj` (+`.mtl`, `map_Kd`), `.fbx` (binary), `.glb`/`.gltf`/`.vrm`, `.dae`/`.zae`,
`.3mf` (materials, colour groups, textures and Bambu/Orca/PrusaSlicer filament paint), `.amf`,
`.stl` (binary/ASCII, VisCAM/Magics colours), `.ply`/`.off`, `.3ds`, `.pmx`/`.pmd`, `.vox`,
`.blend` (built-in reader, or an installed Blender when it is new enough), `.usd`/`.usdz`/`.abc` (through an installed Blender),
pictures (pixel-art plane, `--image-axis vertical|flat`), or an archive holding one. Outputs by extension: `.litematic`
(Litematica/FAWE), `.schem` (Sponge v2, `--schem-version 3`), `.json` (indexed or
`--json-variant uncompressed`), `.npz` (schemgen block grid). `--no-gzip` writes plain NBT
(Meteor Client), `--region-max 256` splits a huge `.litematic` into regions,
`--mc-version 1.21` sets the DataVersion.

Defaults follow ObjToSchematic's UI: axis `y`, size `80`, `ray` voxeliser, multisampling
on, overlap `average`, voxel modifiers `quantise 32` + `dither ordered 32`, palette `all`,
smoothness `0.2`, contextual averaging on, fallable `replace_falling`, lighting off.

## Project file

```yaml
input: models/buddha.stl
preprocess: [swap_yz, center]
voxelise: {constraint_axis: y, size: 250, algorithm: bvh_ray, multisample: true}
voxel_modifiers:
  - quantise: {factor: 32}
  - dither: {mode: ordered, magnitude: 32}
assign:
  palette: survival-cheap          # preset, path to a palette .json, or an inline list
  exclude: ["minecraft:*_terracotta"]
  smoothness: 0.3
  fallable: replace_falling
export: {outputs: [out/buddha.litematic, out/buddha.schem], mc_version: 1.20.1}
render: {views: [all]}
report: true
```

Every flag has a config key; flags override the file. `materials:` overrides a model's
materials by name (`{Body: {type: solid, colour: "#aabbcc"}}`).

## Palettes

Presets: `all`, `colourful`, `greyscale`, `schematic-friendly` (ported from v1) plus
`obsidian-only`, `wool`, `concrete`, `terracotta`, `natural-stone`, `survival-cheap`,
`greys-and-blacks`. A palette file is a JSON allow-list with globs, `exclude` and `inherit`:

```json
{"version": 1, "name": "obsidian-and-greys",
 "include": ["minecraft:obsidian", "minecraft:*_concrete", "minecraft:deepslate*"],
 "exclude": ["minecraft:*_glazed_terracotta"],
 "inherit": "schematic-friendly"}
```

`--include`/`--exclude` tweak any palette on the command line; `--palette-from-counts
report.json` builds one from what a previous build used.

## Library

```python
from schemgen import *

mesh = load_mesh("model.obj")
grid = voxelise(mesh, VoxeliseSettings(size=120, algorithm="bvh_ray"))
grid = apply_voxel_modifiers(
    grid, [{"quantise": {"factor": 32}}, {"dither": {"mode": "ordered", "magnitude": 32}}]
)
atlas = load_atlas("vanilla")
palette = resolve_palette("wool", atlas)
blocks = assign_blocks(grid, atlas, palette, AssignSettings(smoothness=0.5))
export_blocks(blocks, "model.litematic")
render_view(blocks, atlas, "iso").save("model_iso.png")
```

Every stage is a pure function on explicit data (`Mesh → VoxelGrid → BlockGrid → bytes`);
runs are deterministic for a given `seed`.

## Modifiers

Voxel modifiers (`--vmod name:key=val,...` or `voxel_modifiers:` in a project file) run on the
voxel grid before block assignment: `quantise`, `dither`, `noise`, `palette_snap`, `kmeans`,
`median_cut`, `remap`, `hollow_fill`, `cut`, `downsample`, `crop`, `translate`, `mirror`, `rotate90`,
`script`. Block modifiers (`--bmod`, `block_modifiers:`) run on the finished block grid:
`replace`, `restrict`, `merge_rare`, `strip_unsupported`, `script`.

```sh
schemgen convert model.stl -o build.litematic --size 200 \
  --vmod quantise:factor=8 --vmod kmeans:clusters=24 --vmod hollow_fill:mode=hollow \
  --bmod merge_rare:min_count=200 --bmod "replace:from=*_concrete_powder,to=minecraft:sand"
```

`--lighting --light-threshold 1` swaps blocks that would sit in total darkness for the
closest-colour emissive block (glowstone, sea lantern, froglights, …). `--cache` stores the
voxel and block stages next to the output so re-running with only block-stage changes skips
voxelisation. `--slices --ghost` writes one gridded PNG per layer (the layer below at 30 %)
into `<out>_slices/` for building by hand.

Other outputs: `.schematic` (legacy MCEdit ids, stone for unsupported blocks), `.nbt`
(structure blocks, tiled into 48³ pieces automatically), `.mcfunction` (greedy `fill` merge,
`--datapack DIR --namespace vf` for a ready datapack), `.zip` (command-block chunks + README).

## Atlases, colour spaces, glTF, .vox, viewer

```sh
# build an atlas for another Minecraft version or a resource pack (sheet PNG written next to it)
schemgen atlas build --jar ~/Library/Application\ Support/minecraft/versions/1.21.4/1.21.4.jar \
  --resource-pack faithful.zip --tint plains --out atlases/mc1214.atlas.json
schemgen convert model.obj -o build.litematic --atlas atlases/mc1214.atlas.json

schemgen convert model.obj -o build.litematic --colour-space lab     # match in CIELAB
schemgen export build.litematic -o build.glb                        # atlas-textured mesh for Blender
schemgen export build.litematic -o voxels.glb --gltf-mode voxels    # vertex-coloured
schemgen convert model.vox -o build.litematic --palette wool         # MagicaVoxel in, voxelising skipped
schemgen view build.litematic -o build.html                          # 3D viewer page, open in a browser
```

The atlas builder reproduces v1's `vanilla.atlas` to floating-point precision on the 1.20.1
blocks and adds whatever full-cube blocks the jar has. `--version-blocks OLD.jar` keeps only
blocks that exist in an older version; `--ignore FILE` edits the model ignore list (the bundled
one is v1's).

## Porting an ObjToSchematic Lua script

The script modifier mirrors the OtS Lua API one to one. A voxel script defines
`apply(vx, ctx)`; a block script `apply(bl, ctx)`. Positions are int 3-tuples (floats raise,
as in OtS); colours are `(r, g, b)` ints in 0–255.

| Lua (OtS)                         | Python (schemgen)                      |
|-----------------------------------|------------------------------------------|
| `voxels:set(x, y, z, r, g, b)`    | `vx.set((x, y, z), (r, g, b))`           |
| `voxels:get(x, y, z)`             | `vx.get((x, y, z))` → `(r, g, b)` / None |
| `voxels:getAll()`                 | `vx.get_all()` → `[Voxel(pos, col)]`     |
| `voxels:remove(x, y, z)`          | `vx.remove((x, y, z))`                   |
| `voxels:removeAll()`              | `vx.remove_all()`                        |
| `voxels:forEach(fn)`              | `vx.for_each(fn)`                        |
| `blocks:set(x, y, z, "stone")`    | `bl.set((x, y, z), "minecraft:stone")` → bool |
| `blocks:get/getAll/remove/forEach`| `bl.get/get_all/remove/for_each`         |

`ctx` carries `bounds`, `palette`, `atlas`, `params` (extra keys of the modifier entry),
`seed` and `rng()`; `vx.as_arrays()` / `vx.set_arrays()` give numpy access for vectorised
scripts. Example, the OtS "invert colours" script:

```python
# invert.py — schemgen convert model.obj --vmod script:path=invert.py
def apply(vx, ctx):
    for v in vx.get_all():
        r, g, b = v.col
        vx.set(v.pos, (255 - r, 255 - g, 255 - b))
```

Generators start from an empty grid: `schemgen generate --script heart.py -o heart.litematic
--palette wool` (use `--kind block` for an `apply(bl, ctx)` script). Preprocess hooks work the
same way on meshes: `--pre script=my_pre.py` calls `apply(mesh, ctx) -> Mesh`.

## Development

```sh
./setup.sh                   # uv sync --group dev + tests
uv run pytest -q
uv run ruff check . && uv run mypy schemgen
uv run python tools/make_mannequin.py    # rebuild samples/mannequin.glb
```

Every push runs the tests on Linux, macOS and Windows, and starts the double-click launchers on
clean machines ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

To publish a new version: set `version` in `pyproject.toml` (and `__version__` in
`schemgen/__init__.py`), commit, then `git tag v0.2.0 && git push origin main v0.2.0`. The tag
builds `Schem-Gen.zip` and puts it on the Releases page
([.github/workflows/release.yml](.github/workflows/release.yml)); the download link above always
points at the newest release.

[docs/differences-from-objtoschematic.md](docs/differences-from-objtoschematic.md) lists where
Schem Gen deliberately differs from ObjToSchematic v1. `./setup.sh --reference` clones the
original TypeScript implementation into `reference/` for side-by-side comparison; it is not
needed to use or test Schem Gen.

## Credits and licence

BSD 3-Clause, see [LICENSE](LICENSE). The algorithms, the vanilla atlas, the v1 palettes and the
skull sample come from [ObjToSchematic](https://github.com/LucasDower/ObjToSchematic) by Lucas
Dower (BSD 3-Clause). Bundled fonts are from Google Fonts (OFL / Apache 2.0) and the app and viewer
use [three.js](https://threejs.org) (MIT), bundled. The mannequin sample is generated by
`tools/make_mannequin.py`. Not affiliated with Mojang or Microsoft.

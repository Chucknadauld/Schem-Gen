# voxelforge

A scriptable Python recreation of the [ObjToSchematic](https://github.com/LucasDower/ObjToSchematic)
conversion engine: 3D model → voxels → Minecraft blocks → `.litematic` / `.schem` / JSON, with
PNG previews and a block report in shulker boxes. numpy-first, built for large builds
(hundreds of blocks per axis, millions of voxels).

Status: **phase 1 (core) complete** — see `PROGRESS.md`. Modifier stack, Python script API,
`ncrb`/`bvh_ray_thickness`, lighting, `.mcfunction`/`.nbt`/legacy `.schematic` and slice renders
arrive in phase 2; the atlas builder, LAB and glTF in phase 3.

## Install

```sh
uv sync --group dev          # or: pip install -e .
uv run voxelforge --help
```

## CLI

```sh
# model → schematic, previews and a block report
voxelforge convert model.stl -o build.litematic \
  --axis y --size 250 --algorithm bvh_ray --multisample --overlap average \
  --pre swap_yz --pre rotate=0,90,0 --pre center \
  --vmod quantise:factor=5 --vmod dither:mode=ordered,magnitude=32 \
  --palette obsidian-only --smoothness 0.2 --fallable replace_falling \
  --render all --report

voxelforge convert --config buddha.yaml          # the same run as a project file
voxelforge convert model.obj --dump-config       # print the effective config (YAML)

# stage by stage
voxelforge voxelise model.obj -o model.vf_voxels.npz --size 120
voxelforge assign model.vf_voxels.npz -o model.vf_blocks.npz --palette wool --smoothness 0.5
voxelforge export model.vf_blocks.npz -o model.litematic -o model.schem

# look before you place
voxelforge render build.litematic --view iso --view top --render-colours block
voxelforge report build.litematic
voxelforge palette list | show wool | preview survival-cheap -o sheet.png
```

Inputs: `.obj` (+`.mtl`, `map_Kd`), `.stl` (binary/ASCII), `.glb`/`.gltf`, `.png`/`.jpg`
(pixel-art plane, `--image-axis vertical|flat`). Outputs by extension: `.litematic`
(Litematica/FAWE), `.schem` (Sponge v2, `--schem-version 3`), `.json` (indexed or
`--json-variant uncompressed`), `.npz` (voxelforge block grid). `--no-gzip` writes plain NBT
(Meteor Client), `--region-max 256` splits a huge `.litematic` into regions,
`--mc-version 1.21` sets the DataVersion.

Defaults are ObjToSchematic's UI defaults: axis `y`, size `80`, `ray` voxeliser, multisampling
on, overlap `average`, voxel modifiers `quantise 5` + `dither ordered 32`, palette `all`,
smoothness `0.2`, contextual averaging on, fallable `replace_falling`, lighting off.

## Project file

```yaml
input: models/buddha.stl
preprocess: [swap_yz, center]
voxelise: {constraint_axis: y, size: 250, algorithm: bvh_ray, multisample: true}
voxel_modifiers:
  - quantise: {factor: 5}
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
from voxelforge import *

mesh = load_mesh("model.obj")
grid = voxelise(mesh, VoxeliseSettings(size=120, algorithm="bvh_ray"))
grid = apply_voxel_modifiers(grid, [{"quantise": {"factor": 5}}, {"dither": {"mode": "ordered", "magnitude": 32}}])
atlas = load_atlas("vanilla")
palette = resolve_palette("wool", atlas)
blocks = assign_blocks(grid, atlas, palette, AssignSettings(smoothness=0.5))
export_blocks(blocks, "model.litematic")
render_view(blocks, atlas, "iso").save("model_iso.png")
```

Every stage is a pure function on explicit data (`Mesh → VoxelGrid → BlockGrid → bytes`);
runs are deterministic for a given `seed`.

## Porting an ObjToSchematic Lua script

The Python script API (`vx.set/get/get_all/remove/for_each`, `bl.set/get/...`, `ctx`) that
mirrors the OtS Lua API arrives in phase 2 together with the `script` modifier and
`voxelforge generate --script`. Until then, preprocess hooks already work:
`--pre script=my_pre.py` calls `apply(mesh, ctx) -> Mesh`.

## Development

```sh
uv run pytest -q
uv run ruff check . && uv run mypy voxelforge
uv run voxelforge convert samples/skull.obj -o out/skull.litematic --render all --report
```

The reference TypeScript implementation lives in `reference/ObjToSchematic/` (BSD-3, read-only).

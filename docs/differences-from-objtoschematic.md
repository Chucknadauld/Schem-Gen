# Differences from ObjToSchematic v1

Schem Gen follows the v1 TypeScript engine closely, but a few things are different on purpose.

## Defaults
- `quantise` defaults to factor 32 (v1's headless value). The v1 UI default of 5 posterises
  textured models badly. The meaning is v1's: a larger factor keeps more colours.
- Lighting is off, palette is `all`, voxeliser is `ray`, same as the v1 UI.

## Voxelising
- `bvh_ray` gives the same result as v1 but does not build a BVH; the rays are batched in numpy.
- `solid` and `fill_interior` are extras. Both use a flood fill from outside the bounds.
- `--axis longest` fits the model's longest side to `--size`. v1 only has x, y and z.

## Block matching
- The colour distance includes the alpha term, as v1 does.
- `--colour-space lab` is new. v1 declares the option but never implements it. Distances are
  CIELAB / 100 so they stay comparable with the texture-noise term.
- Per-block `bias` in palettes is new.

## Atlas
- The bundled atlas is v1's 352 blocks plus a few non-cube blocks drawn as cubes (anvils,
  enchanting table, respawn anchor, heavy core, ender chest).
- `schemgen atlas build` reproduces v1's atlas colours on the 1.20.1 blocks and adds whatever
  full-cube blocks the jar has. `--require-blockstate` drops model-only names such as
  `oak_log_horizontal`; it is off by default, like v1.

## Export
- `.litematic` is written as format version 6.
- `*_horizontal` pillar blocks export with `axis=z`.
- `.glb` export is one quad per exposed face, not greedy-meshed, because merged quads cannot
  repeat a texture taken from an atlas sheet.
- `.nbt` structures are tiled into 48x48x48 pieces automatically.

## Import
- `.vox` (MagicaVoxel) node rotations are ignored with a warning; translations are applied.

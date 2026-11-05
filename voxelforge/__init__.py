"""voxelforge — 3D model → Minecraft schematic pipeline (ObjToSchematic recreation). See SPEC.md.

Typical library use::

    from voxelforge import Config, run
    result = run(Config(input="model.obj", export=ExportConfig(outputs=["model.litematic"])))

or stage by stage::

    mesh = load_mesh("model.obj")
    grid = voxelise(mesh, VoxeliseSettings(size=120, algorithm="bvh_ray"))
    atlas = load_atlas("vanilla"); palette = resolve_palette("wool", atlas)
    blocks = assign_blocks(grid, atlas, palette, AssignSettings(smoothness=0.5))
    export_blocks(blocks, "model.litematic")
"""

__version__ = "0.1.0"

from .assign import AssignSettings, assign_blocks
from .atlas import Atlas, load_atlas
from .blockgrid import BlockGrid
from .config import AssignConfig, Config, ExportConfig, RenderConfig, VoxeliseConfig
from .exporters import export_blocks, load_blocks
from .importers import load_mesh
from .mesh import Mesh
from .modifiers import apply_block_modifiers, apply_voxel_modifiers
from .palette import Palette, resolve_palette
from .pipeline import RunResult, run
from .preprocess import apply_preprocess
from .render import RenderSettings, render_view
from .report import build_report
from .voxelgrid import VoxelGrid
from .voxelise import VoxeliseSettings, voxelise

__all__ = [
    "AssignConfig",
    "AssignSettings",
    "Atlas",
    "BlockGrid",
    "Config",
    "ExportConfig",
    "Mesh",
    "Palette",
    "RenderConfig",
    "RenderSettings",
    "RunResult",
    "VoxelGrid",
    "VoxeliseConfig",
    "VoxeliseSettings",
    "__version__",
    "apply_block_modifiers",
    "apply_preprocess",
    "apply_voxel_modifiers",
    "assign_blocks",
    "build_report",
    "export_blocks",
    "load_atlas",
    "load_blocks",
    "load_mesh",
    "render_view",
    "resolve_palette",
    "run",
    "voxelise",
]

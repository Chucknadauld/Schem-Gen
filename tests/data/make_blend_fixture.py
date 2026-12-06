"""Makes tests/data/scene.blend (run inside Blender, then gzip it — see test_blend_reader.py):

    blender -b --factory-startup --python tests/data/make_blend_fixture.py -- out.blend
    gzip -9 -c out.blend > tests/data/scene.blend

One object per thing the built-in reader handles, each at its own place (Blender, Z-up):
  Red cube      parented to a rotated, scaled empty; quaternion rotation       around (1.4, 1.4, 5)
  Blue cube     Mirror modifier on X (the copy is at x = -8)                    x -8 and -4
  Yellow leg    Armature modifier, bone posed 90° about X (lies along -Y)       (6, -0.5, 0)
  Grey plane    shape key "Up" (+2 in Z) at 0.5                                 (0, 6, 1)
  Green sphere  colour from an RGB node inside a node group                     (0, -6, 0)
  Check plane   packed 2x2 texture, its alpha wired to the shader's Alpha       (0, 0, -4)
  Purple cube   Diffuse BSDF only                                               (-6, 6, 0)
  3 cubes       hidden: hide_set, hide_viewport, excluded collection            z -8 / -12 / -16
"""

import math
import sys

import bpy

out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)


def mat(name, colour, shader="ShaderNodeBsdfPrincipled"):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    if shader != "ShaderNodeBsdfPrincipled":
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        s = nt.nodes.new(shader)
        nt.links.new(s.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    else:
        s = nt.nodes["Principled BSDF"]
    sock = s.inputs["Base Color"] if "Base Color" in s.inputs else s.inputs["Color"]
    sock.default_value = colour
    return m


bpy.ops.object.empty_add(location=(0, 0, 5))
parent = bpy.context.object
parent.rotation_euler = (0, 0, math.radians(45))
parent.scale = (2, 2, 2)
bpy.ops.mesh.primitive_cube_add(size=1)
child = bpy.context.object
child.rotation_mode = "QUATERNION"
child.rotation_quaternion = (0.9238795, 0.3826834, 0, 0)
child.location = (1, 0, 0)
child.parent = parent
child.data.materials.append(mat("Red", (1, 0, 0, 1)))

bpy.ops.mesh.primitive_cube_add(size=1, location=(-6, 0, 0))
mir = bpy.context.object
for v in mir.data.vertices:
    v.co.x += 2
mir.modifiers.new("Mirror", "MIRROR")
mir.data.materials.append(mat("Blue", (0, 0, 1, 1)))

bpy.ops.object.armature_add(location=(6, 0, 0))
arm = bpy.context.object
bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.3, depth=1, location=(6, 0, 0.5))
leg = bpy.context.object
leg.data.materials.append(mat("Yellow", (1, 1, 0, 1)))
vg = leg.vertex_groups.new(name="Bone")
vg.add(list(range(len(leg.data.vertices))), 1.0, "REPLACE")
leg.modifiers.new("Armature", "ARMATURE").object = arm
leg.parent = arm
leg.matrix_parent_inverse = arm.matrix_world.inverted()
pb = arm.pose.bones["Bone"]
pb.rotation_mode = "XYZ"
pb.rotation_euler = (math.radians(90), 0, 0)

bpy.ops.mesh.primitive_plane_add(location=(0, 6, 0))
pl = bpy.context.object
pl.shape_key_add(name="Basis")
key = pl.shape_key_add(name="Up")
for p in key.data:
    p.co.z += 2
key.value = 0.5
pl.data.materials.append(mat("Grey", (0.2, 0.2, 0.2, 1)))

group = bpy.data.node_groups.new("Tint", "ShaderNodeTree")
group.outputs.new("NodeSocketColor", "Out")
rgb = group.nodes.new("ShaderNodeRGB")
rgb.outputs[0].default_value = (0, 1, 0, 1)
gout = group.nodes.new("NodeGroupOutput")
group.links.new(rgb.outputs[0], gout.inputs[0])
grouped = bpy.data.materials.new("Green")
grouped.use_nodes = True
gnode = grouped.node_tree.nodes.new("ShaderNodeGroup")
gnode.node_tree = group
grouped.node_tree.links.new(gnode.outputs[0], grouped.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, location=(0, -6, 0))
bpy.context.object.data.materials.append(grouped)

img = bpy.data.images.new("check", 2, 2, alpha=True)
img.pixels = [0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1]
img.pack()
check = bpy.data.materials.new("Check")
check.use_nodes = True
tex = check.node_tree.nodes.new("ShaderNodeTexImage")
tex.image = img
tex.interpolation = "Closest"
bsdf = check.node_tree.nodes["Principled BSDF"]
check.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
check.node_tree.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
bpy.ops.mesh.primitive_plane_add(location=(0, 0, -4))
bpy.context.object.data.materials.append(check)

bpy.ops.mesh.primitive_cube_add(size=1, location=(-6, 6, 0))
bpy.context.object.data.materials.append(mat("Purple", (0.5, 0, 1, 1), "ShaderNodeBsdfDiffuse"))

bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -8))
bpy.context.object.hide_set(True)
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -12))
bpy.context.object.hide_viewport = True
off = bpy.data.collections.new("Off")
bpy.context.scene.collection.children.link(off)
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -16))
ob = bpy.context.object
bpy.context.scene.collection.objects.unlink(ob)
off.objects.link(ob)
bpy.context.view_layer.layer_collection.children["Off"].exclude = True
bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=out, compress=False)

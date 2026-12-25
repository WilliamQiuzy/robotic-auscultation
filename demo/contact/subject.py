"""Pose the separately downloaded, clothed 3DPEOPLE subject for offline rendering."""

import argparse
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .simulate import CENTER


def seated(folder):
    previous = set(bpy.context.scene.objects)
    bpy.ops.import_scene.fbx(filepath=str(folder / "30017_w_Vivian.fbx"), use_anim=False)
    rig = bpy.data.objects["Vivian_w_30017"]
    body = bpy.data.objects["Vivian_geo"]

    # Rotate in world coordinates about each parent joint. Point the forearms at the lap.
    def orient(name, child, direction):
        b = rig.pose.bones[name]
        v = rig.matrix_world.to_3x3() @ (rig.pose.bones[child].head - b.head)
        rot = v.rotation_difference(Vector(direction)).to_matrix().to_4x4()
        base = rig.matrix_world @ b.matrix
        result = rot @ base
        result.translation = base.translation
        b.matrix = rig.matrix_world.inverted() @ result
        bpy.context.view_layer.update()

    for prefix, side in [("L_", 1), ("R_", -1)]:
        orient(prefix + "Thigh", prefix + "Calf", (0.04 * side, -1, -0.07))
        orient(prefix + "Calf", prefix + "Foot", (0.06 * side, 0.03, -1))
        orient(prefix + "UpperArm", prefix + "Forearm", (0.12 * side, -0.31, -1))
        orient(prefix + "Forearm", prefix + "Hand", (-0.32 * side, -1, -0.43))
        orient(prefix + "Hand", prefix + "Middle1", (-0.3 * side, -1, -0.16))
        # Keep the back of each hand up and the thumbs medial.
        hand = rig.pose.bones[prefix + "Hand"]
        across = rig.pose.bones[prefix + "Index1"].head - rig.pose.bones[prefix + "Pinky1"].head
        across = rig.matrix_world.to_3x3() @ across
        axis = Vector((-0.3 * side, -1, -0.16)).normalized()
        desired = Vector((-side, 0, 0))
        cross = (across - axis * across.dot(axis)).normalized()
        angle = np.arctan2(axis.dot(cross.cross(desired)), cross.dot(desired))
        base = rig.matrix_world @ hand.matrix
        result = Matrix.Rotation(angle, 4, axis) @ base
        result.translation = base.translation
        hand.matrix = rig.matrix_world.inverted() @ result
        bpy.context.view_layer.update()
    orient("Neck", "Head", (0, -0.85, 1))
    rot = Matrix.Rotation(np.pi / 2, 4, "Z")
    for obj in set(bpy.context.scene.objects) - previous:
        obj.hide_render = True
    deps = bpy.context.evaluated_depsgraph_get()
    evaluated = body.evaluated_get(deps)
    data = bpy.data.meshes.new_from_object(evaluated)
    data.transform(rot @ evaluated.matrix_world)
    result = bpy.data.objects.new("Seated " + body.name, data)
    bpy.context.scene.collection.objects.link(result)
    return result


# The selected patch is on the clothed upper back in the posed asset frame.
HALF = 0.045


def patch(obj):
    from mathutils.bvhtree import BVHTree

    vertices = coords(obj)
    tree = BVHTree.FromPolygons(vertices.tolist(), [p.vertices[:] for p in obj.data.polygons])
    grid = np.linspace(-HALF, HALF, 11)
    heights = []
    for z in grid:
        for y in grid:
            start = CENTER + [-0.1, y, z]
            point, _, _, distance = tree.ray_cast(Vector(start), Vector((1, 0, 0)), 0.15)
            if point is None:
                raise ValueError("Missing upper-back intersection")
            heights.append(distance - 0.1)
    return np.array(heights).reshape(len(grid), len(grid))


def coords(obj):
    xyz = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
    obj.data.vertices.foreach_get("co", xyz)
    return xyz.reshape(-1, 3)


def dress(folder, part):
    mat = bpy.data.materials.new("Clothed subject")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    shader = nodes.get("Principled BSDF")
    color, normal = [nodes.new("ShaderNodeTexImage") for _ in range(2)]
    color.image = bpy.data.images.load(str(folder / "30017_w_Vivian_D_8k.jpg"))
    normal.image = bpy.data.images.load(str(folder / "30017_w_Vivian_N_8k.png"))
    normal.image.colorspace_settings.name = "Non-Color"
    mapping = nodes.new("ShaderNodeNormalMap")
    links.new(normal.outputs["Color"], mapping.inputs["Color"])
    links.new(mapping.outputs["Normal"], shader.inputs["Normal"])
    links.new(color.outputs["Color"], shader.inputs["Base Color"])
    shader.inputs["Roughness"].default_value = 0.63
    part.data.materials.clear()
    part.data.materials.append(mat)
    part.data.polygons.foreach_set("use_smooth", [True] * len(part.data.polygons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--viewer-assets", type=Path, help="Local private directory for the MuJoCo viewer"
    )
    args = parser.parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    body = seated(args.folder)
    np.save(args.output, patch(body))

    if args.viewer_assets:
        import subprocess

        directory = args.viewer_assets.resolve()
        directory.mkdir(exist_ok=True, parents=True)
        bpy.ops.object.select_all(action="DESELECT")
        body.select_set(True)
        bpy.ops.wm.obj_export(
            filepath=str(directory / "seated.obj"),
            export_selected_objects=True,
            forward_axis="Y",
            up_axis="Z",
            export_materials=False,
            export_normals=False,
            export_triangulated_mesh=True,
        )
        np.save(directory / "surface.npy", patch(body))
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-i",
                args.folder / "30017_w_Vivian_D_8k.jpg",
                "-vf",
                "scale=2048:2048",
                directory / "fabric.png",
            ],
            check=True,
        )

"""Render the saved MuJoCo states using Blender Cycles and official OpenArm CAD."""

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy
import collada
import mujoco as mj
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

from .robotcam import WIDTH, RobotCam
from .simulate import CENTER, FPS, HZ, TARGET, URDF
from .subject import coords, dress, patch, seated

S = bpy.context.scene


def material(name, rgb, rough=0.4, metal=0.0, emission=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Roughness"].default_value = rough
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*rgb, 1)
        bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def finish(obj, mat, parent, bevel=0):
    obj.parent = parent
    obj.data.materials.append(mat)
    if bevel:
        mod = obj.modifiers.new("Radius", "BEVEL")
        mod.width = bevel
        mod.segments = 4
        mod.harden_normals = True
        obj.modifiers.new("Faces", "WEIGHTED_NORMAL")
    return obj


def box(pos, size, mat, bevel=0.003, parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=pos)
    obj = bpy.context.object
    obj.data.transform(Matrix.Diagonal((*size, 1)))
    return finish(obj, mat, parent, bevel)


def cylinder(pos, r, h, mat, bevel=0.0006, parent=None, axis="Z"):
    rot = {"Z": (0, 0, 0), "Y": (math.pi / 2, 0, 0), "X": (0, math.pi / 2, 0)}
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=r, depth=h, location=pos, rotation=rot[axis])
    return finish(bpy.context.object, mat, parent, bevel)


def mesh(name, vertices, faces, mat, parent):
    geo = bpy.data.meshes.new(name)
    geo.from_pydata(vertices, [], faces)
    geo.update()
    obj = bpy.data.objects.new(name, geo)
    S.collection.objects.link(obj)
    return finish(obj, mat, parent)


def group(name, parent=None):
    obj = bpy.data.objects.new(name, None)
    obj.parent = parent
    S.collection.objects.link(obj)
    return obj


def wire(points, radius, mat, parent, style="POLY"):
    data = bpy.data.curves.new("Line", "CURVE")
    data.dimensions = "3D"
    data.bevel_depth = radius
    data.bevel_resolution = 3
    poly = data.splines.new(style)
    if style == "NURBS":
        poly.use_endpoint_u = True
    poly.points.add(len(points) - 1)
    if style == "NURBS":
        poly.order_u = 4
    for p, co in zip(poly.points, points):
        p.co = (*co, 1)
    obj = bpy.data.objects.new("Wire", data)
    S.collection.objects.link(obj)
    return finish(obj, mat, parent)


def arm(assets):
    robot = ET.parse(URDF)
    links = {}
    for i in range(8):
        name = f"openarm_left_link{i}"
        link = group(name)
        links[name] = link
        v = robot.find(f"link[@name='{name}']/visual")
        scale = np.fromstring(v.find("geometry/mesh").get("scale"), sep=" ")
        offset = np.fromstring(v.find("origin").get("xyz"), sep=" ")
        source = assets / v.find("geometry/mesh").get("filename").split("/", 1)[1]
        dae = collada.Collada(str(source))
        for g in dae.scene.objects("geometry"):
            for p in g.primitives():
                value = p.material.effect.diffuse[0] if p.material else 0.8
                mat = (
                    ceramic
                    if value > 0.73
                    else (steel if value > 0.3 else (graphite if value > 0.12 else rubber))
                )
                faces = p.vertex_index
                if np.prod(scale) < 0:
                    faces = faces[:, ::-1]
                mesh(
                    name,
                    (p.vertex * scale + offset).tolist(),
                    faces.tolist(),
                    mat,
                    link,
                )
    return links


def tool(wrist):
    # Local +Z points out of the wrist. One side of the mount slides on two rods.
    for z, r, depth, mat in [
        (0.096, 0.029, 0.01, graphite),
        (0.102, 0.029, 0.002, copper),
        (0.106, 0.029, 0.006, steel),
        (0.112, 0.034, 0.007, graphite),
        (0.116, 0.031, 0.002, steel),
        (0.12, 0.014, 0.007, rubber),
    ]:
        cylinder((0, 0, z), r, depth, mat, parent=wrist)
    for side in (-1, 1):
        cylinder((side * 0.023, 0, 0.136), 0.003, 0.048, steel, parent=wrist)
    spiral = np.linspace(0, 16 * np.pi, 600)
    coil = wire(
        list(
            zip(
                0.012 * np.cos(spiral),
                0.012 * np.sin(spiral),
                0.031 * spiral / spiral[-1],
            )
        ),
        0.00112,
        copper,
        wrist,
    )
    coil.location.z = 0.121
    pad = group("Moving carriage", wrist)
    for side in (-1, 1):
        cylinder((side * 0.023, 0, 0.15), 0.006, 0.013, graphite, parent=pad)
    for z, r, h, mat in [
        (0.155, 0.033, 0.007, graphite),
        (0.16, 0.026, 0.005, steel),
        (0.1685, 0.03, 0.014, rubber),
        (0.171, 0.031, 0.006, ceramic),
        (0.176, 0.03, 0.004, steel),
        (0.18, 0.026, 0.004, graphite),
        (0.184, 0.0265, 0.0045, steel),
        (0.187, 0.026, 0.002, rubber),
    ]:
        cylinder((0, 0, z), r, h, mat, parent=pad)
    for theta in np.linspace(0, 2 * np.pi, 9)[:-1]:
        cylinder(
            (0.029 * np.cos(theta), 0.029 * np.sin(theta), 0.151),
            0.0018,
            0.002,
            steel,
            parent=pad,
        )
    wire(
        [
            (-0.018, -0.014, 0.166),
            (-0.05, -0.024, 0.162),
            (-0.058, -0.027, 0.14),
            (-0.06, -0.028, 0.055),
            (-0.043, -0.021, 0.02),
            (-0.01, -0.01, 0.014),
        ],
        0.0021,
        rubber,
        pad,
        "NURBS",
    )
    return coil, pad


def animate_back(folder, model):
    body = seated(folder)
    dress(folder, body)
    body.location = TARGET - CENTER
    vertices = coords(body)
    # Require the same posed shirt that the solver used.
    h = patch(body)
    if model.nhfield != 1 or not np.allclose(
        h.max() - model.hfield_data.reshape(h.shape)[::-1] * model.hfield_size[0, 2],
        h,
        atol=1e-5,
    ):
        raise ValueError("Rebuild both runs with the posed subject's surface")
    local = vertices - CENTER

    # Prescribed thoracic excursion decays smoothly toward the waist and head.
    def smooth(x):
        x = np.clip(x, 0.0, 1.0)
        return x**2 * (3 - 2 * x)

    weight = smooth((0.33 - abs(local[:, 2])) / 0.24) * smooth((0.185 - abs(local[:, 1])) / 0.062)
    weight *= 1 - 1.6 * smooth((local[:, 0] - 0.035) / 0.15)

    def update(row):
        points = vertices.copy()
        points[:, 0] += weight * row[3]
        # Resolve the solver's small soft-contact overlap visually at the rubber lip.
        tip = row[4:7] - TARGET + CENTER
        r = np.linalg.norm(points[:, 1:] - tip[1:], axis=1)
        points[:, 0] += np.maximum(tip[0] - points[:, 0], 0) * smooth((0.037 - r) / 0.011)
        body.data.vertices.foreach_set("co", points.ravel())
        body.data.update()

    return update, body


def stage():
    box((-0.16, -0.035, 0), (0.71, 0.81, 0.09), ceramic, 0.017)
    box((0.82, 0.16, 0.05), (0.46, 0.5, 0.074), graphite, 0.032)
    cylinder((0.846, 0.16, -0.135), 0.04, 0.36, steel, 0.006)
    box((0, 0, -0.434), (6, 6, 0.08), wall)
    for z, r, h, mat in [
        (0.054, 0.124, 0.019, graphite),
        (0.067, 0.111, 0.008, steel),
        (0.078, 0.09, 0.02, graphite),
        (0.102, 0.06, 0.041, steel),
    ]:
        cylinder((0, -0.017, z), r, h, mat, 0.002)
    box((0, -0.017, 0.423), (0.122, 0.095, 0.691), ceramic, 0.017)
    for x in [-0.044, 0.044]:
        box((x, 0.031, 0.369), (0.007, 0.003, 0.526), graphite, 0.001)
    cylinder((0, 0.03, 0.698), 0.061, 0.009, rubber, axis="Y")
    # Frosted clerestory and cabinets behind the optical bench.
    box((0, -1.36, 0.6), (6.0, 0.08, 3.6), wall)
    for x in np.arange(-2.1, 2.6, 0.56):
        box((x, -1.29, 1.28), (0.542, 0.03, 1.57), glass)
        box((x, -1.25, 1.28), (0.021, 0.029, 1.65), ceramic)
        box((x, -1.1, 0.13), (0.554, 0.36, 0.57), wall)
        box((x, -0.91, 0.31), (0.34, 0.031, 0.012), steel)
    for z in np.arange(0.57, 1.91, 0.115):
        box((0, -1.24, z), (5.0, 0.027, 0.011), ceramic)
    box((0, -1.08, 0.438), (5.0, 0.59, 0.045), graphite)
    lid = material("Teal polymer", (0.035, 0.125, 0.136), 0.38)
    for x, height, r in [
        (0.1, 0.11, 0.038),
        (0.19, 0.13, 0.029),
        (1.53, 0.16, 0.038),
        (1.62, 0.1, 0.03),
    ]:
        cylinder((x, -0.97, 0.46 + height / 2), r, height, ceramic, 0.006)
        cylinder((x, -0.97, 0.466 + height), 0.54 * r, 0.02, lid, 0.002)
        cylinder((x, -0.97, 0.46 + 0.45 * height), r + 0.0004, 0.016, wall)
    box((0.67, -1.05, 0.496), (0.245, 0.16, 0.07), lid, 0.006)
    box((0.67, -1.05, 0.557), (0.244, 0.16, 0.05), ceramic, 0.006)
    box((0.67, -1.05, 0.584), (0.122, 0.036, 0.004), graphite, 0.002)
    box((2.12, 0, 0.63), (0.1, 4.0, 4.0), wall)


def setup(width, samples, metal):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    global S, ceramic, steel, graphite, rubber, copper, wall, glass
    S = bpy.context.scene
    S.render.engine = "CYCLES"
    S.cycles.samples = samples
    S.cycles.max_bounces = 4
    S.cycles.use_denoising = True
    S.render.use_persistent_data = True
    S.render.resolution_x = width
    S.render.resolution_y = width * 9 // 16
    S.render.resolution_percentage = 100
    S.render.image_settings.file_format = "PNG"
    S.render.image_settings.compression = 12
    if metal:
        pref = bpy.context.preferences.addons["cycles"].preferences
        pref.compute_device_type = "METAL"
        pref.get_devices()
        for device in pref.devices:
            device.use = device.type == "METAL"
        S.cycles.device = "GPU"
    S.world = bpy.data.worlds.new("Studio")
    S.world.color = (0.25, 0.32, 0.38)
    S.view_settings.look = "AgX - Medium High Contrast"
    ceramic = material("Porcelain", (0.82, 0.83, 0.8), 0.29)
    steel = material("Steel", (0.52, 0.57, 0.6), 0.235, 0.93)
    graphite = material("Anodized", (0.055, 0.07, 0.083), 0.3, 0.55)
    rubber = material("Black", (0.014, 0.017, 0.021), 0.48)
    copper = material("Copper", (0.84, 0.32, 0.107), 0.22, 0.78)
    wall = material("Steel blue", (0.24, 0.32, 0.36))
    glass = material("Frosted", (0.72, 0.86, 1.0), emission=1.06)
    for pos, power, size, color in [
        ((-0.47, 0.58, 1.52), 25, 0.82, (1, 0.93, 0.82)),
        ((0.92, -0.38, 1.47), 56, 0.67, (0.8, 0.91, 1)),
        ((-0.55, -0.31, 0.82), 16, 0.49, (0.88, 0.96, 1)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=pos)
        obj = bpy.context.object
        obj.data.energy, obj.data.size, obj.data.color = power, size, color
        obj.rotation_euler = (
            (Vector((0.3, 0.18, 0.57)) - obj.location).to_track_quat("-Z", "Y").to_euler()
        )
    bpy.ops.object.camera_add()
    S.camera = bpy.context.object


def camera_rig(cam):
    parent = group("RobotCamBody")
    parent.matrix_world = Matrix(cam.world_from_camera.tolist())
    black = material("Optical baffle", (0.007, 0.009, 0.011), 0.27, 0.1)
    glass_lens = material("Coated glass", (0.009, 0.055, 0.079), 0.10, 0.68)
    iris = material("Iris", (0.024, 0.03, 0.042), 0.18, 0.75)
    lens_glint = material("Catchlight", (0.35, 0.6, 0.76), 0.12, 0.4)
    led = material("Sensor power", (0.084, 0.92, 0.521), 0.28, emission=2.4)
    # The central RGB lens sits on the optical axis. The front is local -Z.
    box((0, 0, 0.022), (0.153, 0.043, 0.039), steel, 0.008, parent)
    box((0, 0, 0.016), (0.154, 0.044, 0.023), graphite, 0.006, parent)
    box((0, 0, 0.006), (0.149, 0.039, 0.006), black, 0.0028, parent)
    for x, r in [(-0.057, 0.0098), (-0.031, 0.006), (0, 0.0128), (0.057, 0.0098)]:
        for z, scale, mat in [
            (0.0022, 1.12, graphite),
            (0.0018, 1.0, steel),
            (0.0015, 0.92, black),
            (0.0011, 0.78, iris),
            (0.0008, 0.62, glass_lens),
            (0.0004, 0.38, black),
        ]:
            cylinder((x, 0, z), r * scale, 0.0006, mat, 0.00012, parent)
        cylinder(
            (x + 0.0017, 0.002, 0.00008),
            r * 0.094,
            0.00014,
            lens_glint,
            0.00004,
            parent,
        )
    cylinder((0.031, 0, 0.0024), 0.00155, 0.0015, led, parent=parent)
    for x in [-0.069, 0.069]:
        for y in [-0.014, 0.014]:
            cylinder((x, y, 0.003), 0.00135, 0.0018, steel, parent=parent)
            cylinder((x, y, 0.002), 0.00075, 0.0006, graphite, parent=parent)
    for x in np.linspace(-0.052, 0.052, 23):
        box((x, 0.0217, 0.022), (0.002, 0.002, 0.012), black, 0.0005, parent)
    for x in [-0.077, 0.077]:
        cylinder((x, 0, 0.023), 0.009, 0.002, graphite, parent=parent, axis="X")
        cylinder((x * 1.012, 0, 0.023), 0.005, 0.0025, steel, parent=parent, axis="X")
    # Mast and integrated horizontal support go behind the arm.
    pad = parent.matrix_world @ Vector((0, 0, 0.052))
    box((0, 0, 0.05), (0.056, 0.026, 0.025), graphite, 0.004, parent)
    px, py, pz = pad
    box((px, (py - 0.129) / 2, pz), (0.027, py + 0.129, 0.025), graphite, 0.004)
    box((px + 0.013, (py - 0.13) / 2, pz), (0.002, py + 0.123, 0.006), steel, 0.0005)
    box((px, -0.129, (pz + 0.044) / 2), (0.034, 0.035, pz - 0.044), graphite, 0.003)
    for z in [0.087, 0.715, pz]:
        box((px, -0.129, z), (0.044, 0.045, 0.034), steel, 0.005)
        cylinder((px + 0.023, -0.129, z), 0.006, 0.004, graphite, axis="X")
    box((px, -0.129, 0.052), (0.106, 0.093, 0.014), graphite, 0.004)
    socket = parent.matrix_world @ Vector((-0.048, 0, 0.041))
    wire(
        [
            socket,
            (px - 0.051, py + 0.048, pz + 0.016),
            (px - 0.094, py + 0.015, pz + 0.038),
            (px - 0.073, py - 0.103, pz - 0.017),
            (px - 0.027, -0.154, pz + 0.024),
            (px - 0.028, -0.131, pz - 0.04),
            (px - 0.025, -0.132, 0.4),
            (px - 0.027, -0.131, 0.063),
            (px - 0.134, -0.127, 0.052),
        ],
        0.0033,
        black,
        None,
        "NURBS",
    )
    return parent


def robotcam_view(cam):
    camera = S.camera
    camera.matrix_world = Matrix(cam.world_from_camera.tolist())
    camera.data.type = "PERSP"
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.clip_start = 0.006
    camera.data.clip_end = 10
    camera.data.dof.use_dof = False
    camera.data.lens = camera.data.sensor_width * cam.k[0, 0] / WIDTH
    S.render.pixel_aspect_x = 1
    S.render.pixel_aspect_y = cam.k[0, 0] / cam.k[1, 1]
    S.view_layers[0].use_pass_z = True
    S.use_nodes = True
    nodes = S.node_tree.nodes
    out = nodes.new("CompositorNodeOutputFile")
    out.format.file_format = "OPEN_EXR"
    out.format.color_depth = "32"
    out.format.color_mode = "BW"
    out.file_slots[0].path = "depth-"
    S.node_tree.links.new(nodes.get("Render Layers").outputs["Depth"], out.inputs[0])
    return out


def shot(t):
    camera = S.camera
    if t < 1.0:
        pos = (0.49, 0.54 - 0.125 * t, 0.745 - 0.033 * t)
        aim = (0.103, 0.18, 0.834)
        lens, stop = 78, 9
    elif 4.125 <= t < 6.375:
        u = (t - 4.125) / 2.25
        pos = (-0.17 + 0.18 * u, 0.975, 0.96 - 0.08 * u)
        aim = (0.512, 0.175, 0.647)
        lens, stop = 45, 4.5
    elif 2.125 <= t < 8.125:
        u = (t - 1.875) / 6.25
        pos = (0.43 - 0.26 * u, 0.71, 0.555 + 0.197 * u)
        aim = (0.48, 0.235, 0.586)
        lens, stop = 68, 7.2
    else:
        s = math.sin(t * math.pi / 10)
        pos = (-0.37 + 0.58 * s, 1.71 - 0.16 * s, 1.01 - 0.25 * s)
        aim = (0.455, 0.204, 0.625)
        lens, stop = 33, 5.8
    camera.location = pos
    camera.rotation_euler = (Vector(aim) - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = lens
    camera.data.dof.use_dof = True
    camera.data.dof.focus_distance = (Vector(aim) - camera.location).length
    camera.data.dof.aperture_fstop = stop


def check_view(cam, row, body):
    # Independent scene queries check the depth pass and identify the foreground.
    depsgraph = bpy.context.evaluated_depsgraph_get()
    origin = Vector(cam.world_from_optical[:3, 3])

    def sample(u, v):
        x, y = cam.rays([u + 0.5, v + 0.5])
        ray = Vector(cam.world_from_optical[:3, :3] @ [x, y, 1])
        hit, point, _, _, obj, _ = S.ray_cast(depsgraph, origin, ray.normalized(), distance=10.0)
        if not hit:
            return None, False
        return float(cam.project(np.array(point))[1]), obj.original == body

    site, z = cam.project(TARGET + [row[3], 0, 0])
    u, v = map(int, site)
    depth, visible = sample(u, v)
    probes = [
        [x, y, sample(x, y)[0]] for y in (40, 124, 218, 320) for x in (60, 172, 255, 371, 472, 583)
    ]
    return {
        "uv": site.tolist(),
        "reference_z_m": float(z),
        "hit_z_m": depth,
        "visible": visible,
        "checks": probes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("subject", type=Path)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--sensor", action="store_true")
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--frames", type=int, nargs="+")
    args = parser.parse_args()
    a = np.load(args.run / "state.npy")
    model = mj.MjModel.from_xml_path(str(args.run / "arm.xml"))
    data = mj.MjData(model)
    setup(
        WIDTH if args.sensor else args.width,
        args.samples or (6 if args.sensor else 8),
        args.metal,
    )
    links = arm(args.assets)
    coil, pad = tool(links["openarm_left_link7"])
    breathe, body = animate_back(args.subject, model)
    stage()
    cam = RobotCam.for_study()
    camera_rig(cam)
    output = args.run / ("sensor" if args.sensor else "frames")
    output.mkdir(exist_ok=True)
    if args.sensor:
        cam.save(output / "camera.json")
        exr = robotcam_view(cam)
        exr.base_path = str(output.resolve())
    for f in args.frames or range(round(len(a) / HZ * FPS)):
        row = a[round(f * HZ / FPS)]
        data.qpos[:7], data.qpos[7] = row[7:], row[2]
        mj.mj_kinematics(model, data)
        for name, link in links.items():
            link.location = data.body(name).xpos
            link.rotation_mode = "QUATERNION"
            link.rotation_quaternion = data.body(name).xquat
        breathe(row)
        coil.scale.z = 1 - row[2] / 0.031
        pad.location.z = -row[2]
        if args.sensor:
            S.frame_set(f)
            check = check_view(cam, row, body)
            (output / f"{f:04d}.json").write_text(json.dumps(check, allow_nan=False))
        else:
            shot(f / FPS)
            bpy.context.view_layer.update()
            uv = world_to_camera_view(S, S.camera, Vector(cam.world_from_optical[:3, 3]))
            (output / f"{f:04d}.json").write_text(json.dumps([uv.x, 1 - uv.y]))
        S.render.filepath = str(output / f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

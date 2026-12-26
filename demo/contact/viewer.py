"""Run the headless physics loop with a separate, orbitable MuJoCo display model."""

import argparse
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from .robotcam import HEIGHT, RobotCam
from .simulate import CENTER, TARGET, URDF, model_xml, run, trajectory


def display_model(folder, arm, surface, *, radius_shift=None):
    xml = ET.fromstring(model_xml(surface))
    assets, world = xml.find("asset"), xml.find("worldbody")
    ET.SubElement(xml, "visual").append(ET.Element("global", offwidth="1280", offheight="720"))
    ET.SubElement(xml.find("visual"), "headlight", diffuse=".65 .65 .65", ambient=".39 .39 .39")
    ET.SubElement(xml.find("visual"), "rgba", haze=".81 .87 .9 1")
    ET.SubElement(
        assets,
        "texture",
        type="skybox",
        builtin="gradient",
        width="64",
        height="128",
        rgb1=".7 .8 .86",
        rgb2=".95 .96 .97",
    )
    ET.SubElement(assets, "texture", type="2d", name="color", file=str(folder / "fabric.png"))
    ET.SubElement(assets, "material", name="shirt", texture="color", specular=".06")
    ET.SubElement(assets, "mesh", name="body", file=str(folder / "seated.obj"), inertia="shell")

    def geom(parent, kind, pos, rgba=None, **attrs):
        if rgba:
            attrs["rgba"] = rgba
        return ET.SubElement(
            parent,
            "geom",
            type=kind,
            pos=pos,
            mass="0",
            contype="0",
            conaffinity="0",
            group="2",
            **attrs,
        )

    black = ".085 .12 .15 1"
    silver = ".76 .79 .81 1"
    sensor = RobotCam.for_study()
    rig = sensor.world_from_camera
    head = ET.SubElement(
        world,
        "body",
        name="camera_mount",
        pos=" ".join(map(str, rig[:3, 3])),
        xyaxes=" ".join(map(str, rig[:3, :2].T.ravel())),
    )
    # The viewer uses square pixels and a resizable viewport. Match the vertical
    # field of view. Use the recorded 16:9 sensor passes for pixel measurements.
    fovy = np.degrees(2 * np.arctan(HEIGHT / (2 * sensor.k[1, 1])))
    ET.SubElement(head, "camera", name="RobotCam", fovy=str(fovy))
    geom(head, "box", "0 0 .022", silver, size=".077 .022 .019")
    geom(head, "box", "0 0 .006", black, size=".075 .020 .004")
    for x, r in [(-0.057, 0.010), (-0.031, 0.006), (0, 0.013), (0.057, 0.010)]:
        geom(head, "cylinder", f"{x} 0 .002", silver, size=f"{r} .001")
        geom(head, "cylinder", f"{x} 0 .0008", ".012 .064 .093 1", size=f"{0.86 * r} .0007")
    geom(head, "cylinder", ".031 0 .001", ".08 .96 .46 1", size=".0018 .0007")
    geom(head, "box", "0 0 .05", black, size=".028 .013 .0125")
    px, py, pz, _ = rig @ [0, 0, 0.052, 1]
    geom(world, "box", f"{px} {(py - 0.129) / 2} {pz}", black, size=f".0135 {(py + 0.129) / 2} .0125")
    geom(world, "box", f"{px} -.129 {(pz + 0.044) / 2}", black, size=f".017 .0175 {(pz - 0.044) / 2}")
    for h in [0.087, 0.715, pz]:
        geom(world, "box", f"{px} -.129 {h}", silver, size=".022 .0225 .017")
    torso = world.find("body[@name='surface']")
    torso.find("geom").set("rgba", "0 0 0 0")
    geom(torso, "mesh", " ".join(map(str, -CENTER)), mesh="body", material="shirt")
    robot = ET.parse(URDF)
    for i in range(8):
        name = f"openarm_left_link{i}"
        spec = robot.find(f"link[@name='{name}']/visual")
        mesh = spec.find("geometry/mesh")
        path = (arm / mesh.get("filename").split("/", 1)[1]).with_suffix(".stl")
        ET.SubElement(
            assets, "mesh", name=name, file=str(path), scale=mesh.get("scale"), inertia="shell"
        )
        link = world.find(f".//body[@name='{name}']")
        geom(link, "mesh", spec.find("origin").get("xyz"), silver if i % 2 else black, mesh=name)

    geom(link, "cylinder", "0 0 .105", black, size=".034 .011")
    geom(link, "cylinder", "0 0 .132", ".85 .38 .12 1", size=".012 .018")
    for x in (-0.023, 0.023):
        geom(link, "cylinder", f"{x} 0 .134", silver, size=".003 .019")
    pad = world.find(".//body[@name='pad']")
    pad.find("geom").set("rgba", black)
    if radius_shift is None:
        geom(pad, "cylinder", "0 0 -.028", black, size=".034 .008")
        geom(pad, "cylinder", "0 0 -.012", silver, size=".029 .01")
    else:
        from .probe_replay import LAYERS
        from .simulate import TOOL

        pad.find("geom").set("rgba", "0 0 0 0")
        for i, (center, radius, height) in enumerate(LAYERS):
            geom(
                pad,
                "cylinder",
                f"0 0 {center - TOOL}",
                black if i % 2 == 0 else silver,
                size=f"{radius + radius_shift} {height / 2}",
            )
        for x in (-0.023, 0.023):
            geom(pad, "cylinder", f"{x} 0 {0.15 - TOOL}", black, size=".006 .0065")
    geom(world, "box", "0 -.017 .423", silver, size=".061 .0475 .3455")
    geom(world, "box", "-.16 -.035 0", silver, size=".355 .405 .08")
    geom(world, "box", ".82 .16 .05", black, size=".23 .25 .037")
    geom(world, "cylinder", ".82 .16 -.188", silver, size=".041 .221")
    geom(world, "plane", "0 0 -.409", ".44 .54 .59 1", size="3 3 .01")
    ET.SubElement(
        world, "light", pos="0 1.2 2.2", dir=".4 -1 -2", diffuse=".30 .28 .26", castshadow="false"
    )
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def camera(cam, close, sensor_id=None):
    if sensor_id is not None:
        cam.type = mj.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = sensor_id
        return
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.fixedcamid = -1
    cam.lookat[:] = [0.48, 0.235, 0.586] if close else [0.43, 0.18, 0.59]
    cam.azimuth = -68 if close else -65
    cam.elevation = -11
    cam.distance = 0.35 if close else 1.51


def show(model, data, row):
    data.time = row[0]
    data.qpos[:7], data.qpos[7] = row[7:], row[2]
    data.mocap_pos[0] = TARGET + [row[3], 0, 0]
    mj.mj_forward(model, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--snapshot", type=Path, help="Render the hold without opening a window")
    views = parser.add_mutually_exclusive_group()
    views.add_argument("--close", action="store_true")
    views.add_argument("--sensor", action="store_true", help="Start in the fixed RobotCam view")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--open-loop", action="store_true")
    controls.add_argument(
        "--combined",
        action="store_true",
        help="Compare the depth and damping controller with enhanced spring feedback",
    )
    controls.add_argument(
        "--paired",
        action="store_true",
        help="Compare same-ray calibration with released rim tracking on the seated patch",
    )
    parser.add_argument("--cycles", type=int, help="Exit after this many ten-second cycles")
    args = parser.parse_args()
    surface = np.load(args.folder / "surface.npy")
    shift = None
    if args.paired:
        from dataclasses import replace

        from .probe_trials import condition
        from .stepped_experiment import setup
        from .trial import make_case

        case = replace(make_case(121300, "standard"), surface=surface)
        field = condition("joint", case.seed)
        shift = field.radius - 0.032
    model = display_model(args.folder.resolve(), args.assets.resolve(), surface, radius_shift=shift)
    sensor_id = model.camera("RobotCam").id
    data = mj.MjData(model)
    ik = trajectory(mj.MjModel.from_xml_string(model_xml(surface)))
    feedback = not args.open_loop

    def name(enabled):
        if args.paired:
            return "Same-ray calibration" if enabled else "Released rim"
        if args.combined:
            return "Depth + damping" if enabled else "Spring only"
        return "Feedback" if enabled else "Open loop"

    def cycle(enabled, on_frame=None):
        if args.paired:
            control, stream = setup(case, field, "paired" if enabled else "released")
            return run(
                feedback=False,
                surface=surface,
                ik=ik,
                motion=case.motion,
                controller=control,
                camera=stream,
                on_frame=on_frame,
            )
        if not args.combined:
            return run(feedback=enabled, surface=surface, ik=ik, on_frame=on_frame)
        from .damping import DampedController
        from .depth import DepthStream, Noise

        camera_stream = DepthStream(1100, Noise(0.7, 0.05, 40)) if enabled else None
        control = DampedController("rim", 18) if enabled else DampedController("spring", 0)
        return run(
            feedback=False,
            surface=surface,
            ik=ik,
            controller=control,
            camera=camera_stream,
            on_frame=on_frame,
        )

    if args.snapshot:
        from PIL import Image

        cam = mj.MjvCamera()
        camera(cam, args.close, sensor_id if args.sensor else None)
        show(model, data, cycle(feedback)[5000])
        with mj.Renderer(model, 540, 960) as renderer:
            renderer.update_scene(data, camera=cam)
            Image.fromarray(renderer.render()).save(args.snapshot)
        return

    import mujoco.viewer

    # Mouse interactions affect only this display copy. The solver never accepts forces from the GUI.
    close, sensor = args.close, args.sensor
    reset_camera = True

    def key(code):
        nonlocal feedback, close, sensor, reset_camera
        if code == ord("C"):
            close, sensor, reset_camera = not close, False, True
        if code == ord("V"):
            sensor, reset_camera = not sensor, True
        if code == ord("F"):
            feedback = not feedback
            print("Next cycle:", name(feedback), flush=True)

    with mujoco.viewer.launch_passive(model, data, key_callback=key) as window:
        cycles = 0

        def refresh(row):
            nonlocal reset_camera, frames
            if not window.is_running():
                raise StopIteration
            # Skip late presentation frames, never solver ticks. The display GPU can
            # be busy rendering offline shots at the same time.
            due = start + row[0] - time.monotonic()
            if due < -0.016 and not reset_camera and row[0] < 9.98:
                return
            time.sleep(max(0, due))
            frames += 1
            with window.lock():
                if reset_camera:
                    camera(window.cam, close, sensor_id if sensor else None)
                    reset_camera = False
                show(model, data, row)
            mode = name(active)
            next_mode = name(feedback)
            window.set_texts(
                (
                    mj.mjtFont.mjFONT_NORMAL,
                    mj.mjtGridPos.mjGRID_TOPLEFT,
                    f"{mode}    {row[0]:.2f} s   |   {row[1]:.2f} N   |   {max(row[2], 0) * 1000:.2f} mm",
                    f"V  RobotCam    C  Exterior    F  Next cycle: {next_mode}",
                )
            )
            window.sync(state_only=True)

        while window.is_running():
            if args.cycles is not None and cycles >= args.cycles:
                break
            cycles += 1
            frames = 0
            active = feedback
            start = time.monotonic()
            print("Running", name(feedback), flush=True)
            try:
                cycle(active, refresh)
                elapsed = time.monotonic() - start
                print(f"Cycle {cycles}: {elapsed:.2f} s, {frames / elapsed:.1f} display updates/s")
            except StopIteration:
                break


if __name__ == "__main__":
    main()

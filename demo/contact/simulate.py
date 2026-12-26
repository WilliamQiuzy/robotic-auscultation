"""Run a headless OpenArm approach, compliant hold and withdrawal in MuJoCo."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / "sim/auscultation_expert_layout_v1/openarm_v10_follower_stetho.urdf"
TARGET = np.array([0.546, 0.235, 0.586])
DURATION = 10
HZ = 1000
CENTER = np.array([-0.1214, 0.06, 1.37])
TOOL = 0.188
HOLD = (3.55, 6.65)
SPRING = 500
GOAL_N = 4
TRAVEL = GOAL_N / SPRING
FPS = 24


def model_xml(surface=None, *, camera_head=False):
    robot = ET.parse(URDF)
    xml = ET.fromstring("""
    <mujoco model="OpenArm contact study">
      <option timestep=".001" integrator="implicitfast" gravity="0 0 -9.81"/>
      <compiler angle="radian"/>
      <worldbody>
        <body name="surface" mocap="true">
          <geom type="plane" size=".15 .15 .01" zaxis="-1 0 0" condim="1"
                solref=".012 1" solimp=".45 .80 .003"/>
        </body>
      </worldbody>
      <actuator/>
    </mujoco>""")
    if surface is not None:
        # The field's local X, Y and Z axes are +Y, -Z and -X in world space.
        # XML rows start at positive local Y. Store the height relative to its minimum.
        if surface.shape != (11, 11) or not np.isfinite(surface).all() or np.ptp(surface) <= 0:
            raise ValueError("Invalid contact patch")
        geom = xml.find("worldbody/body/geom")
        del geom.attrib["size"], geom.attrib["zaxis"]
        geom.attrib.update(
            type="hfield", hfield="shirt", xyaxes="0 1 0 0 0 -1", pos=f"{surface.max()} 0 0"
        )
        ET.SubElement(
            ET.SubElement(xml, "asset"),
            "hfield",
            name="shirt",
            nrow="11",
            ncol="11",
            size=f".045 .045 {np.ptp(surface)} .025",
            elevation=" ".join(map(str, -surface.flatten())),
        )
    parent = xml.find("worldbody")
    for i in range(8):
        name = f"openarm_left_link{i}"
        spec = next(j for j in robot.findall("joint") if j.find("child").get("link") == name)
        origin = spec.find("origin")
        quat = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_quat()
        parent = ET.SubElement(
            parent,
            "body",
            name=name,
            pos=origin.get("xyz"),
            quat=" ".join(map(str, np.roll(quat, 1))),
            gravcomp="1",
        )
        if not i:
            continue
        inertia = robot.find(f"link[@name='{name}']/inertial")
        full = " ".join(
            inertia.find("inertia").get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
        )
        ET.SubElement(
            parent,
            "inertial",
            pos=inertia.find("origin").get("xyz"),
            mass=inertia.find("mass").get("value"),
            fullinertia=full,
        )
        limit = spec.find("limit")
        ET.SubElement(
            parent,
            "joint",
            name=spec.get("name"),
            axis=spec.find("axis").get("xyz"),
            range=limit.get("lower") + " " + limit.get("upper"),
            armature=".012",
        )
        effort = limit.get("effort")
        kp, kv = (900, 32) if i < 5 else (220, 4)
        ET.SubElement(
            xml.find("actuator"),
            "position",
            joint=spec.get("name"),
            kp=str(kp),
            kv=str(kv),
            forcerange=f"-{effort} {effort}",
        )
    parent.append(
        ET.fromstring(f"""
      <body name="pad" pos="0 0 {TOOL}" gravcomp="1">
        <joint type="slide" axis="0 0 -1" range="0 .011" stiffness="{SPRING}" damping="18"
               solreflimit=".003 1"/>
        <inertial pos="0 0 -.018" mass=".32" diaginertia=".0001 .0001 .0001"/>
        <geom type="cylinder" size=".026 .00125" pos="0 0 -.00125" condim="1"
              solref=".012 1" solimp=".45 .80 .003"/>
      </body>""")
    )
    if camera_head:
        # Ray-visible housing, with no additional mass or collision contacts.
        ET.SubElement(
            parent[-1],
            "geom",
            type="cylinder",
            pos="0 0 -.024",
            size=".032 .021",
            mass="0",
            contype="0",
            conaffinity="0",
        )
    return ET.tostring(xml, encoding="unicode")


def solve(model, target, seed):
    data = mj.MjData(model)
    pad = data.body("pad")

    def residual(q):
        data.qpos[:7] = q
        mj.mj_kinematics(model, data)
        return np.r_[
            pad.xpos - target, 0.18 * (pad.xmat.reshape(3, 3)[:, 2] - [1, 0, 0]), 0.0001 * (q - seed)
        ]

    result = least_squares(residual, seed, bounds=model.jnt_range[:7].T, gtol=1e-10)
    if np.linalg.norm(result.fun[:6]) > 1e-5:
        raise ValueError(f"Target outside IK tolerance: {target}, {result.fun}")
    return result.x


def trajectory(model):
    from scipy.interpolate import CubicSpline

    # Lock the tool axis, leaving roll free. Follow a single IK branch.
    seed = np.array([-0.35, -0.2, 0.15, 2.0, 0.0, 0.0, 0.8])
    grid = np.linspace(-0.16, 0.02, 19)
    poses = []
    for x in grid:
        seed = solve(model, TARGET + [x, 0, 0], seed)
        poses.append(seed)
    return CubicSpline(grid, poses, extrapolate=False)


def command(t):
    from scipy.interpolate import PchipInterpolator

    # Slow down before touch. Retract along the same path.
    knots = [0, 0.25, 2.1, 2.65, 3.5, 6.65, 7.5, 8.05, 9.75, 10.0]
    depths = [-0.155, -0.155, -0.012, 0, TRAVEL, TRAVEL, 0, -0.012, -0.155, -0.155]
    return PchipInterpolator(knots, depths)(t)


def run(
    amplitude=0.0025,
    feedback=True,
    surface=None,
    *,
    on_frame=None,
    ik=None,
    motion=None,
    controller=None,
    camera=None,
    axial=None,
):
    """Rows contain time, normal force, travel, surface displacement, tool XYZ and q1:7 (SI)."""
    model = mj.MjModel.from_xml_string(model_xml(surface, camera_head=camera is not None))
    if not np.isclose(model.opt.timestep * HZ, 1):
        raise ValueError("Model and sampling clocks differ")
    if ik is None:
        ik = trajectory(model)
    data = mj.MjData(model)
    t = np.arange(DURATION * HZ) / HZ
    depth = command(t)
    wall = amplitude * np.sin(2 * np.pi * (t - 2.65) / 3.6)
    if motion is not None:
        if motion.shape != wall.shape or not np.isfinite(motion).all():
            raise ValueError("Invalid surface motion")
        wall = motion
    if axial is not None and axial.shape != wall.shape:
        raise ValueError("Axial output must have one slot per step")
    data.qpos[:7] = ik(depth[0])
    contact = np.zeros(6)
    rows = np.empty((len(t), 14))
    correction = 0.0
    for i, now in enumerate(t):
        # Displacement feedback follows the moving surface during the dwell.
        if feedback and 3.15 < now < 6.65:
            correction = np.clip(correction + 18 * (TRAVEL - data.qpos[7]) / HZ, -0.005, 0.005)
        if now >= 6.65:
            correction *= 1.0 - 6.0 / HZ
        requested = depth[i] + correction
        if controller is not None:
            measurement = camera.poll(i) if camera is not None else None
            requested = controller.step(i, depth[i], data.qpos[7], measurement)
        data.ctrl[:] = ik(requested)
        data.mocap_pos[0] = TARGET + [wall[i], 0, 0]
        mj.mj_step1(model, data)
        if camera is not None and i % camera.period == 0:
            camera.capture(model, data, i)
        q = data.qpos.copy()
        tip = data.body("pad").xpos.copy()
        mj.mj_step2(model, data)
        force = 0.0
        projected = 0.0
        for j in range(data.ncon):
            mj.mj_contactForce(model, data, j, contact)
            force += contact[0]
            if axial is not None:
                # The normal points from geom 1 to geom 2. The pad slide axis
                # points in compression. This scene has frictionless contacts.
                hit = data.contact[j]
                sign = 1 if hit.geom[0] == 0 else -1
                projected += sign * contact[0] * (hit.frame[:3] @ data.xaxis[7])
        if axial is not None:
            axial[i] = projected
        rows[i] = [now, force, q[7], wall[i], *tip, *q[:7]]
        if on_frame and i % 16 == 0:
            on_frame(rows[i])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--open-loop", action="store_true")
    parser.add_argument(
        "--surface", type=Path, help="Local clothed back patch from demo.contact.subject"
    )
    parser.add_argument("--amplitude-mm", type=float, default=2.5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    surface = np.load(args.surface) if args.surface else None
    if not 0 <= args.amplitude_mm <= 3.75:
        parser.error("Use 0 to 3.75 mm within the studied motion range")
    a = run(args.amplitude_mm / 1000, not args.open_loop, surface)
    if not np.isfinite(a).all():
        raise RuntimeError("Invalid simulation state")
    metadata = {
        "feedback": not args.open_loop,
        "amplitude_mm": args.amplitude_mm,
        "surface": "clothed" if surface is not None else "plane",
        "mujoco": mj.__version__,
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2))
    np.save(args.output / "state.npy", a)
    (args.output / "arm.xml").write_text(model_xml(surface))
    active = np.flatnonzero(a[:, 1] > 0.05)
    if not active.size:
        raise RuntimeError("The simulation did not make contact")
    begin, end = (int(t * HZ) for t in HOLD)
    stats = {
        "first_touch_s": a[active[0], 0],
        "last_touch_s": a[active[-1], 0],
        "peak_n": a[:, 1].max(),
        "travel_mm": 1000 * a[:, 2].max(),
        "hold_mae_n": np.abs(a[begin:end, 1] - GOAL_N).mean(),
        "lateral_error_mm": 1000 * np.linalg.norm(a[:, 5:7] - TARGET[1:], axis=1).max(),
    }
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

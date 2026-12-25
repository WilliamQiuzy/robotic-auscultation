# OpenArm contact simulation

[Play the study](https://williamqiuzy.github.io/robotic-auscultation/) · [Video with sound](https://williamqiuzy.github.io/robotic-auscultation/assets/contact/cycle.mp4) · [Synchronized measurements](assets/contact/trace.json) · [Architecture](assets/architecture.svg)

Watch the gap close between the probe and the shirt. As the back moves, the controller adjusts the wrist to keep the spring near 8 mm of compression. Toggle **Overlay open loop** to compare the measured force curves. The video always shows feedback control. Click **Sound off** to enable synthesized sound, drag the waveform to seek or click **1×** for half or quarter speed.

The browser plays a rendered simulation. The [interactive viewer](#interactive-viewer) runs the seven-joint dynamics again and lets you orbit the scene. Both are separate from the [GPT-6.3 supervisor](astra_native_supervisor_v1.md), [agent replay](ASTRA.md) and [original Isaac Sim comparison](history.html#rebuilt-comparison). No part of this study connects to hardware, queries a model, uses patient recordings or measures clinical performance.

## What was compared

Both runs use the same prescribed target, surface geometry, joint drives and ten-second trajectory. Open loop here means the wrist follows the nominal trajectory without spring feedback. The joint position servos remain active in both runs. The feedback variant integrates the difference between desired and measured spring travel, limits its depth correction to ±5 mm and decays that correction during withdrawal.

The table reports mean absolute error relative to the illustrative 4 N target during simulation time [3.55, 6.65) s. Each entry uses 3,100 solver samples. Amplitude is one-sided, with a 3.6 s period.

| Surface amplitude | Open loop | Feedback |
|---:|---:|---:|
| 0 mm | 0.3315 N | 0.0003 N |
| 1.25 mm | 0.3755 N | 0.0408 N |
| **2.50 mm · video** | **0.7038 N** | **0.0814 N** |
| 3.75 mm | 1.0512 N | 0.1227 N |

In the rendered run, total normal force first exceeded 0.05 N at 2.727 s and last exceeded it at 7.299 s. Peak force over the entire motion was 4.476 N and peak spring travel was 8.647 mm. The small transient at engagement lies outside the hold interval. This is a deterministic sensitivity check on one posture, site and motion pattern. The numbers do not qualify a force setting for use on people.

## Model and limitations

- **Geometry.** Blender poses a clothed, rigged adult model on a stool. The script casts 121 rays onto a 90 × 90 mm patch of the shirt. MuJoCo uses that height field directly. The upper-back site is selected in the asset frame. It has no anatomical landmark label.
- **Motion.** The left arm uses the joint axes, limits, effort caps, masses and inertial tensors in the repository [URDF](../sim/auscultation_expert_layout_v1/openarm_v10_follower_stetho.urdf). A bounded inverse-kinematics solve builds a reference curve. MuJoCo integrates gravity-compensated joints and a passive slide at 1 ms intervals. Servo gains, tool offset, damping, 500 N/m spring and 11 mm travel are simulation parameters for this example.
- **Contact.** Only the 52 mm disk and the prescribed moving patch participate in contact. Display meshes do not supply whole-body collision checks. The plotted force sums solver normal forces. Spring travel drives feedback. Surface motion is prescribed, with no physiological breathing model, tangential friction, tissue calibration or acoustic coupling. The Cycles render tapers the displacement across the torso and approximates a small indentation at the rim. The lighter native viewer moves the clothed mesh rigidly with the sampled patch.
- **Audio.** Joint speed drives motor noise. Contact transitions excite short damped pulses. The force-dependent gain and surface velocity shape filtered noise. The stereo track uses 48 kHz synthetic samples, with no stethoscope measurement, diagnostic content or music. The browser shows the pre-encode RMS envelope and force samples at 100 Hz, indexed by video time.
- **Timing.** The offline movie uses 24 frames per simulated second. Interactive rendering is independent of the 1 kHz integration clock. Late display updates may be skipped while keeping every solver step.

## Reproduce locally

Use a separate Python 3.11 environment. The example below was run on macOS with Apple Silicon. Install FFmpeg with libx264 and AAC support, the WebP command line tools including img2webp, Git and unzip. Only the render command uses Blender Cycles. Blender's Python package also handles the FBX import.

```sh
export STUDY="$HOME/openarm-contact-local"
mkdir -p "$STUDY"
python3.11 -m venv "$STUDY/env"
. "$STUDY/env/bin/activate"
python -m pip install -r demo/contact/requirements.txt
```

A quick numerical smoke test runs without external geometry. It uses a **flat plane** and cannot reproduce the clothed-surface table.

```sh
python -m demo.contact.simulate "$STUDY/plane"
```

### External assets

Get **30017 Vivian** from [3DPEOPLE Free Models](https://3dpeople.com/en/free-3dpeople/). Save the free archive as $STUDY/vivian.zip. The study used SHA-256 `31343f106f290d286250b289faab0c6c3d083c7b327ac9a9bcc6937d8b63b4a9`. Review the [3DPEOPLE terms](https://3dpeople.com/en/terms-and-conditions/) before using it. Keep the source, extracted textures, transformed geometry, sampled patch and generated XML outside Git. This project distributes rendered views only. The model depicts a simulation subject and does not represent a patient.

The arm visuals come from [Enactic OpenArm Description](https://github.com/enactic/openarm_description/tree/846a82d8baf64efdbb7f55c7f64b9b004939061b) under its [Apache 2.0 license](https://github.com/enactic/openarm_description/blob/846a82d8baf64efdbb7f55c7f64b9b004939061b/LICENSE.txt). The render applies the left-arm transforms, assigns materials, and adds a simplified procedural mount. Raw CAD stays in your separate checkout.

```sh
mkdir -p "$STUDY/subject"
unzip -j "$STUDY/vivian.zip" '*/30017_Fbx.zip' '*/tex.zip' -d "$STUDY"
unzip -o "$STUDY/30017_Fbx.zip" -d "$STUDY/subject"
unzip -o "$STUDY/tex.zip" -d "$STUDY/subject"
git init "$STUDY/openarm"
git -C "$STUDY/openarm" fetch --depth=1 https://github.com/enactic/openarm_description.git 846a82d8baf64efdbb7f55c7f64b9b004939061b
git -C "$STUDY/openarm" checkout --detach FETCH_HEAD
python -m demo.contact.subject "$STUDY/subject" "$STUDY/back.npy" --viewer-assets "$STUDY/viewer"
```

### Interactive viewer

```sh
# macOS uses MuJoCo's main-thread launcher. Use python instead on Linux.
mjpython -m demo.contact.viewer "$STUDY/viewer" "$STUDY/openarm"
```

Drag to orbit. Press **C** for the contact camera and **F** to switch feedback for the next cycle. The overlay shows the current solver time, force and travel. Use `--cycles 1` to exit automatically or `--snapshot "$STUDY/hold.png"` to render one frame. If the macOS launcher cannot find otool and the standalone Command Line Tools are installed, prefix the command with `DEVELOPER_DIR=/Library/Developer/CommandLineTools`. The viewer is silent. Use the rendered movie for synthesized sound.

### Generate the paired runs and movie

```sh
python -m demo.contact.simulate "$STUDY/feedback" --surface "$STUDY/back.npy"
python -m demo.contact.simulate "$STUDY/open" --surface "$STUDY/back.npy" --open-loop
python -m demo.contact.render "$STUDY/feedback" "$STUDY/openarm" "$STUDY/subject" --metal
python -m demo.contact.produce "$STUDY/feedback" "$STUDY/open" --output "$STUDY/movie"
```

Omit `--metal` for CPU rendering. Use `--frames 0 70 120 210` for a preview. For the table, repeat the two simulation commands with `--amplitude-mm` set to 0, 1.25, 2.5 or 3.75 and use fresh output directories. The solver writes `state.npy` with columns for seconds, newtons, travel in meters, surface offset in meters, tool XYZ in meters and seven joint angles in radians. Rendering and audio encoding can vary with the device and codec build.

The source for the architecture diagram is [draw_architecture.py](../auscultation/scripts/qc/draw_architecture.py). Run `python auscultation/scripts/qc/draw_architecture.py` to regenerate SVG and PNG.

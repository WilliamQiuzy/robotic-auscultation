# Robotic Auscultation

[**Explore the cameras**](https://williamqiuzy.github.io/robotic-auscultation/) · [Probe calibration](https://williamqiuzy.github.io/robotic-auscultation/probe-study.html) · [Paired experiments](https://williamqiuzy.github.io/robotic-auscultation/contact-study.html) · [Watch with sound](https://williamqiuzy.github.io/robotic-auscultation/assets/contact/cycle.mp4) · [Reproduce in MuJoCo](docs/CONTACT.md) · [Direct the agent](https://williamqiuzy.github.io/robotic-auscultation/#agent)

Watch a seven-joint OpenArm bring a spring-loaded stethoscope to a seated human model. The wide view shows the fixed RGB-D camera above the arm. The two panels on the right show its color image and optical depth at the same instant.

[![External, RobotCam color and depth views of a simulated contact cycle with force and spring travel](docs/assets/contact/loop.webp)](https://williamqiuzy.github.io/robotic-auscultation/)

Choose [**See occlusion**](https://williamqiuzy.github.io/robotic-auscultation/#occlusion) in the player. At 1.625 s the tool hides the target. Switch between **RGB** and **Depth** to see why the measured surface suddenly moves closer. [**See return**](https://williamqiuzy.github.io/robotic-auscultation/#clear) jumps to the first clear frame at 8.583 s. Turn on sound for synthesized motor and contact audio.

**Force tracking in this simulation** · Over a 3.1 s hold with 2.5 mm surface motion and a 4 N target, the mean absolute force error was **0.08 N with feedback** and **0.70 N open loop**. The [paired runs](docs/CONTACT.md) use the same motion and body surface. This is a single synthetic contact study with no patient recording or clinical validation.

### Can the first approach work without a calibration touch?

[**Watch the optical scan**](https://williamqiuzy.github.io/robotic-auscultation/first-visit.html) · [Results and reproduction](docs/FIRST_VISIT_STUDY.md) · [Protocol](docs/FIRST_VISIT_PROTOCOL.md)

A simulated line projector measures the target and checks its angle against the moving probe. On 80 new simulated approaches with measured camera errors, first-touch timing MAE was **24.21 ms** with this reference, **51.95 ms** with a previous contact map and **152.26 ms** with spring feedback. As target bias changed during approach, the corresponding errors were **25.60**, **156.64** and **152.26 ms**. When rim images were unavailable throughout tracking the controller matched spring. The study includes the first version's failed peak-force check. The additional optics and robot contact have not been physically validated.

### Can a previous touch help the next approach?

[**Replay all 80 approaches**](https://williamqiuzy.github.io/robotic-auscultation/occlusion-study.html) · [Results and reproduction](docs/OCCLUSION_STUDY.md) · [Protocol](docs/OCCLUSION_PROTOCOL.md)

With one earlier spring contact per site, the controller compares target and probe readings on the same camera rays. Vision changed the command before contact in **80 of 80** simulated approaches with measured camera errors. Mean absolute first-touch error fell from **150.46 to 43.59 ms** against spring feedback. Gains persisted on new trajectories and new image regions. A stored map alone did just as well under stable conditions. Measuring the probe again helped under shared camera drift. When only the target bias changed, the benefit disappeared.

### Does a depth correction transfer between surfaces?

[**Explore the real camera measurements**](https://williamqiuzy.github.io/robotic-auscultation/transfer-study.html) · [Results and reproduction](docs/TRANSFER_STUDY.md) · [Protocol](docs/TRANSFER_PROTOCOL.md)

A calibration sweep reduced mean absolute displacement error from **4.60 to 2.49 mm** across 21 held-out materials. A separate multi-frequency method reduced radial error from **36.17 to 17.54 mm** on eight held-out scenes. Both experiments use public sensor recordings. In simulated contact, the second method alone still left large timing errors. In that earlier evaluation, the controller rejected all 80 measured-error cases and matched spring feedback. It accepted visual corrections on 279 of 280 synthetic trajectories.

### Using the probe to calibrate the camera

[**Follow one pixel through occlusion**](https://williamqiuzy.github.io/robotic-auscultation/probe-study.html) · [Method and counterexamples](docs/PROBE_STUDY.md) · [Experiment protocol](docs/PROBE_PROTOCOL.md)

A depth pixel first sees the surface, then the side of the stethoscope, then its rear face. We use the difference between the two tool readings to estimate the housing radius and correct the earlier surface reading. This requires no training or separate calibration motion.

Across 40 held-out simulations with spatial depth bias and a radius error, mean absolute first-touch timing error fell from **87.3 to 42.8 ms**. A separate eight-layer probe test gave **98.6 to 41.6 ms**. When tool and surface returns had different biases the original correction made timing worse. Partial correction helped in a fresh follow-up, which missed its four-group criterion. [Inspect all 480 held-out scenes](https://williamqiuzy.github.io/robotic-auscultation/probe-study.html#results).

### Seeing around the probe

Can depth guide the arm when the stethoscope hides its target? In 128 simulated scenes, tracking the rim reduced first-touch timing error from **133.5 to 76.7 ms**. It reduced waveform force error by 3.8%, below the 20% study target.

A follow-up used **128 fresh scenes** and included spring damping in the control reference. The combined controller lowered mean waveform error from **0.0712 to 0.0293 N** versus enhanced spring feedback. Damping alone reached 0.0360 N. The camera's added value weakened under blackout and calibration shift. These experiments use separate simulations from the film above.

[Inspect all paired trials](https://williamqiuzy.github.io/robotic-auscultation/contact-study.html) · [Read the protocols, limitations and CPU reproduction steps](docs/CONTACT_RESEARCH.md)

### System architecture

[![Two control loops and a separate recorded replay interface](auscultation/docs/figures/model_architecture.png)](docs/assets/architecture.svg)

GPT-6.3 selects high-level skills in the [native Isaac Sim configuration](docs/astra_native_supervisor_v1.md). The MuJoCo controller uses spring travel for feedback. Its [RobotCam observations](docs/CONTACT.md#what-robotcam-measures) let you inspect visibility independently. The browser lets you inspect both the new contact study and saved agent decisions.

### Agentic replay

[Watch a single-call run · 31 s](https://williamqiuzy.github.io/robotic-auscultation/assets/agent/local-run.mp4) · [Run GPT-6.3 locally](docs/ASTRA.md) · [Archived results](https://williamqiuzy.github.io/robotic-auscultation/history.html#rebuilt-comparison)

**GPT-6.3 Astra directs an OpenArm replay.** The agent can plan the sequence in one call or decide at each checkpoint. Try *Inspect* to see the close-up, then *Cancel* to stop before contact.

[![GPT-6.3 inspecting the tool during playback of a recorded Isaac Sim episode](docs/assets/agent/replay.webp)](https://williamqiuzy.github.io/robotic-auscultation/)

### Give the agent a goal

From a checkout with Python 3.10+ and a signed-in Codex CLI with GPT-6.3 Astra access, run

```sh
python3 -m demo.agent
```

Open the local URL, select **Run GPT-6.3** and try *“Show the tool up close, then stop before contact.”* **Plan once** sends the recorded views in a single request. **Checkpoints** sends only the current view at each step, using up to four requests. The [public player](https://williamqiuzy.github.io/robotic-auscultation/#agent) replays saved decisions without an account.

For the same English inspection request, the median time waiting for GPT-6.3 fell from **16.66 s** across three calls to **6.63 s** in one call. Both modes chose the same actions in all five runs per mode. These [replay timings](docs/ASTRA.md#replay-timing) exclude video time and do not measure native control speed.

| Recorded goal | GPT-6.3 playback decisions |
|---|---|
| [Full cycle](docs/data/agent-cycle.json) | Approach → contact and release → return |
| [Inspect](docs/data/agent-inspect.json) | Approach → request a close-up → contact and release → return |
| [Cancel at park](docs/data/agent-cancel.json) | Approach → stop |

These nine image-based decisions share one archived Isaac Sim recording. The original motion came from GPT-6 Astra and the analytic controller. The separate [native supervisor](docs/astra_native_supervisor_v1.md) now requests GPT-6.3 for high-level skills. The local controller owns all motion and force feedback. **No new Isaac Sim score, hardware run or clinical result is claimed.**

### Research archive

[Train ACT](docs/TRAINING.md) · [Source26 CPU fixtures / native rerun](docs/SOURCE26_REPRODUCTION.md) · [Source28 code / CPU fixtures](docs/SOURCE28_REPRODUCTION.md) · [ACT repair experiment log](docs/drafts/act-recovery-20261106.html) · [Evaluation & benchmark](docs/BENCHMARK.md) · [Astra integration](docs/ASTRA.md)

<details>
<summary>November 2026 simulation evidence and training results</summary>

### Closed matched simulation comparison · November 6, 2026

**Expert 8/8 · state-only ACT 0/8 · Astra + analytic expert 8/8.** All 24 original native qualifications are closed on the same fixed scenarios: **two held-out identities × two already-seen seated poses × R3/L3**, eight independent home-start episodes per system. ACT had six posture-envelope stops and two original mesh-clearance stops; the selected model was invoked in all eight. Astra made 24 real `gpt-6-astra`/Codex CLI decisions with 24 admitted/completed local skills and no fallback. **Astra’s tie with the analytic expert does not establish improved motor control or causal sensor use.** This compares complete assisted systems, not a learned-motor model ranking or a continuous ten-point examination.

The new ACT fit completed **20,000 updates**, selecting **step 4,500**. The export contains **14 TRAIN expert episodes / 4 selection-VAL expert episodes**, from four TRAIN identities / one selection identity, within 20 planned data slots (two geometric absences retained). TRAIN/selection-VAL H20 target MAE is **5.664018/26.522571 mrad**; this is offline prediction error, not measured tracking/contact success. ACT observes q7 + given-target-relative position3 + rotation6D + confidence1, H2=34 features, with no RGB-D/Hall model input. Astra chooses continue/abort at three fixed boundaries; GivenContactExpert supplies local motor/contact control. Every system receives a prescribed 3D target, not a trained visual point localizer.

Astra service Codex CLI wall time is **6.032–11.578 s/call (mean 8.577)**; client observation/inference wall is **6.364–12.017 s (mean 8.968)**. HTTP-only latency and pricing remain unknown/null. Reported usage is 656,352 input tokens, 29,568 separately reported cached inputs, 2,645 output tokens and 16 reasoning output tokens. Native simulation used the replacement NVIDIA A40; ACT inference ran on CPU. A separately labeled after-run hardware observation records 46,068 MiB / driver 595.91.07. Worker parallelism 3/3/1 prevents a controlled speed claim. Videos use simulation time and omit inference pauses.

[Three actual same-case videos, training curve and bounded diagnosis](docs/drafts/rebuild-20261105.html) · [Canonical closed comparison](docs/evidence/rebuilt-matched-20261106-v3.json) · [Reporting contract](benchmarks/MATCHED_QUALIFIED_RESULTS_V2.md) · [Hardware/real-world gaps](docs/real_world_gap_20261105.md). Original qualifiers supply physical verdicts; unreported metric extrema stay null. Raw arrays, weights and licensed assets are not bundled; native reproduction needs a separately provisioned runtime and fresh local qualification. No clinical, acoustic, clothing, moving-patient or broad population claim is established. The historical release below keeps its original cohorts, numbers and assets.

### Historical simulation demo release · November 5, 2026

This release makes the training task, actual simulator videos and evaluation evidence available together. **The analytic expert is qualified; the published ACT pilot is not yet usable.** The task has ten posterior targets, but this small release does not validate all ten with a learned model.

| Published evidence | Result | Interpretation |
|---|---|---|
| Analytic expert, fixed eight-case physical qualification | **8/8** | Actual approach, contact, ≥3 s valid hold, unload and home |
| Official state-only ACT, two 5,000-step trials | TRAIN/VAL MAE **7.396/126.991 mrad** for the selected augmentation-on model | Seven TRAIN bodies / one selection VAL body; offline action error is not task success |
| Selected ACT weights driving Isaac | **0/2** | One TRAIN + one selection VAL scene; both stopped before contact |
| Independent-body benchmark | **Not reported** | A protocol is published; no generalization score is inferred |
| Astra + local skills | **Interface prototype** | Dry-run request and local validation code; no live API or Isaac result |

These rows are different diagnostic cohorts, **not a controlled leaderboard**. [Original JSON evidence and media checksums](docs/data/assets_manifest.json) are included. Videos are actual simulation recordings, not real patients or generated motion. Evidence dates are October 28–29; publication date is November 5.

```sh
# Inspect results and verify all released summary/media hashes; no GPU needed.
python -m demo.benchmark --verify-assets --output /tmp/ausc-results.json
# Test the Astra request interface without an API call or robot motion.
python -m demo.astra_policy --observation examples/astra_observation.json --output /tmp/astra-request.json
```

The [portable official-ACT training entry point](demo/train_act.py) uses state17/history2, H20/E10, identity-disjoint data, TRAIN-only normalization and full-validation selection. Install NumPy for CPU interface checks. Training also requires the pinned LeRobot/PyTorch environment and your qualified exported arrays. Licensed body assets, original raw arrays, checkpoints and the complete original native environment are not bundled; [reproduction boundaries](docs/TRAINING.md) are explicit.

In that historical release, Astra was proposed as a supervisor above local skills. It consumes RGB (when supplied), depth-derived target geometry, joints and Hall voltage; it cannot change the local contact controller's thresholds. The [integration note](docs/ASTRA.md) separates this prototype from future direct-action and actual simulator evaluations.


</details>

---

[![tests](https://github.com/WilliamQiuzy/robotic-auscultation/actions/workflows/tests.yml/badge.svg)](https://github.com/WilliamQiuzy/robotic-auscultation/actions/workflows/tests.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Status: work in progress](https://img.shields.io/badge/status-work%20in%20progress-orange)

This research project at the Rajpurkar Lab, Harvard University, studies posterior lung auscultation. Its longer-term goal is to locate ten listening points, control contact and assess recording quality. Perception, audio and control experiments are evaluated separately.

## Approach

Existing robotic auscultation systems reduce the task to "locate a 3D point, then move the stethoscope
there", with the point coming from an anatomical atlas, a registered body mesh or a network. Clinicians
work differently: they listen while they move, compare left and right, and adjust pressure until the
sound is clear. This project treats auscultation as a sensorimotor task with sound in the loop:

1. **Perception** turns camera frames into the ten auscultation points and keeps them locked to the
   same anatomy while the patient breathes and shifts.
2. **An arm-control policy** approaches, makes contact, holds a target force and records.
3. **A recording-quality model** decides whether the clip is usable, which tells the policy whether to
   stay or search the neighbourhood.

## What is in place

| Component | What it does | Code |
|---|---|---|
| Point detection and tracking | DINOv2 ViT-B with LoRA and a 10-landmark head that reads a depth-derived surface-normal map, so clothing colour and texture never enter the input. A model-based tracker fits one similarity pose to all ten points each frame (weighted Umeyama with IRLS outlier rejection) and flags, per point, whether it was actually observed. Held-out real frames: PCK@5 = 98%; per-frame jitter cut from 2.8 mm to 1.0 mm at about 33 ms lag. | [`auscultation/ausc/perception`](auscultation/ausc/perception/tracking) |
| Recording-quality model | AST embeddings with a gradient-boosted head flag unusable lung-sound clips. On SPRSound (4,960 clips, 382 patients) it reaches AUC 0.94 on a patient-grouped split, against 0.86 for WavLM. Training with hum and noise augmentation keeps AUC at 0.96 or higher under those corruptions. | [`auscultation/ausc/audio`](auscultation/ausc/audio), [results](auscultation/docs/sprsound_quality_loop_RESULTS.md) |
| Force-sensing end effector | Parametric CadQuery models of a passive spring mount around a Thinklabs One digital stethoscope. A coaxial magnet and an SS49E Hall sensor measure spring compression, read by an Arduino. | [`auscultation/mechanical_sensor`](auscultation/mechanical_sensor) |
| Real-arm data collection | Leader-follower teleoperation of an OpenArm at 1 kHz over CAN, a C++ telemetry publisher on a preallocated lock-free ring patched into `openarm_can`, hand-eye calibration, and a force-limited safety state machine. | [`auscultation/openarm_bridge`](auscultation/openarm_bridge), [`auscultation/scripts`](auscultation/scripts) |
| Simulation and expert | NVIDIA Isaac Sim digital twin (5.1 development; released qualification uses native 6.0) of the seated-patient task: the OpenArm with its gripper replaced by a stethoscope on a preloaded prismatic spring joint, clearance, joint-limit and contact-force gates, and an analytic expert (collision-checked motion planning with Ruckig trajectories, plus force feedback) that labels demonstrations for imitation learning. | [`sim/ausc_policy`](sim/ausc_policy), [`configs/ausc_policy`](configs/ausc_policy) |

Earlier policy experiments (π0.5 fine-tuning, ACT and other baselines) live in the versioned
`sim/auscultation_*` directories. They are kept read-only because the current code imports parts of
them and their results are referenced by content digest.

## Recording-quality results

<p align="center">
  <img src="auscultation/docs/figures/fig_generalization.png" width="49%"
       alt="Patient-grouped versus random cross-validation AUC for four audio encoders">
  <img src="auscultation/docs/figures/fig_robustness.png" width="49%"
       alt="AUC under 60 Hz hum and added noise, with and without augmentation">
</p>

Random cross-validation inflates AUC because clips from the same patient land in both train and test.
On a patient-grouped split, AST generalizes best (0.94, leakage gap 0.05). Models trained on clean audio
collapse under 60 Hz hum and noise; augmenting with the corruptions expected at the bedside restores them.

## Repository layout

```
auscultation/
  ausc/               perception, audio, datasets and training (Python package)
  mechanical_sensor/  end-effector CAD, Hall-sensor firmware, contact simulations
  openarm_bridge/     C++ telemetry patches and test harnesses for the OpenArm CAN stack
  scripts/            data collection, deployment to the robot PC, audio studies
  docs/               design notes and experiment write-ups
sim/
  ausc_policy/        current simulation, expert and policy code
  auscultation_*/     earlier iterations, kept read-only
configs/ausc_policy/  experiment configurations
reports/ausc_policy/  experiment reports
demo/
  contact/            MuJoCo contact study, RobotCam, rendering and interactive viewer
  agent.py            entry point for the local GPT-6.3 replay
docs/                 browser player, rendered assets and reproduction guides
demo_tests/           public asset checks and agent interface tests
tests/                policy, simulation and contact geometry tests
```

## Running the tests

The simulation, expert, policy, point-tracking and robot-safety tests run on CPU with no robot, camera
or GPU:

```sh
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-ci.txt
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu

python -m unittest discover -s demo_tests      # released traces, media and agent interfaces
python -m pytest tests                         # simulation, expert and policy logic
cd auscultation && python -m pytest ausc/perception/tracking/tests ausc/perception/robot/tests
```

CI skips the few test files that need simulator assets kept out of git;
[the workflow](.github/workflows/tests.yml) lists them.
Isaac Sim runs need Linux, a compatible NVIDIA GPU and the simulator version matching the experiment. The new portable demo interfaces do not require Isaac for CPU checks.

## What is not included

- No real-person images, real-patient audio/data or model weights. The demo includes rendered Isaac Sim and MuJoCo studies, synthesized sound and numerical summaries. Original subject meshes, textures and raw depth passes stay outside Git.
- Datasets (HuMMan, SMPL body models, SPRSound and others) must be obtained from their owners under
  their own licences; the scripts expect them under `auscultation/data/`.
- Server and lab-network configuration.

## Acknowledgements

The seated contact study uses the [3DPEOPLE](https://3dpeople.com/en/free-3dpeople/) 30017 Vivian model. See the [asset sources and terms](docs/CONTACT.md#external-assets) before reproducing the renders.

The OpenArm robot description and CAN stack are by Enactic, Inc. (Apache License 2.0); the patches in
`auscultation/openarm_bridge` apply to `openarm_can` 1.2.2. The project also builds on DINOv2, the Audio
Spectrogram Transformer, LeRobot, openpi, cuRobo and Ruckig, and uses the SPRSound and HuMMan datasets.

## Author

Ziyue (William) Qiu, Harvard University

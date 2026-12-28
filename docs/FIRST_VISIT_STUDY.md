# Visual calibration on the first approach

[Inspect the camera crops and commands](https://williamqiuzy.github.io/robotic-auscultation/first-visit.html) · [Frozen protocol](FIRST_VISIT_PROTOCOL.md) · [Controller](../demo/first_visit/control.py) · [All replay results](data/first-visit/replay.json) · [Confirmation](data/first-visit/confirmation.json) · [Guarded follow-up](data/first-visit/followup.json)

**The guarded controller reduced first-touch timing error on 80 held-out simulated approaches without a calibration touch.** Under stable bias, timing MAE fell from 152.26 ms with spring feedback and 51.95 ms with a stored map to 24.21 ms. During a target-only ramp, the corresponding values were 152.26, 156.64 and 25.60 ms. Complete loss of the rim produced a tie with spring. An earlier design failed a force criterion. Both rounds are preserved below.

**What changed.** The new controller needs zero prior target touches. It adds a calibrated, steerable line projector and reads a synchronized intensity crop from the existing camera viewpoint. The historical controls get an earlier independent spring visit, free of charge in their reported timing. This is a comparison of sensing systems with different costs. The projector, its brightness images, encoder noise and contact are simulated. Only the underlying time-of-flight (ToF) error fields come from physical cameras. A physical projector and robot have not been tested here.

## Why another optical measurement?

At a fixed pixel, an unknown range and additive target bias enter a depth measurement as a sum. A change of true range can be indistinguishable from a change in bias. The [previous study](OCCLUSION_STUDY.md) used an earlier touch to estimate the target-minus-probe error. Its estimate failed when only the target changed. The present method gets an independent metric constraint by intersecting a camera ray with a known light plane. The moving probe checks the plane calibration before reaching the surface.

Line triangulation is established technology. See [Research on 3D measurement model by line structure light vision](https://link.springer.com/article/10.1186/s13640-018-0330-6). Our experiment concerns the timing of the three observations, their interaction with the moving probe, and the effect on closed-loop contact. No priority claim is made.

## What the observer sees

The [instrument](../demo/first_visit/sensor.py) casts independent MuJoCo rays against the simulated heightfield and housing. It checks the light path against the front disk and cylinder. It renders a noisy ambient-subtracted 8-bit crop with a finite stripe width, varying column gain, random blank columns and bright outliers. The camera uses 37 rows and every other column across a 54-pixel span. The controller gets the crop, the original 121 ToF depths, eight measured encoders and the exposure index, 80 ms after capture at 25 Hz. No seed, simulated hit identity, injected offset, reference depth, historical contact or future frame is an input. The spring loop remains at 1 kHz.

1. **Measure the target at 0.00–0.48 s.** Thirteen interleaved stripe heights separate spatial tilt from time. For each column, estimate the intensity centroid near a supported peak. Intersect its camera ray with the projected light plane. Fit a quadratic surface plus linear and quadratic time terms. Center the time terms on the first nine depth frames. Missing support, poor conditioning or large residuals prevent lock.
2. **Check the projector at 1.24–1.52 s.** Aim at the rear cap along the nominal approach. Use the observed joint positions and known 45 mm face offset to intersect image rays with the cap, away from its edges. The median angular residual from at least four valid exposures corrects the earlier scan. Recompute the surface only after these measurements arrive. No command depends on images that have yet to arrive.
3. **Track the rim from 1.56 s.** The probe hides the center. Compare displacement of visible ToF returns with displacement from a stripe nominally 26 mm above center. Reject estimated intersections hidden behind the measured housing. A sustained difference triggers a bias update from the last three paired measurements. After a change, prefer the stripe when available and apply the estimated common correction to ToF motion during gaps. Unseen changes during a long gap remain ambiguous.
4. **Guide contact from 1.88 s delivery.** Estimate the nearest part of the fitted surface within the 26 mm radius disk. Add a 0.45 mm residual trim selected on development cases and motion extrapolated 214 ms ahead. The original slew limit, damping, force feedback and handoff stay in place. With insufficient initial optical support, the visual contribution stays at zero.

The estimated per-ray ToF offset is the initial axial return minus the fitted surface intersection. In the motion calculation the fixed offset and fitted reference sum back to the initial return. The **absolute** contact estimate comes from the triangulated shape. The **relative** motion uses depth differences corrected for slope and the independent rim measurement. A constant bias present from the start cancels in differencing. The dynamic estimate concerns a common change across the target, not arbitrary per-pixel drift.

## Earlier cases

First-touch MAE is the mean absolute timing error from 2.650 s, in milliseconds. Lower is better. Each row has 80 paired trials. The last two rows reuse the new-region trajectories.

| Evaluation | Spring | Stored map | Paired probe | First visit | Wins vs map |
|---|---:|---:|---:|---:|---:|
| Original development set | 150.46 | 41.69 | 43.59 | 22.28 | 55 / 80 |
| Different motion | 170.79 | 36.95 | 39.98 | 17.88 | 56 / 80 |
| Different region | 158.01 | 45.84 | 45.23 | 18.73 | 62 / 80 |
| Shared camera drift | 158.01 | 166.44 | 45.23 | 18.73 | 80 / 80 |
| Target alone changes by ±4 mm | 158.01 | 166.24 | 165.55 | 18.73 | 80 / 80 |

On the original sites, waveform MAE was 0.0362 N with spring, 0.0298 N with the stored map and 0.0281 N with the first-visit method. Their 95th percentiles of peak axial force were all about 4.11 N. All three had one millisecond of total hold interruption. All 80 visual commands changed by at least 0.1 mm before contact. Disabling the projector reproduced spring outcomes in all 80 cases.

## First confirmation

Eighty unused patches and new motion seeds were reserved before running these tests. S4 and S5 each contribute eight scene indices with five sites per scene. Conditions reuse the same trajectories. First-touch MAE in ms is pooled here for readability. Decisions use [separate source-level tests](FIRST_VISIT_PROTOCOL.md).

| Target bias | Spring | Stored map | Paired probe | Live | Wins vs spring | Wins vs map |
|---|---:|---:|---:|---:|---:|---:|
| Stable | 134.04 | 44.73 | 46.03 | 22.93 | 74 | 63 |
| ±4 mm before visit | 134.04 | 162.48 | 163.15 | 22.93 | 74 | 80 |
| ±4 mm during scan | 134.04 | 161.41 | 160.61 | 23.80 | 75 | 80 |
| ±2 to 6 mm during approach | 134.04 | 161.94 | 161.36 | 24.29 | 75 | 80 |

**The first confirmation failed the full decision rule.** All 16 primary timing comparisons passed. The largest violation was the stable S4 peak p95, 4.384 N versus 4.170 N with the map, a 0.214 N increase against a 0.15 N margin. The spring value was 4.375 N. On seed 911013, the live peak occurred at 3.945 s following a brief drop in contact force, well past the 3.050 s handoff. A few transient contacts can move this percentile. This is a reason to retain peak and interruption checks alongside averages.

### What contributed to the improvement?

- The old first-visit depth-only fit scored 133.46 ms in stable conditions and 150.58 ms during the ramp. Adding only the optical surface scan and cap reference, with ToF motion, gave 24.76 and 164.00 ms. Stripe motion alone after the scan gave 32.01 ms in both cases. Combining the streams reduced ramp MAE to 24.29 ms. The late optical reference matters when target bias changes.
- All 80 ramp cases triggered a bias update, compared with zero stable cases. At the last delivery before 2.3 s the average absolute change error was 0.18 mm on S4 and 0.15 mm on S5. At a larger mounting error, updating the angle improved timing from 56.11 to 22.75 ms. The S4 peak check also failed in that stress test.
- A late step at 2.16–2.20 s triggered updates in 72 of 80 cases. Timing MAE rose to 37.04 ms with p95 of 147.2 ms. Complete loss of the rim during drift was worse at 162.78 ms versus 134.04 ms for spring and 160.96 ms for the map. These stress tests fall outside the primary family.

## Guarded follow-up

[Guarded control](../demo/first_visit/guard.py) needs three valid rim observations in the last five frames to accept an update. When the rim has never been observed, the default setpoint is zero. After a valid update it retains the last supported setpoint during optical gaps. At the first slide compression above 0.15 mm the visual contribution freezes and the same spring loop continues. This handoff only affects commands after compression. It cannot account for earlier first-touch timing gains.

### Recheck of known failures

In the [exploratory rerun](data/first-visit/recheck.json) on the same 80 sites, stable timing MAE was 25.11 ms. S4 peak p95 declined to 4.170 N. Ramp error was 26.13 ms and outage error fell from 162.78 to the spring value of 134.04 ms. A discarded variant reset the visual target to zero on each loss of support. It degraded stable timing to 44.18 ms as corrections were undone near contact. The final guard preserves the last supported target. On the large mounting perturbation the guard still failed both contact comparisons on S5 with a 4.344 N peak p95. The repeat uses known sites and cannot validate generalization.

### Independent schedule after the revision

The [second schedule](FIRST_VISIT_PROTOCOL.md#follow-up-after-the-first-confirmation) excluded every preceding site and used new motion and noise seeds. Eighty trajectories were each run under all five conditions. The four primary comparisons below share these 80 trajectories. Timing errors are in ms. P95 and worst refer to the guarded controller.

| Condition | Spring | Stored map | Paired probe | Guarded | P95 | Worst | Wins vs spring | Wins vs map |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stable | 152.26 | 51.95 | 49.83 | **24.21** | 67.05 | 96 | 76 | 66 |
| Before visit | 152.26 | 165.34 | 164.46 | **24.21** | 67.05 | 96 | 76 | 80 |
| During scan | 152.26 | 162.25 | 164.08 | **25.54** | 61.30 | 98 | 75 | 80 |
| During approach | 152.26 | 156.64 | 158.25 | **25.60** | 60.35 | 102 | 75 | 78 |
| Rim absent throughout tracking | 152.26 | 156.19 | 157.91 | 152.26 | 329.30 | 385 | 0 | 44 |

**All follow-up criteria passed.** In each primary condition every approach received a visual correction of at least 0.1 mm before contact. All first estimates arrived at 1.88 s. Within each source the mean improved at all eight scene indices against both baselines. All 16 contrasts passed the 20% reduction and interval rules. The smallest lower bound was 13.26 ms against the map on stable S4. The bootstrap resamples eight scene indices per source, with a two-sided 99.6875% percentile interval per contrast. With so few clusters, these are checks of consistency in the replay population. They give little information about a different sensor.

| Primary condition | S4 guarded | S5 guarded | S4 gain over map, interval | S5 gain over map, interval |
|---|---:|---:|---:|---:|
| Stable | 26.18 | 22.25 | 13.26 to 37.38 | 15.31 to 37.78 |
| Before visit | 26.18 | 22.25 | 121.13 to 153.51 | 122.05 to 176.94 |
| During scan | 24.78 | 26.30 | 113.94 to 149.03 | 117.48 to 162.00 |
| During approach | 25.28 | 25.93 | 112.25 to 144.28 | 103.17 to 163.10 |

During the ramp, the detector flagged 80 of 80 trajectories. On stable trajectories it also flagged two of 80 at some point during tracking. These counts include estimates after compression. At the last delivery before 2.3 s, mean absolute error in the estimated change was 0.156 mm on S4 and 0.126 mm on S5. A bias that is constant throughout a visit needs no change detection. The identical stable and before-visit timing is expected because a constant target shift cancels in the depth difference.

Waveform MAE on the ramp was 0.03794 N for spring, 0.04045 N for the stored map and 0.02880 N for the guard. All three had peak p95 of 4.520 N and 61 ms of total hold interruption. Seven guarded holds were interrupted, the longest for 18 ms. No first contacts were missed. These data do not establish elimination of force spikes.

When all rim images were absent, all 80 guarded approaches applied zero visual correction and matched spring on timing, waveform MAE, axial peak and loss time. This is a fallback criterion only. Losing observations after the last reliable estimate can still leave a stale command, especially if the target changes behind the probe.

During simultaneous rollouts on a local arm64 machine, 3,000 **guarded estimator updates** on two replay streams took 0.31 ms median, 0.83 ms p95 and 11.88 ms maximum. No sample reached the 40 ms camera period. These timings include image analysis and exclude image acquisition, data transport, simulation, actuation and the 1 kHz loop. The benchmark reuses packets for timing only. It provides no end-to-end deadline guarantee.

## Reproduce

From the repository root, use CPython 3.11 and a new output directory. No robot, GPU, external inference service or private recording is required. The shared fetcher also verifies an earlier stage archive unused in this study.

```sh
python3.11 -m venv .venv-first
. .venv-first/bin/activate
python3 -m pip install -r demo/contact/requirements-experiment.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
archives="$HOME/auscultation-tof"
python3 -m demo.transfer.fetch "$archives"
out=runs/first-visit
python3 -m demo.first_visit.experiment replay "$out/replay.json" --archives "$archives" --workers 7
python3 -m demo.first_visit.experiment confirmation "$out/confirmation.json" --archives "$archives" --workers 7
python3 -m demo.first_visit.trace "$out/trace.json" --confirmation "$out/confirmation.json" --archives "$archives"
python3 -m demo.first_visit.experiment followup "$out/followup.json" --archives "$archives" --workers 7
python3 -m demo.first_visit.trace "$out/guarded-trace.json" --confirmation "$out/followup.json" --archives "$archives"
python3 -m demo.first_visit.recheck "$out/recheck.json" --archives "$archives" --workers 7
python3 -m demo.first_visit.timing --archives "$archives" --repeats 20
```

For a faster audit of the archived results, use the same environment without the downloads.

```sh
d=docs/data/first-visit
python3 -m demo.first_visit.experiment replay "$d/replay.json" --verify
python3 -m demo.first_visit.experiment confirmation "$d/confirmation.json" --verify
python3 -m demo.first_visit.experiment followup "$d/followup.json" --verify
python3 -m unittest discover -s demo_tests -p test_first_visit_research.py
python3 -m http.server 8000 --directory docs --bind 127.0.0.1
```

Open the [local viewer](http://127.0.0.1:8000/first-visit.html). The [independent audit](../demo_tests/test_first_visit_research.py) uses the standard library and NumPy. The [causality and geometry tests](../tests/test_first_visit.py) additionally use pytest.

## Scope and data

The [S3 and S5 archives](https://lttm.dei.unipd.it/paper_data/MPI_DA_CNN/) are from Agresti et al., CVPR 2019. [S4](https://lttm.dei.unipd.it/paper_data/MPI_CNN/) is from Agresti and Zanuttigh, ECCV Workshops 2018. The simulator maps measured 60 MHz range residuals from different captures onto the target and probe. The captures have no synchronized physical probe or projected stripe. A different image region is still from the same camera.

The optical model assumes a known cap attached to the slide, visible to camera and projector. It omits cable and arm shadows, real fabric scattering, camera-projector interference, rotating anatomy and nonrigid shape change during the scan. Physical validation would need independent range measurements, synchronization checks, measured optical visibility and separate assessment of contact safety. These simulation results establish no clinical or hardware performance.

# One pixel, two surfaces

[Explore all 80 approaches](https://williamqiuzy.github.io/robotic-auscultation/occlusion-study.html) · [Protocol and acceptance criteria](OCCLUSION_PROTOCOL.md) · [Estimator](../demo/occlusion/observer.py) · [Trial records](data/occlusion/results.json) · [Frame records](data/occlusion/trace.json)

**One previous spring touch at each site** made it possible to estimate the difference between the apparent depth errors of the target and the passing probe. On the original 80 approaches, the controller changed its command before contact in every case. Mean absolute first-touch error fell from 150.46 to 43.59 ms. The [previous controller](TRANSFER_STUDY.md) had rejected all 80 cases. A first visit without a calibration record remains difficult.

The camera errors come from public recordings. The robot motion, occlusion, spring deflection and contact are simulated. There is no recording here of a physical probe crossing a target. The measured difference includes geometry, reflectance, multipath and reference errors. The archives do not isolate material identity or establish that the same difference will persist between physical visits.

## What reached the controller

The [observation path](../demo/occlusion/trials.py) delivers an 11 × 11 optical depth array and eight encoder readings at 25 Hz with 80 ms latency. It knows the camera geometry and nominal housing. The simulator uses measured 60 MHz depth minus reference depth, converted from radial to optical units. It assigns [S3](https://lttm.dei.unipd.it/paper_data/MPI_DA_CNN/) errors to probe hits and [S4](https://lttm.dei.unipd.it/paper_data/MPI_CNN/) or [S5](https://lttm.dei.unipd.it/paper_data/MPI_DA_CNN/) errors to surface hits. This pairing is artificial. The controller never receives the image index, reference depth, hit labels, random seed, injected errors or future observations. The scorer reads simulated hits after the run.

1. **Separate the surfaces.** Project each valid depth onto the approach axis. Average the first nine frames per ray, requiring three valid, unobscured samples. Exclude a conservative 35 mm radius housing from the surface estimate. Inside the predicted housing, use the cap and side intersections to fit a free depth offset per ray and a shared radius correction. At least four rays must sample both faces twice. This avoids the old 14 mm absolute residual cutoff that discarded large but consistent biases.
2. **Record an independent touch.** In a separate spring-only approach, detect two consecutive slide readings above 0.25 mm after 2 s. Use the first of the two and its kinematic position p. For ray i, store target error Eᵢ = initial axial reading + visible surface displacement − p, then Dᵢ = Eᵢ − measured probe error. Static pose, surface shape, motion, encoder errors and noise are resampled. The housing and error patterns are shared across visits unless perturbed below.
3. **Compare like rays.** During the evaluated approach, subtract the newly observed probe error and stored Dᵢ from each initial target reading. Take the median over the footprint. Require at least eight pairs and three probe samples per ray. Begin at 1.72 s exposure and freeze the anchor at 2.08 s, delivered at 2.16 s. Add a 0.4 mm trim chosen on the original 80, plus a 160 ms motion prediction from the last nine frames of visible displacement. Only the motion estimate changes after the freeze. The spring controller and command limits stay unchanged. Without a usable prior the matched method falls back to spring.

A constant shift of the target and an opposite change in target bias produce the same pre-contact depth. Probe geometry alone cannot distinguish them. An extra calibration approach is a real cost in the design. All 160 independent calibration visits supplied records. Their own timing MAE was 153.34 ms, with one 2 ms hold interruption. The evaluation below concerns the following approach.

## Results against spring

First touch is the first normal force above 0.05 N. We measure absolute error from 2.650 s and assign 7,350 ms to a missed touch. Each row has 40 paired approaches, five sites per scene index. Intervals give the improvement in ms. Positive values favor the calibrated controller.

| Evaluation | Source | Spring (ms) | Matched (ms) | Lower error | 99.17% paired interval (ms) |
|---|---|---:|---:|---:|---:|
| Original | S4 | 157.90 | 40.25 | 37/40 | 68.65 to 172.40 |
| Original | S5 | 143.03 | 46.93 | 35/40 | 61.50 to 132.98 |
| New trajectory | S4 | 177.05 | 34.58 | 37/40 | 111.25 to 178.70 |
| New trajectory | S5 | 164.53 | 45.38 | 34/40 | 99.35 to 134.35 |
| New region and motion | S4 | 168.40 | 45.15 | 37/40 | 96.65 to 152.57 |
| New region and motion | S5 | 147.63 | 45.30 | 32/40 | 76.62 to 128.95 |

The [schedule](../demo/occlusion/schedule.py) keeps the original 80 as development cases. The next 80 use new trajectories at the same sites. The last 80 use disjoint patches and a shifted motion model. These tests reuse the same cameras and scene indices. The main bundle has 160 calibration visits and 1,920 controller runs across 240 evaluation trajectories including disturbances and ablations. Every original spring result was checked against the [earlier evidence](data/transfer/support.json).

We resampled eight complete scene indices 30,000 times with seed 7013 and used a six-comparison correction per family. There are only eight clusters per source. The intervals describe this replay design. Each of the six rows improved all eight scene means and passed the [frozen timing, geometry, force and contact criteria](OCCLUSION_PROTOCOL.md). All 240 matched runs froze before contact and moved the command by at least 0.1 mm before contact.

**Pixel audit on the original 80.** At freeze, 36 to 41 of 45 footprint rays contributed per trial, with a median of 38. Across exposures through freeze, the estimator accepted 63,034 of 92,290 simulated probe hits (68.3% recall, including lost returns in the denominator). All accepted probe samples and all 359,539 retained target samples had the expected first-hit class. Conservative masks discard uncertain edges. On eligible rays, mean absolute target-minus-probe bias and the error remaining after estimation were 32.66 and 1.25 mm for S4, and 28.27 and 1.36 mm for S5. The final target error averaged 1.26 and 1.37 mm respectively. The high precision relies on the simulated geometry.

**Contact audit.** On the original 80, waveform MAE fell from 0.0362 to 0.0300 N. The 95th percentile of axial peaks changed from 4.111 to 4.112 N. Neither policy missed contact in any main cohort. Total hold interruption was identical for both policies, with 1 ms on the original, 3 ms on the repeat and 21 ms on the new sites. These are engineering checks in simulation.

## Which observations matter?

| Original 80, same timing metric | MAE (ms) |
|---|---:|
| Spring | 150.46 |
| First visit, half of relative displacement | 141.40 |
| First visit, sinusoidal motion fit | 141.28 |
| Reuse only the previous contact position | 195.54 |
| Current probe without the target-minus-probe correction | 274.90 |
| Corrected anchor without motion updates | 137.11 |
| Reverse the order of stored ray differences | 85.20 |
| Stored target map and current visible motion | 41.69 |
| Matched rays and current visible motion | 43.59 |

The **stored map** control is essential. It reached 36.95 ms on new trajectories and 45.84 ms on new regions, compared with 39.98 and 45.23 ms for live matching. With stationary errors, measuring the probe again showed no consistent advantage. On S5 repeats the stored map was better, with a paired gain for live matching of −11.00 to −0.85 ms.

- **Shared drift.** Change both materials by the same signed 4 mm optical offset and a shared per-pixel perturbation with 1 mm standard deviation. The stored map reached 166.44 ms and live matching 45.23 ms. Their paired improvements were 102.58 to 134.70 ms on S4 and 105.27 to 138.55 ms on S5. Subtraction cancels the common term by construction.
- **Target changes alone.** Change only the target by ±4 mm. Matched timing deteriorated to 165.55 ms against 158.01 ms for spring, winning 35/80 with three commands near the limit. The assumed differential no longer holds. Matching the correct ray does not detect this failure.

Both perturbations reuse the new trajectories. A uniform change specific to the target still needs an independent reference or a new touch.

## What if the calibration map moves?

[Displacement trials](data/occlusion/registration.json) · [Registration trials](data/occlusion/alignment.json) · [Translation search](../demo/occlusion/alignment.py)

Moving the earlier target error pattern by one or three grid pixels raised the original timing error to 80.29 or 103.59 ms. At three pixels both intervals against spring crossed zero. We developed registration on the original patterns, then fixed the rule before the diagonal challenge. Compare horizontal and vertical radial depth differences over 49 translations up to three pixels. Require at least 80 overlapping edges, median discrepancy at most 4 mm and a runner-up cost above 1.5 times the winner. Withhold correction on ambiguity. Shift only the prior target map, discard uncovered borders and keep probe corrections in camera coordinates. This reduced the original one- and three-pixel errors to 46.60 and 60.74 ms and left the unshifted result unchanged.

The additional 80 trajectories use the new sites, a two-pixel displacement on both axes, shared drift as above and 2 mm standard-deviation independent target noise per pixel. All 80 translations were recovered and all 80 commands changed before touch. The same underlying image pattern is present in both visits.

| Source | Spring (ms) | Fixed rays (ms) | Registered (ms) | Gain over spring (ms) | Gain over fixed rays (ms) |
|---|---:|---:|---:|---:|---:|
| S4 | 146.68 | 105.38 | 68.95 | 31.65 to 126.92 | 6.52 to 61.90 |
| S5 | 151.50 | 87.63 | 69.78 | 43.92 to 118.15 | −17.18 to 58.30 |

**The additional challenge failed one of ten checks.** Both sources improved against spring and met force and contact limits. On S5 the incremental gain over fixed rays was uncertain. Exact recovery of a synthetic integer translation does not establish robustness to viewpoint changes, deformation or material changes. A physical test would require synchronized probe, target and encoder recordings, repeat visits and an independent distance reference.

## Reproduction

Use a fresh output directory and CPython 3.11. The fetch command verifies the shared archive set including an unused stage archive from the earlier study. The four files stay outside the repository. The replay uses CPU MuJoCo and needs no cloud service.

```sh
python3.11 -m venv .venv-occlusion
. .venv-occlusion/bin/activate
python3 -m pip install -r demo/contact/requirements-experiment.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
archives="$HOME/auscultation-tof"
python3 -m demo.transfer.fetch "$archives"
out=runs/occlusion
python3 -m demo.occlusion.experiment "$out/results.json" --archives "$archives" --workers 7
python3 -m demo.occlusion.trace "$out/trace.json" --archives "$archives" --workers 3
python3 -m demo.occlusion.registration "$out/registration.json" --results "$out/results.json" --archives "$archives" --workers 7
python3 -m demo.occlusion.alignment_experiment "$out" --archives "$archives" --workers 7
```

To audit the published results without downloading sensor data, use the same environment and run the following commands from the project root.

```sh
d=docs/data/occlusion
python3 -m demo.occlusion.experiment "$d/results.json" --verify
python3 -m demo.occlusion.registration "$d/registration.json" --results "$d/results.json" --verify
python3 -m demo.occlusion.alignment_experiment "$d" --verify
python3 -m unittest discover -s demo_tests -p test_occlusion_research.py
python3 -m http.server 8000 --directory docs --bind 127.0.0.1
```

Open the [local viewer](http://127.0.0.1:8000/occlusion-study.html). The [independent checks](../demo_tests/test_occlusion_research.py) recompute paired intervals and check trace consistency. The [estimator tests](../tests/test_occlusion.py) additionally require pytest.

## Camera data

- G. Agresti, H. Schaefer, P. Sartor and P. Zanuttigh. [Unsupervised Domain Adaptation for ToF Data Denoising with Adversarial Learning](https://lttm.dei.unipd.it/paper_data/MPI_DA_CNN/). CVPR 2019. S3 and S5.
- G. Agresti and P. Zanuttigh. [Deep Learning for Multi-Path Error Removal in ToF Sensors](https://lttm.dei.unipd.it/paper_data/MPI_CNN/). Geometry Meets Deep Learning, ECCV Workshops 2018. S4.

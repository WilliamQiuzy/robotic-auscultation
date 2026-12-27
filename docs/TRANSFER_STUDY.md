# How far does a depth correction travel?

[Interactive measurements](https://williamqiuzy.github.io/robotic-auscultation/transfer-study.html) · [Locked questions and criteria](TRANSFER_PROTOCOL.md) · [Previous probe experiment](PROBE_STUDY.md)

A fixed camera sees a surface before a moving probe covers it. The probe can serve as a reference with known shape. Should the controller subtract the entire probe error from the earlier surface reading?

**Distance matters even when the camera stays put.** On a translation stage, the best of four corrections at 80 MHz used measured range to index a calibration sweep. In a second dataset, multi-frequency matching across a reference bank more than halved scene-averaged range error. Feeding those improved readings into a simulated controller still gave poor contact timing. We tested two ways to respond to that failure.

The first two experiments use existing real sensor recordings. The rest simulate contact in MuJoCo. No new lab capture, physical robot operation, clinical assessment or on-device timing measurement is part of this study. The released controller and previous results remain available.

## Evidence and decisions

| Test | Development data | Evaluation unit | Decision |
|---|---|---|---|
| Relative displacement | 5 materials | 21 other materials | Passed |
| Radial range | S3, leave one scene out | 8 S5 scenes | Passed |
| Secondary range check | Same S3 bank | 8 S4 scenes | Inconclusive vs pixel median |
| Offline correction plus probe | Locked before replay | 8 S3/S5 pairs × 5 patches | Failed |
| Relative motion fallback | First replay | Same 8 pairs × 10 new patches, 80 new synthetic trajectories | Passed the engineering criteria |
| Two plausible anchors | Shared and differential offsets from motion study | 320 new trajectories | Failed |
| Regularized correction with support checks | Two-anchor study | 360 new trajectories | Passed all eight checks |

Git records the [questions](https://github.com/WilliamQiuzy/robotic-auscultation/commit/c47553a), [camera rules and initial replay](https://github.com/WilliamQiuzy/robotic-auscultation/commit/39b7eb9), [motion fallback](https://github.com/WilliamQiuzy/robotic-auscultation/commit/aa6e739) and [two-anchor rule](https://github.com/WilliamQiuzy/robotic-auscultation/commit/e917b62) before their respective evaluations. These local checkpoints are an iteration history. They provide no external preregistration.

Intervals below are paired percentile bootstrap intervals using 30,000 draws, seed 4261 and whole materials, scenes or simulated trajectories. For measured-error replay, a scene pair carries all its patches together. A positive difference means lower error with the candidate. Each primary family of up to three contrasts uses 98.33% intervals. Additional ablations and sensitivity results are descriptive. There is no adjustment across successive studies. Eight related scenes give limited information about performance on another device.

## 1 · Distance and material

The [Kinect stage archive](https://k-tanaka.me/projects/material-tof.html) contains 26 materials and 13 orientation IDs. For the primary analysis, compare a target against an aluminum sweep displaced 50 mm toward the camera. Both sweeps use a separate origin at the corresponding 900 mm target position. This removes constant mounting offsets. The endpoint is displacement error, so the result gives no absolute calibration guarantee.

For frequency f in MHz and phase in radians the range in mm is phase × 300000 / (4πf). The archive has 1,700 bins. We use its plotting scale of 0.4 mm per bin and label bin 120 as 600 mm. Use 10 mm steps from 650 through 1,150 mm, exclude the origin and require at least three readings for each five-bin median. The primary comparison includes 13,650 matched positions. Weight positions equally within a material, then weight materials equally.

Full and half transfer subtract the change in aluminum error over the matching displacement, multiplied by one or one half. The [lookup](../demo/transfer/stage.py) has more information available than a single probe reading. It sorts a full, separate aluminum calibration sweep by measured range, interpolates its error at both observed target endpoints, clamps at the ends and subtracts the difference. Nominal target positions are used for scoring and matching, never as lookup keys.

| 80 MHz separation | Raw | Full | Half | Lookup | Uncentered gap error |
|---|---:|---:|---:|---:|---:|
| 0 mm | 4.60 | 2.85 | 3.16 | 2.49 | 11.63 |
| **50 mm** | **4.60** | **4.83** | **4.05** | **2.49** | **13.78** |
| 100 mm | 4.51 | 6.63 | 5.22 | 2.44 | 14.68 |

All columns are mean absolute errors in mm. The final column includes mounting and thickness differences. The lookup itself does not use the gap. At 100 mm the nearest target position drops out for all methods because the shifted reference lacks coverage.

The primary lookup gain was 2.11 mm [1.61, 2.53] over raw, 2.34 [1.73, 2.84] over full and 1.56 [1.06, 2.00] over half. It improved on raw for 20 of 21 materials. Fabric went from 4.88 to 2.00 mm. Synthetic leather worsened by 0.22 mm. Across orientation IDs, lookup MAE ranged from 2.41 to 2.56 mm. Their physical angles are unavailable. At 16 MHz and a 50 mm gap, full transfer won, 4.55 versus 4.89 mm.

## 2 · Same pixel, different scene

The [Padua images](https://lttm.dei.unipd.it/paper_data/MPI_DA_CNN/) give radial time-of-flight (ToF) measurements at 20, 50 and 60 MHz with registered active stereo references. Raw below means the distributed 60 MHz depth, including any preprocessing by the authors. We score all positive, finite reference and readout pairs. Stereo registration and depth uncertainty remain in the errors.

The [estimator](../demo/transfer/estimate.py) needs known reference depths in S3. It fits no network. For each new pixel, form a vector from measured 60 MHz range, log amplitude and the 5 × 5 median contrasts of 20 and 50 MHz against 60 MHz. Divide these features by 100 mm, 0.4, 20 mm and 8 mm. For squared feature distance d², weight each valid observation at the same pixel by (1 + d²)⁻².

- Compute weighted mean reference error e and mean measured reference range r at that pixel.
- Pool all reference pixels and take the median error p of 24 approximate nearest neighbors in feature space.
- Compute t as the weighted mean query-minus-reference change in 20–60 MHz contrast, clipped to ±40 mm.
- Subtract 0.5 × (e + p + t) × clamp(range / r, 0, 1.5)² from the readout. Use p alone when the ray has no reference. Use the original measurement when query features are invalid.

The range scaling and contrast term are empirical. The predictor has no access to the test reference. S5 has 363,793 scored pixels, all with valid features and 363,519 with same-ray support. S4 has 386,346 with valid features and 376,261 with same-ray support. Each scene receives equal weight.

| Error in mm | S5 MAE | S4 MAE |
|---|---:|---:|
| Raw | 36.17 | 53.72 |
| Shared offset | 30.87 | 35.68 |
| Pixel median | 31.17 | 33.23 |
| Half pixel median | 24.99 | 38.26 |
| Nearest range on the ray | 28.85 | 43.71 |
| Weighted same pixel | 23.54 | 33.41 |
| Pooled neighbors | 19.09 | 40.27 |
| Combined without pooled term | 21.14 | 29.28 |
| Combined without contrast trend | 17.84 | 31.41 |
| Combined without range scaling | 18.49 | 32.03 |
| **Combined** | **17.54** | **30.67** |

On S5, all eight scenes improved against each primary baseline. Paired improvements were 18.63 mm [11.38, 27.01] over raw, 13.63 [8.76, 19.19] over pixel median and 11.31 [9.12, 13.33] over nearest range. The mean of scene-level 95th percentiles fell from 141.06 to 48.16 mm. On S4 the combined rule only beat the pixel median in three scenes, with interval [−7.22, 18.54] mm. Removing the pooled term gave a lower S4 mean.

### Angle and range diagnostics

Use [reference geometry](../demo/transfer/geometry.py) only after prediction. Fit an approximate focal length on S3 from plane residuals over 40 × 40 tiles, assuming square pixels and a centered principal point. The best grid value was 320 pixels. Estimate normals from neighboring 3D points, dropping boundaries, large depth discontinuities and invalid neighborhoods. Within each bin, include scenes with at least 200 valid pixels. The estimates vary with focal length, surface geometry and scene composition.

| S5 incidence estimate | Raw MAE | Combined MAE | Pixels at 320 px |
|---|---:|---:|---:|
| 0–25° | 17.0 | 14.0 | 177,961 |
| 25–45° | 25.4 | 16.3 | 54,771 |
| 45–65° | 38.9 | 32.0 | 14,891 |
| 65–90° | 109.1 | 26.1 | 25,608 |

For 45–65° the raw and combined MAEs are 54.8 and 30.9 mm at 256 px, then 31.9 and 30.5 mm at 384 px. These bins cannot isolate a causal effect of angle. S5 improved in every populated distance band. On S4 the 1.05–1.25 m band worsened from 33.47 to 42.86 mm.

## 3 · Does lower range error help contact?

Inject 11 × 11 patches of measured radial residuals from S5 as surface offsets and S3 as tool offsets, matched by scene index. Exclude that S3 image when constructing the correction bank. Select patches from the common validity mask without looking at error magnitude. Reindex residuals on the simulator grid and divide by each simulated ray length to convert radial mm to optical depth, with a further factor of 1/1000 for metres. The fields are additive and static. This deliberately breaks any requirement that the source scene geometry match the probe. The test measures sensitivity to error patterns. It cannot reproduce real optical paths or changing material properties.

Keep the existing 25 Hz camera, 80 ms delivery delay, spring feedback, damping compensation and 2.650 s target time. Count missing contact as 7,350 ms of error. Near-limit counts identify absolute visual corrections above 10.9 mm before the handoff at 3.050 s. Force MAE covers the tracking window defined in [trial.py](../demo/contact/trial.py).

| Initial 40 cases | Timing MAE, ms | Force MAE, N | Near limit |
|---|---:|---:|---:|
| Spring only | 171.53 | 0.0384 | 0 |
| Ideal depth field | 39.15 | 0.0324 | 0 |
| Released rim | 263.75 | 0.0521 | 9 |
| Probe pairing | 245.80 | 0.0482 | 10 |
| Offline correction | 244.58 | 0.0764 | 27 |
| Offline + probe | 235.20 | 0.0662 | 26 |

The [initial replay](../demo/transfer/replay.py) failed all three comparisons. Improvements for offline plus probe had intervals [−52.90, 110.88] ms against released, [−48.85, 71.58] against pairing and [−11.60, 31.03] against offline alone. Lower average depth error left substantial offsets relative to the controller’s 11 mm visual correction limit.

## 4 · Discarding absolute depth

At each rim pixel, subtract the mean of the first nine clear exposures from the current position along the approach axis. This cancels a fixed bias. Require three starting observations per ray and eight usable changes under 10 mm. Otherwise hold the prior estimate. Half of the median change is a simple estimate of current motion around nominal. For two exchangeable zero-mean positions, the linear regression coefficient of the current position on their difference is one half when the difference has nonzero variance. Averaged starting exposures and unknown mounting offsets make this a heuristic here.

The [guard](../demo/transfer/motion.py) uses absolute probe pairing only with six or more footprint matches, four or more crossing rays, at least 32 valid footprint samples, a corrected near decile within ±9 mm and a 10th-to-90th percentile spread at most 5 mm. It otherwise uses half motion. The original 40 cases became development data. The next 80 patches share no pixels with them, but come from the same eight image pairs.

| Timing MAE, ms | S5 errors, 80 | Shared bias, 40 | Different biases, 40 |
|---|---:|---:|---:|
| Spring only | 143.41 | 136.85 | 145.15 |
| Released rim | 227.39 | 93.75 | 89.63 |
| Probe pairing | 214.10 | 37.85 | 127.33 |
| Full motion | 150.46 | 156.08 | 148.95 |
| Half motion | 139.49 | 140.33 | 142.88 |
| Guarded | 139.49 | 36.75 | 136.55 |
| Accepted absolute at least once | 0/80 | 40/40 | 38/40 |

The guard **always fell back** on the measured-error patches. This ties half motion exactly. Compared with pairing, it gained 74.61 ms [33.19, 124.35]. Compared with offline plus probe it gained 130.56 ms [87.20, 174.66]. The spring comparison was inconclusive at 3.93 ms [−12.93, 21.14]. Force MAE was 0.0384 versus 0.0387 N for spring, and both axial peak p95s were 4.112 N. The engineering margins passed. One synthetic shared-bias case lost contact in every arm. Under different biases, the guard lost 9.23 ms to pairing [0.10, 24.48]. This failure motivated the next experiment.

## 5 · Two plausible anchors

The transfer fraction of a uniform error cannot be identified from a single tool return. Let the estimated errors be bᵢ and the common median be c. Retain the spatial pattern bᵢ − c. Estimate two near deciles by correcting the stored footprint with bᵢ and with bᵢ − c, respectively. The same per-pixel optical-to-axial projection applies at each endpoint. When both patches pass the guard, use the midpoint plus relative motion. Otherwise fall back to half motion. If the true common fraction lies in [0, 1], the positive projection factors make the decile monotone, so the midpoint minimizes worst-case distance to these bounds. Differential material errors can violate this assumption.

This differs from the earlier regularized baseline. That baseline halves the common error before taking a decile and has a special rule for nearly uniform fields. The two-anchor estimator must validate both endpoints separately and has no exception for uniform fields.

| Timing MAE, ms | Shared, 80 | ±3 mm, 80 | Variable, 80 | Uniform, 40 | S4, 40 |
|---|---:|---:|---:|---:|---:|
| Spring only | 157.75 | 153.89 | 162.90 | 147.78 | 137.50 |
| Probe pairing | 42.70 | 130.61 | 98.05 | 37.43 | 167.53 |
| Regularized | 49.84 | 80.50 | 66.30 | 37.73 | 173.30 |
| Guarded | 42.91 | 140.78 | 106.79 | 36.83 | 148.33 |
| Two anchors | 58.89 | 95.65 | 79.65 | 85.58 | 148.33 |

The [two-anchor experiment](data/transfer/split.json) **failed** the shared spatial and S4 margins by 1.19 and 0.83 ms respectively. It gained 45.13 ms [36.55, 53.85] over guarded with a fixed ±3 mm differential and 27.14 ms [14.16, 40.33] with a uniformly sampled differential between −5 and 5 mm. Regularized did better in both. With the same uniform ±3 mm offset on both surfaces, discarding half the offset was harmful. Both anchors passed at least once in 76, 77, 75, 39 and 0 cases in table order. In S4 every case fell back to half motion.

## 6 · Check observation support before acting

The final [controller](../demo/transfer/motion.py) reuses the earlier regularized estimate. With a nearly uniform field (median absolute deviation below 0.5 mm), use the common component only if its magnitude exceeds 0.6 mm. Otherwise, for spatially varying fields, retain the spatial component and half the common offset.

Apply that estimate only if six or more footprint matches and four or more crossing rays support the correction. At least 32 points must remain in the corrected footprint, the median must lie within ±11 mm of nominal and the decile spread must be at most 8 mm. If any check fails the visual target returns to zero through the usual filter. Spring feedback stays active. These thresholds come from this simulator and its travel budget. The controller receives no test group, injected error or contact reference.

The [last protocol checkpoint](https://github.com/WilliamQiuzy/robotic-auscultation/commit/146f8b1) fixed the criteria and new trajectory schedule. We removed the union of earlier regions from the S3, S4 and S5 grids at each camera index and reserved disjoint patches for the two new replays. The 360 trajectories comprise 280 synthetic offsets and 80 measured-error stress cases. S4 and S5 remain the same captures as before.

| First-touch MAE, ms | Spring | Paired | Regularized | Guarded | Two anchors | Supported | Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shared spatial | 167.15 | 41.41 | 46.54 | 45.41 | 51.01 | 46.53 | 80/80 |
| Fixed differential | 150.20 | 130.91 | 81.53 | 137.54 | 95.29 | 83.15 | 79/80 |
| Variable differential | 140.95 | 116.55 | 77.93 | 121.61 | 85.33 | 77.48 | 80/80 |
| Shared uniform | 139.70 | 34.28 | 33.90 | 33.70 | 79.50 | 33.15 | 40/40 |
| S4 errors | 157.90 | 225.65 | 221.58 | 144.38 | 144.38 | 157.90 | 0/40 |
| S5 errors | 143.03 | 210.38 | 215.00 | 139.40 | 139.40 | 143.03 | 0/40 |

**All eight engineering checks passed.** On the synthetic differential tests, the gain over the original guard was 54.39 ms [44.04, 65.80] for fixed offsets and 44.14 ms [30.65, 59.53] for variable offsets. The corresponding changes relative to regularized alone were −1.63 and +0.45 ms. Most of the synthetic improvement came from the existing regularization.

**The support check rejected all 80 measured-error cases.** It exactly matched spring feedback on them. Compared with applying regularization unconditionally, timing error fell by 63.68 ms [14.77, 113.68] on S4 and 71.98 ms [32.45, 108.48] on S5. The earlier relative-motion fallback had lower observed errors than spring on both replays. Its intervals against the final rule include zero. The result supports withholding unreliable corrections. It does not establish a benefit over spring feedback on real devices.

Every supported trial made first contact. Force dropped to 0.05 N or less during the hold in four trials, two fixed, one variable and one S4. One fixed-differential trial came near the visual limit. The checks bound mean errors and do not certify uninterrupted contact or safety.

[Camera pilot](data/transfer/pilot.json) · [Camera evaluation](data/transfer/evaluation.json) · [Initial replay](data/transfer/replay.json) · [Motion pilot](data/transfer/motion-pilot.json) · [Motion evaluation](data/transfer/motion.json) · [Two anchors](data/transfer/split.json) · [Final support test](data/transfer/support.json)

## Reproduce

The [seven bundles](data/transfer) contain derived numerical results. The project license does not cover the original recordings. Review the providers’ research-use terms before downloading. The [fetcher](../demo/transfer/fetch.py) checks SHA-256 against [the source list](../demo/transfer/sources.py). It reads from the authors’ servers and reuses verified archives. Keep the archives outside the repository.

Run from the repository root with CPython 3.11. The recorded environment used Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1 and MuJoCo 3.10.0 on Apple silicon. No API keys, training, renderer or GPU are needed. Use a fresh output folder for each rerun. Exact floating-point output may vary across systems.

```sh
python3.11 -m venv .venv-transfer
. .venv-transfer/bin/activate
python3 -m pip install -r demo/contact/requirements-experiment.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
archives="$HOME/auscultation-tof"
python3 -m demo.transfer.fetch "$archives"
python3 -m demo.transfer.experiment runs/pilot.json --pilot --archives "$archives"
python3 -m demo.transfer.experiment runs/evaluation.json --archives "$archives"
python3 -m demo.transfer.replay runs/replay.json --archives "$archives" --workers 4
python3 -m demo.transfer.motion_experiment runs/motion-pilot.json --pilot --archives "$archives" --workers 4
python3 -m demo.transfer.motion_experiment runs/motion.json --archives "$archives" --workers 4
python3 -m demo.transfer.split_experiment runs/split.json --archives "$archives" --workers 4
python3 -m demo.transfer.support_experiment runs/support.json --archives "$archives" --workers 4
```

For a faster audit, rebuild summaries from the stored per-material bins, scene metrics and trial records. This checks arithmetic and record coverage without reprocessing sensor data.

```sh
D=docs/data/transfer
python3 -m demo.transfer.experiment "$D/pilot.json" --verify
python3 -m demo.transfer.experiment "$D/evaluation.json" --verify
python3 -m demo.transfer.replay "$D/replay.json" --verify
python3 -m demo.transfer.motion_experiment "$D/motion-pilot.json" --verify
python3 -m demo.transfer.motion_experiment "$D/motion.json" --verify
python3 -m demo.transfer.split_experiment "$D/split.json" --verify
python3 -m demo.transfer.support_experiment "$D/support.json" --verify
python3 -m unittest discover -s demo_tests -p test_transfer_research.py
python3 -m http.server 8000 --directory docs --bind 127.0.0.1
```

Open the [local explorer](http://127.0.0.1:8000/transfer-study.html). The independent [evidence checks](../demo_tests/test_transfer_research.py) use NumPy and the standard library. [Signal and controller tests](../tests/test_transfer.py) additionally need pytest.

## Data and prior work

1. K. Tanaka, Y. Mukaigawa, T. Funatomi, H. Kubo, Y. Matsushita and Y. Yagi. [Material Classification using Frequency- and Depth-Dependent Time-of-Flight Distortion](https://k-tanaka.me/papers/CVPR2017_OpenAccess.pdf). CVPR 2017. [Stage recordings](https://k-tanaka.me/projects/material-tof.html).
2. G. Agresti, H. Schaefer, P. Sartor and P. Zanuttigh. [Unsupervised Domain Adaptation for ToF Data Denoising with Adversarial Learning](https://lttm.dei.unipd.it/paper_data/MPI_DA_CNN/). CVPR 2019. S3 and S5.
3. G. Agresti and P. Zanuttigh. [Deep Learning for Multi-Path Error Removal in ToF Sensors](https://lttm.dei.unipd.it/paper_data/MPI_CNN/). Geometry Meets Deep Learning, ECCV Workshops 2018. S4.

These results compare the implementations in this repository. We did not rerun the data providers’ networks. The possible contribution is the decision about what to transfer during occlusion, evaluated alongside its failure modes. Establishing priority would require a wider literature and patent review. A physical validation would need synchronized exposures of the actual probe and target at matched pixels, known poses and independent distance references.

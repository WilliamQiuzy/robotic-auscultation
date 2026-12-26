# Calibrating through probe occlusion

[Follow one pixel and inspect the trials](https://williamqiuzy.github.io/robotic-auscultation/probe-study.html) · [Protocol](PROBE_PROTOCOL.md) · [Estimator](../demo/contact/ray_calibration.py) · [Earlier rim study](CONTACT_RESEARCH.md)

Can a stethoscope correct a depth reading by passing in front of the camera? We study a single axial approach to a given site in simulation. A stationary pixel first sees a moving surface. Later it sees two parts of the moving probe. The difference between those two observations separates a small housing-radius error from a stationary pixel offset. This lets the controller revise the depth it saved **before** the surface disappeared.

**The main simulation met all of its prespecified criteria.** With spatial bias and an unknown housing radius, mean absolute timing error fell from **87.30 to 42.78 ms**. When the probe and surface had different return biases, it rose from **77.88 to 123.25 ms**. That reversal limits the claim to transferable offsets. The experiments measure simulated contact timing and force, with no hardware or clinical claim.

## What is different

Robot motion has been used for metric [monocular depth recovery](https://arxiv.org/abs/2409.19490) and [one-shot alignment](https://arxiv.org/abs/2506.17110). RGB-D [calibration](https://arxiv.org/abs/1701.05748), [online correction with SLAM](https://www.ais.uni-bonn.de/papers/IROS_2017_Quenzel.pdf) and [per-pixel plane calibration in code](https://github.com/KeckCAVES/Kinect/blob/master/README) all precede this experiment. The [robot body filter](https://github.com/ctu-vras/robot_body_filter/blob/master/README.md) uses robot geometry to remove self-returns. [Tsumura and colleagues](https://arxiv.org/abs/2201.05272) combined depth-based positioning and a spring-loaded stethoscope in robotic auscultation.

The candidate contribution here is narrower. Use two distinct radius sensitivities **on the same camera ray during the ordinary approach**, recover the housing deviation, then transfer the resulting residual backward to an earlier surface sample for closed-loop contact timing. We did not find this combination in the papers and repositories checked. This was a targeted search, with no priority or patent claim. The comparisons below are implementations for this study. They do not rank the cited systems.

## Estimator

1. Store an initial reference over nine accepted depth exposures. Keep the near decile of the nominal 26 mm disk as an axial anchor. Track relative motion by median displacement on a 30–40 mm annulus, as in the [released controller](../demo/contact/depth.py).
2. Transform each camera ray into the estimated tool frame using the synchronized seven joint positions and spring slide. Intersect with the nominal 32 mm radius cylinder. Exclude seams and grazing intersections. Depth is optical Z in metres. A ray has unit optical-Z component.
3. Use only accepted measurements to estimate the radius change and additive field. At each update recompute the stored near decile after bias removal, then add the original annular displacement. The rim's current-minus-reference difference already cancels static offsets on each pixel.

For pixel $i$, let $r_{it}$ denote observed optical depth minus nominal housing depth, $b_i$ the time-invariant additive bias, and $J_{it}$ the derivative of nominal depth with respect to radius. To first order,

$$
r_{it} = b_i + J_{it} \, \Delta R + \epsilon_{it}.
$$

The rear face has $J=0$. For a ray with transverse origin $o$ and direction $d$, set $a=d^T d$ and $c=d^T o$. The near cylinder intersection gives $J=-R/\sqrt{c^2-a(o^To-R^2)}$. The sign matters. A larger radius brings the wall closer. For rays with at least two observations on each surface,

$$
\widehat{\Delta R}=\operatorname{median}_i
\frac{\bar r_{i,\mathrm{side}}-\bar r_{i,\mathrm{rear}}}{\bar J_{i,\mathrm{side}}},
\qquad
\hat b_i=\operatorname{mean}_t (r_{it}-J_{it}\widehat{\Delta R}).
$$

Use at least four such crossing rays and clip the radius correction to ±2 mm. Before that point the nominal radius applies. Require three accepted tool returns for a pixel and six such pixels in the footprint before applying any correction. Fill unmatched pixels from the median of available estimates. Reject residuals of 14 mm or more. Subtract the pixel correction projected onto the approach axis from the saved reference. The estimator needs counts, residual sums and summed derivatives, with storage linear in the number of rays. It makes no dedicated calibration move and uses no learned weights.

**Observability limit.** When the housing adds a separate unknown offset $c$, its returns identify $b_i+c$. The side-to-rear difference still cancels the shared term, but the absolute surface correction is ambiguous. An unknown axial tool offset or a biased pose can have a similar effect. More views of the same biased housing alone cannot resolve this ambiguity in the additive model. The two materials must share the offset or have an independent transfer calibration.

## Experiment

The [initial plan](https://github.com/WilliamQiuzy/robotic-auscultation/commit/07e93b3) preceded the 24 pilot cases. The [implementation lock](https://github.com/WilliamQiuzy/robotic-auscultation/commit/a70e26e) preceded the 240 evaluation cases. Both are local Git milestones published with the results. There was no external registration. The primary population is **Joint**, with 40 cases. Each case reuses the same patch, motion, error field and random streams across 12 controllers. The simulation advances at 1 kHz for 10 s. First touch is the first summed contact normal force above 0.05 N. Score absolute timing error relative to 2.650 s, with a 7,350 ms penalty for a miss.

- Each 25 Hz exposure samples 121 first returns. Add independent 0.85 mm standard deviation noise, drop 10% of samples independently and delay delivery by 80 ms. Encoder noise has standard deviations of 0.1 mrad at each joint and 0.05 mm at the slide. The servo still has the released spring travel signal. Delayed depth and joint measurements are the calibration inputs.
- **Spatial** combines two random oriented waves, a shared offset and fixed pixel noise. **Joint** adds a signed 0.6–1.2 mm radius error to the optical model only. **Transfer** adds a further ±3 mm offset on tool returns. **Outage** withholds Joint exposures starting at 1.20 s until the 3.05 s handoff. **Clean** and **Uniform** use nominal geometry and zero or ±3 mm added bias. Groups use distinct scenes.
- All arms use the same damping reference and gains. Released uses rim tracking. Shared, affine and Gaussian kernel regressions fit the same radius-corrected observations. The Gaussian uses a 14 mm length scale and 0.1 ridge term. Fixed holds the radius nominal. Reversed assigns matched disk corrections in reverse index order. Ideal removes the injected field and return mismatch while retaining noise, missing data, delay and housing geometry. It is a privileged reference.
- Three exploratory alternatives kept from development subtract the common correction, shrink it by half with a low-scatter fallback, or extrapolate motion by four frame periods with a ±1.5 mm limit. They cannot replace the locked method. The measured results include every method.
- The [optical simulator](../demo/contact/probe_trials.py) queries a separate model with the same pose. Only noise injection and display annotations use geometry IDs. The estimator uses forward kinematics with nominal geometry. The controller receives neither true offsets nor the solver force. All arms use the same single-ray query path after [checking a version-dependent batch discrepancy](PROBE_PROTOCOL.md#implementation-lock-after-development).

For timing, bootstrap the **paired difference of absolute errors** over trials, 20,000 draws with seed 681. Positive favors the proposed method. The two prespecified comparisons use two-sided 97.5% percentile intervals to control the family error rate at 5% by Bonferroni. All other intervals are descriptive. Resampling reflects case variation within this synthetic generator. A second software environment reuses the cases and is a sensitivity check.

## Main results

The primary reduction was **51.0%** versus released. The mean paired reduction was 44.53 ms [26.17, 62.20] against released and 45.05 ms [35.45, 54.28] against the affine comparator. The method won 31 of 40 trials against released and 36 of 40 against affine. Mean waveform error fell from 0.0363 to 0.0302 N. The 95th percentile of axial peaks was 4.133 N under both, within the specified allowances. No trial in the 2,880-run primary bundle missed touch or lost contact during the hold.

| Condition | Released timing (ms) | Paired timing (ms) | Reduction (ms) | Released waveform MAE (N) | Paired waveform MAE (N) | Paired axial peak p95 (N) |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 44.525 | 43.225 | 1.300 | 0.0241 | 0.0246 | 4.133 |
| Uniform | 126.975 | 43.650 | 83.325 | 0.0355 | 0.0294 | 4.095 |
| Spatial | 88.950 | 46.575 | 42.375 | 0.0250 | 0.0196 | 4.101 |
| Joint | 87.300 | 42.775 | 44.525 | 0.0363 | 0.0302 | 4.133 |
| Transfer | 77.875 | 123.250 | −45.375 | 0.0254 | 0.0273 | 4.097 |
| Outage | 116.050 | 116.050 | 0 | 0.0410 | 0.0410 | 4.109 |

The waveform uses the sum of normal forces over 2.10–8.05 s. Summed normals can exceed the axial projection. The worst summed peak for paired in Joint was 5.287 N, versus 4.166 N for the worst axial peak. The hold metric covers 3.55–6.65 s. The second environment (MuJoCo 4.2.0 with NumPy 1.26.4) gave the same two Joint timing means and decision. Its waveform errors were **0.0203 and 0.0140 N** and axial peak p95 was 4.085 and 4.087 N. Absolute force values are sensitive to the software environment.

### What each component changed

At 2.25 s, the Joint estimator had on average 37.5 crossing rays and usable estimates on 39.4 of 45 disk pixels. Mean absolute radius error was **0.035 mm**. The displacement proxy in the protocol fell from 1.858 to 0.719 mm. It approximates the surface using a near decile and is a diagnostic, separate from first-touch scoring.

| Joint comparator | Time MAE (ms) | Reduction with paired (ms) | 97.5% paired interval (ms) |
|---|---:|---:|---:|
| Gaussian spatial fit | 58.275 | 15.50 | [10.85, 19.75] |
| Fixed radius | 71.100 | 28.33 | [10.82, 44.63] |
| Reversed pixel assignments | 124.850 | 82.08 | [70.95, 93.15] |
| Partial transfer | 45.975 | 3.20 | [−6.75, 13.08] |
| Paired with motion prediction | 33.800 | −8.98 | [−15.43, −2.58] |

The privileged field removal reference gave 41.20 ms. Timing alone can be misleading. The Gaussian fit had a slightly smaller displacement proxy (0.687 mm) despite worse timing. With uniform bias, just estimating a shared offset gave 41.90 ms. With no radius error in Spatial, the fixed-radius version gave 46.30 ms. In Clean the reduction interval included zero [−1.10, 3.55]. Every Outage timing pair tied.

### Failure analysis

- **127314, Joint.** Released touched 24 ms late, paired 88 ms late and the known-bias reference 83 ms late. At 2.65 s the signed visual correction errors against the disk proxy were +0.02, −1.22 and −1.05 mm. Removing bias can expose motion lag that the initial error happened to cancel. Motion prediction reduced this case to 73 ms.
- **127438, Transfer.** An additional −3 mm tool offset changed the signed proxy error at 2.65 s from −0.25 mm to +2.94 mm. Touch went from 12 ms late to 176 ms early. Mean absolute radius error in Transfer stayed small at 0.037 mm, so good radius recovery alone did not ensure good timing. The Transfer reduction interval was [−63.83, −27.23] ms.

Inspect these cases by selecting the condition and seed in the [trial explorer](https://williamqiuzy.github.io/robotic-auscultation/probe-study.html#results). The plot orders trials vertically by seed and shows the signed change in absolute error horizontally. The diagnostic position traces can be recomputed from the returned controller in [simulate](../demo/contact/probe_trials.py).

## Geometry transfer

An exploratory [offline check](data/probe/replay.json) used 53 exposures from the [seated replay](CONTACT.md) available by 2.25 s with the same 80 ms delay. We used exact rendered poses and compared the unfiltered position estimate to the released estimate on the original clean depth sequence. A single cylinder introduced **6.92 mm** error with no injected bias. Using the eight nominal layers from the renderer reduced that discrepancy to **0.15 mm**. These are changes relative to a clean estimate in one replay. They do not measure physical accuracy.

We then [locked a separate challenge](https://github.com/WilliamQiuzy/robotic-auscultation/commit/c82aa02) using 80 fresh scenes, eight layers and two unmodeled guide bushings. The optical scene varies the layer radii together. The estimator selects the nearest predicted layer and omits seams. The contact disk and dynamics stay fixed.

| Mean absolute timing error (ms) | Released | Single cylinder | Stepped affine | Fixed radii | Flat faces only | Stepped paired |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 98.6 | 219.7 | 67.9 | 69.0 | 62.0 | **41.6** |
| Transfer | **90.8** | 212.3 | 112.9 | 129.6 | 120.0 | 126.1 |

In Joint, the stepped paired method improved 35 of 40 trials over released, with a mean reduction of 57.0 ms [42.5, 70.3]. The reduction versus flat faces alone was 20.4 ms [10.7, 30.8]. In Transfer it lost 30 of 40 against released, a reduction of −35.3 ms [−54.9, −16.2]. Geometry matters, and it does not resolve differential return bias.

## Follow-up on partial transfer and motion

After seeing both earlier experiments, we [locked a new comparison](https://github.com/WilliamQiuzy/robotic-auscultation/commit/b73a8d5) for 160 fresh cases. The combination retains local pixel differences but normally halves the common bias correction. When median absolute scatter is below 0.5 mm it uses just the common estimate, ignoring magnitudes up to 0.6 mm. A linear slope through seven rim estimates predicts movement 160 ms ahead, capped at ±1.5 mm. All decisions use past observations. The controller receives no indicator of material mismatch.

**The all-four-groups criterion failed.** The combination improved mean timing in each group, but the adjusted interval included zero for one. The table reports mean absolute timing error in ms. Intervals are for released minus combined, with four two-sided 98.75% comparisons.

| Housing and condition | Released | Released + lead | Paired | Paired + lead | Partial | Partial + lead | Reduction interval |
|---|---:|---:|---:|---:|---:|---:|---|
| Cylinder, Joint | 87.075 | 89.600 | 32.125 | 30.900 | 43.400 | 42.600 | [31.33, 57.25] |
| Cylinder, Transfer | 88.050 | 85.550 | 123.600 | 127.400 | 67.425 | 69.575 | [−5.73, 43.50] |
| Stepped, Joint | 88.225 | 80.475 | 40.325 | 25.550 | 46.925 | 42.675 | [33.55, 56.88] |
| Stepped, Transfer | 104.300 | 104.250 | 126.950 | 124.550 | 73.725 | 65.600 | [19.97, 59.15] |

The combination beat full paired correction without lead on **all 80 Transfer cases**. It lost to that same comparator on 48 of the 80 Joint cases. The descriptive intervals comparing the combination to partial transfer alone all included zero. That makes attenuation the better-supported explanation for the Transfer gains. The additional value of motion prediction remains uncertain. All six arms lost contact for 30 ms on seed 139026. No other follow-up case lost contact during the hold.

The main study, stepped challenge and follow-up contain **480 distinct held-out scenes**. Counting the 288 pilot outcomes, 2,880 primary outcomes, 2,880 sensitivity reruns, 480 stepped outcomes and 960 follow-up outcomes gives 7,488 recorded controller runs. The unit of inference is the scene.

## Reproduction

Use Python 3.11 from the repository root. No GPU, model checkpoint, person mesh, API key or robot is needed for the closed-loop experiments. Run each simulation into a fresh file. Verification only recomputes summaries from stored records.

```sh
python3.11 -m venv .venv-probe
source .venv-probe/bin/activate
python -m pip install -r demo/contact/requirements-experiment.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m demo.contact.probe_experiment runs/pilot.json --development
python -m demo.contact.probe_experiment runs/main.json --workers 4
python -m demo.contact.stepped_experiment runs/stepped.json --workers 4
python -m demo.contact.probe_followup runs/followup.json --workers 4
python -m demo.contact.probe_example runs/example.json
python -m demo.contact.probe_experiment docs/data/probe/evaluation.json --verify
python -m demo.contact.stepped_experiment docs/data/probe/stepped.json --verify
python -m demo.contact.probe_followup docs/data/probe/followup.json --verify
python -m http.server 8000 --directory docs --bind 127.0.0.1
```

Visit [the local study](http://127.0.0.1:8000/probe-study.html). For the sensitivity run, use a fresh Python 3.11 environment with `mujoco==4.2.0 numpy==1.26.4 scipy==1.17.1` and the same thread limits. Run the main command with a fresh output name. Use the corresponding NumPy version for exact verification. For the optional rendered check, follow the separate [asset and rendering instructions](CONTACT.md), then run `python -m demo.contact.probe_replay "$STUDY/feedback"` with the folder containing `sensor/` and `state.npy`. Those external assets are excluded from the repository. The native viewer accepts `--paired --sensor`. Press **F** to alternate controllers at the next cycle on the seated patch with the development perturbation.

[Development](data/probe/development.json) · [Evaluation](data/probe/evaluation.json) · [Second environment](data/probe/replication.json) · [Stepped challenge](data/probe/stepped.json) · [Motion follow-up](data/probe/followup.json) · [Pixel trace](data/probe/example.json)

## Scope

The simulated camera is fixed, the contact site is known, the surface translates axially and the tool pose is nearly known. Spatial bias is synthetic. There is no empirical sensor-error distribution, full arm occlusion in the closed-loop camera, dynamic tissue model, audio quality endpoint, physical trial or clinical validation. A bench experiment should measure pixel stability across ranges, materials, incidence angles and encoder timing before assuming that tool offsets transfer. The single replay and the second environment do not add independent subjects.

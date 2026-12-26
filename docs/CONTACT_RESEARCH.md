# When the probe hides its target

[Explore every trial](https://williamqiuzy.github.io/robotic-auscultation/contact-study.html) · [Camera protocol](CONTACT_PROTOCOL.md) · [Damping protocol](DAMPING_PROTOCOL.md) · [Run the seated simulation](CONTACT.md)

**Depth helped time the first touch. Modeling the spring's damping made the larger difference to force error.** In a follow-up with 128 new simulated scenes, combining both reduced waveform error by 58.9% relative to an enhanced spring controller. The camera alone contributed a smaller and condition-dependent gain. Neither experiment establishes hardware safety or clinical utility.

## Question and scope

A fixed camera sees the target before approach. As the tool arrives, a ray through the target begins to measure the tool itself. How much can surrounding depth help if a spring already supplies local feedback?

Prior work combines [depth registration with a passive spring mechanism](https://arxiv.org/abs/2201.05272) and uses [visual cues with acoustic feedback to choose listening sites](https://arxiv.org/abs/2201.09511). Here the nominal site and direction are given. The task is to track unknown normal displacement through occlusion. It does not address anatomical localization, orientation control, acoustic quality or diagnosis.

## Method

1. **Observe.** Project an 11 × 11 grid with 7 mm spacing through the [RobotCam model](../demo/contact/robotcam.py). Every 40 ms, [MuJoCo rays](../demo/contact/depth.py) intersect the current height field, disk and simplified probe housing. Convert range to optical depth. Add noise, drop pixels and queue each frame with a known delivery delay. Only optical depth reaches the controller. Mesh identity is available to the scorer.
2. **Register.** Average the first nine usable observations per pixel. Use the near tenth percentile within the 26 mm disk as an initial estimate of where the disk will meet the patch. Track common displacement as the median change of 40 samples at radii 30–40 mm. Discard samples beyond ±22 mm of the nominal plane. Hold the last estimate when fewer than eight samples survive. The center ablation uses 21 samples within 18 mm instead. Neither branch uses segmentation or future frames.
3. **Hand off.** A rate-limited visual offset shifts the trajectory. The [spring controller](../demo/contact/trial.py) can correct the command during loading, hold and release. At 3.05 s, new camera increments stop. The accumulated correction remains. The reference and all variants use the same nominal approach direction, arm dynamics and spring. The enhanced variants share the same feedback gain of 180/s, combined correction limit of ±11.5 mm and maximum correction rate of 30 mm/s.
4. **Compensate.** In the second experiment the [damping term](../demo/contact/damping.py) changes only the reference sent to the controller. The scorer always uses the same desired force. At 13 mm/s the modeled damper contributes 0.234 N. The new reference accounts for this contribution during loading and unloading.

The [benchmark code](../demo/contact/experiment.py) runs ten seconds at 1 kHz per trial. It scores the mean absolute error (MAE) from 2.10 to 8.05 s against the target waveform, including the zero-force intervals. The hold spans [3.55, 6.65) s with a 4 N simulation target. Touch error is the absolute timing difference between the first force above 0.05 N and the scheduled 2.65 s. Peak force is the maximum over the full cycle. A loss is any hold sample at or below 0.05 N.

## Study 1 · What depth adds

The [design](https://github.com/WilliamQiuzy/robotic-auscultation/commit/0a312f9) preceded development. The [implementation and gain search](https://github.com/WilliamQiuzy/robotic-auscultation/commit/a8d6059) were committed locally before evaluating the first 128 cases. All commits were pushed together after the work. This is an internal design record.

| MuJoCo 3.10.0 · 128 cases | Waveform MAE (N) | Hold MAE (N) | Touch MAE (ms) | Peak P95 (N) | Maximum (N) |
|---|---:|---:|---:|---:|---:|
| Position only | 11.0367 | 17.5659 | 216.7 | 195.89 | 295.42 |
| Original spring loop | 1.0025 | 0.7502 | 211.7 | 64.28 | 99.37 |
| Enhanced spring | 0.0749 | 0.0367 | 133.5 | 4.82 | 79.50 |
| Frozen initial depth | 0.0740 | 0.0366 | 123.2 | 4.80 | 5.54 |
| Center depth | 0.0747 | 0.0369 | 114.5 | 4.82 | 222.40 |
| Rim depth | 0.0721 | 0.0368 | 76.7 | 4.86 | 81.77 |

**The first target was missed.** Compared with enhanced spring feedback, the rim reduced mean waveform MAE by 3.77% (0.00282 N, paired 95% interval 0.00205–0.00362 N). This fell short of 20%. It improved force tracking in 95/128 cases. Mean absolute timing error fell by 56.7 ms (40.6–73.7 ms). In eight complete outages the controller matched the enhanced spring baseline. In the shifted regime the average timing error was 1.5 ms worse.

Position-only and original-loop controls can run out of compliant travel under offset disturbances. Their extreme forces are retained. Neither is the primary comparator. The seated film on the home page uses one known geometry and the original spring loop. Its 0.08 N hold MAE is a different measurement.

## Study 2 · Separating vision and damping

The [first result](https://github.com/WilliamQiuzy/robotic-auscultation/commit/867f040) motivated a [separately committed follow-up](https://github.com/WilliamQiuzy/robotic-auscultation/commit/ebf3812). The follow-up used 128 fresh cases. Each case had the same initial pose, geometry, surface motion and random perturbation streams across its comparisons. Changes in the observed first hit due to arm movement are part of the experiment.

| MuJoCo 3.10.0 · 128 new cases | Waveform MAE (N) | Hold MAE (N) | Touch MAE (ms) | Peak P95 (N) | Maximum (N) |
|---|---:|---:|---:|---:|---:|
| Enhanced spring | 0.07121 | 0.02670 | 146.6 | 5.25 | 81.65 |
| Rim depth | 0.06504 | 0.02395 | **69.6** | 5.04 | 66.88 |
| Damping only | 0.03602 | 0.02616 | 155.7 | 5.04 | 5.94 |
| **Depth + damping** | **0.02928** | **0.02374** | 79.7 | **4.96** | 5.94 |
| Combined, assumed damping 12 N s/m | 0.03810 | 0.02372 | 77.2 | 4.96 | 49.76 |
| Combined, assumed damping 24 N s/m | 0.03910 | 0.02393 | 81.7 | 4.96 | 81.63 |

**All four follow-up criteria passed.** Mean waveform error fell by 0.04193 N (95% interval 0.03795–0.04739 N), or 58.9%. The median paired reduction was 0.04029 N. Hold MAE fell by 0.00296 N and the 95th percentile peak fell by 0.29 N. The combined controller improved force tracking in 126/128 cases. It lost on cases 94104 and 94203. Case 94119 accumulated 14 ms of lost contact during hold.

**Contribution of each change.** Adding damping to rim depth lowered waveform error by 0.03576 N (0.03433–0.03701 N), but worsened first-touch error by 10.1 ms on average. Adding depth to damping lowered waveform error by 0.00674 N (0.00291–0.01228 N), or 18.7%, with 88/128 wins. Its mean timing gain over damping alone was 76.0 ms (59.0–93.1 ms). These contrasts use the same trials and are not additive percentages.

| Additional value of depth over damping alone | Cases | Damping MAE (N) | Combined MAE (N) | Paired reduction in N [95% interval] |
|---|---:|---:|---:|---|
| Standard | 32 | 0.02286 | 0.01530 | 0.00756 [0.00540, 0.00977] |
| Delayed | 32 | 0.05547 | 0.04028 | 0.01519 [0.00400, 0.03455] |
| Blackout | 32 | 0.03993 | 0.03474 | 0.00520 [−0.00131, 0.01515] |
| Shifted | 32 | 0.02581 | 0.02679 | −0.00097 [−0.00319, 0.00136] |

The negative point estimate under shift matters. The shifted cases combine optical bias with a second harmonic, so they cannot isolate the effect of bias alone. Both blackout and shift intervals include zero. Intervals use a percentile bootstrap over 10,000 paired samples, stratified by regime. Frames are dependent within a trial. The auxiliary contrasts are descriptive, without multiplicity correction.

## Measurement checks and limits

- **Force definition.** The primary measure sums normal magnitudes as in the original simulator. In study 1, case 82000 at 7.014 s produced 81.77 N in that sum, 1.83 N projected onto the probe axis and 3.03 N implied by spring displacement alone. Transverse contacts and short solver transients can dominate a peak. Repeating study 2 scoring with projected forces gave 0.05954 N versus 0.01987 N, a reduction of 0.03967 N (0.03858–0.04076 N). Keep the peaks visible when evaluating this model.
- **Numerical sensitivity.** In the second environment (MuJoCo 4.2.0, NumPy 1.26.4), the camera-only reduction was 4.70%. The follow-up gave 0.05776 N versus 0.01762 N, a 69.5% reduction (0.04014 N, 0.03906–0.04122 N), with 128/128 wins. Maximum combined peak was 4.14 N. The reruns reuse all cases. The environments differ in more than the solver and their absolute forces cannot be treated as interchangeable.
- **Rendered replay.** On 167 occluded frames of the original 24 Hz clothed replay, the frozen, center and rim estimators had 2.246, 2.465 and 0.063 mm mean absolute error on relative motion. The reference was displacement relative to the mean of the first nine frames. Only scoring used this reference. The replay uses ideal rendered depth and one prescribed motion. Controller trials use fresh 25 Hz sparse ray measurements.
- **Single clothed patch.** Replacing the analytic shape with the same seated patch in 16 first-study cases in the second environment gave 0.05978 N for enhanced spring and 0.01935 N for the combined method. These repeated cases and one surface provide a sensitivity check. They do not measure generalization to new people.

The simulated surface moves along one axis. Motion is prescribed, the camera model has no stereo reconstruction, and the robot has a simplified collision model. Neither study includes a physical device or tests real auscultation audio. The next discriminating experiment would vary calibration bias independently of motion shape.

## Reproduction

Use Python 3.11 from the repository root. The public experiment needs CPU only. Each output must be a new file.

```sh
python3.11 -m venv .venv-study
. .venv-study/bin/activate
python -m pip install -r demo/contact/requirements-experiment.txt

# Recalculate the published summaries and intervals from the per-trial data.
python -m demo.contact.experiment docs/data/contact/development.json --development --verify
python -m demo.contact.experiment docs/data/contact/evaluation.json --verify
python -m demo.contact.damping docs/data/contact/damping.json --verify

# Rerun the dynamics and all comparisons into a new local directory.
RUN="$(mktemp -d)"
python -m demo.contact.experiment "$RUN/development.json" --development
python -m demo.contact.experiment "$RUN/evaluation.json"
python -m demo.contact.damping "$RUN/damping.json"
```

To reproduce the second environment, create a separate Python 3.11 environment with `mujoco==4.2.0 numpy==1.26.4 scipy==1.17.1` and repeat the last two commands in a fresh directory. Both runs use four worker processes by default. Per-trial values may differ across architectures, solvers and library builds. The command `--verify` checks a saved bundle internally. It does not run dynamics.

For the optional clothed check, follow the [asset and rendering guide](CONTACT.md#reproduce-locally) in its own environment. Then run the following commands.

```sh
python -m demo.contact.transfer "$STUDY/feedback" "$STUDY/back.npy"
mjpython -m demo.contact.viewer "$STUDY/viewer" "$STUDY/openarm" --combined
```

In this viewer, **F** switches between the combined controller and enhanced spring feedback at the next cycle. **V** selects the fixed sensor view. The interactive example uses the original sinusoidal motion and one noise stream. The control loop casts rays against the local simulated patch and housing, independently of the display camera. On Linux use `python` in place of `mjpython`.

| Data | Primary environment | Second environment |
|---|---|---|
| 16 development scenes | [208 search runs](data/contact/development.json) | Same frozen parameters |
| Study 1 | [768 trials + 8 outage checks](data/contact/evaluation.json) | [Same cases](data/contact/replication.json) |
| Study 2 | [768 trials](data/contact/damping.json) | [Same cases](data/contact/damping-replication.json) |
| Rendered replay and clothed patch | External assets required | [Aggregate checks and pixel locations](data/contact/transfer.json) |

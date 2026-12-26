# Occluded contact experiment · protocol 1

## Question

Does information from a fixed depth camera improve the transition into and out of force-controlled contact when the approaching tool hides the center of the target? The point on the nominal surface and the approach direction are given. The offset, surface geometry and motion on each trial are hidden. This is a simulation study of displacement along one axis. All limits and thresholds below are engineering choices for this model.

## Design fixed before evaluation

Use the seven-joint OpenArm contact study, 1 kHz integration, its existing ten-second nominal approach and the 52 mm spring-mounted disk. Compare controllers on the same random case, motion, camera perturbations and clock. Use independent random streams for scene and sensor. Camera measurements are first hits from the current scene including the moving probe. No controller receives hit IDs, force from the contact solver, true surface displacement, waveform parameters, case ID, future observations or the unobserved shape.

Each trial uses a new 90 mm square analytic height field, with random tilt, curvature and a small corrugation. The center has an unknown uniform offset in [−6, 6] mm. Surface motion has random phase, period in [2.8, 5.2] s and amplitude in [1, 3.75] mm. Use a second harmonic in the shifted regime. Synthetic perturbations do not represent a population or a specific sensor.

| Regime | Pixel noise SD | Missing pixels | Delivery delay | Additional change |
|---|---:|---:|---:|---|
| Standard | 0.7 mm | 5% | 40 ms | None |
| Delayed | 1.5 mm | 20% | 160 ms | None |
| Blackout | 0.7 mm | 5% | 40 ms | Frames captured in [1.35, 4.50) s missing |
| Shifted | 1.5 mm | 20% | 120 ms | ±3 mm optical bias and second harmonic |

The camera captures at 25 Hz. Use a development set of four cases per regime (base seed 1100) to tune the feedback gain and select the visual handoff. Freeze implementation and settings before running 32 fresh cases per regime (base seed 82000). Case seed is base plus 100 times the zero-based regime index plus the within-regime index. Keep all 128 evaluation cases, including losses of contact and bad depth. If a defect requires another evaluation, disclose the change. Report a separate complete-camera-loss check. A licensed clothed surface, if used, is a separate sensitivity analysis.

## Comparisons

1. Nominal position trajectory without spring feedback.
2. Original controller with its existing feedback window and ±5 mm correction.
3. Strong spring-only controller using feedback during the transitions as well as the hold.
4. The same controller with an initial camera estimate frozen before occlusion.
5. The same controller with depth updates from the central disk.
6. The same controller tracking relative depth shifts around the rim, with bounded handoff to the spring.

Apply the same actuator envelope, tactile gains and rate limits to arms 3–6. Tune the spring controller first on development cases using the primary metric. Choose the rim variant on the same development cases. The primary comparison is 6 versus 3. Comparisons to 4 and 5 test whether continuous measurements and the sampling region matter. Do not select a comparator after seeing evaluation outcomes.

## Outcomes

Compute the target waveform as 500 N/m times positive nominal indentation. Average absolute normal-force error over [2.10, 8.05) s at solver resolution. This includes the approach near the surface, load, hold and release. Report the mean across trials, paired win count, difference and a 95% percentile interval from 10,000 paired bootstrap samples stratified by regime (seed 7701). The independent unit is the trial. A positive reduction favors vision. Report all regimes separately.

The predeclared target requires **all** of the following.

- At least 20% lower mean waveform error than strong spring feedback, with the lower confidence limit on the absolute reduction above zero.
- Increase in mean hold error at most 0.025 N during [3.55, 6.65) s.
- Increase in the 95th percentile of per-trial peak force at most 0.15 N.

Also report first contact timing relative to 2.65 s (first sample above 0.05 N), any missing contact during hold, peak travel and examples where the rim approach loses. These are simulation metrics. They establish neither a safe clinical force nor hardware performance. The analytic cases are fully reproducible without downloaded subjects, GPU, patient recordings or an API.

## Development decisions locked before the 128 evaluation trials

The development search compares integral rates of 18, 35, 50, 70, 90, 120, 150 and 180 per second. Keep 180, the minimum development mean error in that grid. With that rate, compare rim handoff at 2.05, 2.40, 2.65, 3.05 and 8.05 s. Keep 3.05 s for every camera method. All three camera methods initialize from the first nine usable frames. The frozen method stops updating at initialization. For the other two, visual increments end at handoff, while the integrated position correction persists and spring feedback can start before handoff.

A development trace showed that summing normal magnitudes can count nearly transverse contacts. Preserve the scalar sum as the primary definition throughout. As an additional diagnostic, project each normal force onto the moving probe's compression axis with the appropriate sign. Report the same time window for this axial error, paired uncertainty on absolute first-touch timing error, and complete camera loss on the first two evaluation seeds per regime. These analyses cannot change the primary decision. The timing analysis was motivated by the development results.

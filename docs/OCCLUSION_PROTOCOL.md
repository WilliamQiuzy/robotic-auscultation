# Can matching through occlusion improve first contact?

## Questions and information boundary

Keep the 80 S4/S5 residual fields, robot, scoring, seeds, sensor timing and motion of the [support study](TRANSFER_STUDY.md) fixed. These cases have already been studied. Use them as a regression benchmark. Reserve new regions and new trajectories for confirmation. Use original raw returns even where prior thresholds fail. No attempt to select favorable subsets or favor faster approach commands.

A stationary camera observes the target, then a passing probe. For one pixel the observed target depth includes unknown true range and unknown material error. Adding a constant to the range and subtracting it from the error leaves every pre-contact return unchanged. Even perfect probe geometry only identifies the **probe** offset. Separate two designs and report them both.

1. First visit. Recover surface motion despite unknown per-pixel offsets. Use predicted probe geometry to exclude obscured samples, a temporal model to infer the varying component and a nominal position prior for the constant. Compare against spring alone and relative motion without the model. Do not call this an absolute measurement.
2. One previous calibration. A separate ordinary spring approach can supply an observed contact event. Store a target-minus-tool residual per ray using only the delayed depth and joint observations, including slide displacement. Apply this record when the same camera rays see the same material pair again. The calibration has a different trajectory, surface shape, phase, static displacement, noise and encoder errors. Share only the housing radius and sensor error fields unless explicitly testing disturbance. Never use the evaluation trajectory to construct its prior. Keep the evaluated approach unchanged. Report the extra approach and test sensitivity to changes in offsets.

Both estimators must run causally without hit identities, labels, test spring outcomes, nominal-truth differences, seed, case identity, image source, future exposures or reference maps. Keep data generation and scoring separate. Only the simulator can see the injected fields. Verify the geometry separately with instrumented first hits for scoring. Check for a real command change before contact. Include removal of the cross-material correction, a prior with no current tool recalibration and an incorrect pairing. Do not count agreement with the spring fallback as a visual success.

## Evaluation

Unit of analysis is an image index with all its sites, not individual pixels, samples or repeated trajectories. Keep S4 and S5 separate. First contact is normal force above 0.05 N relative to 2.650 s. Include missed contacts at 7,350 ms. Track waveform MAE, peak axial force, hold losses and approach saturation. Preserve the baseline and failures. The scenes use existing real camera errors on a simulated approach. They have no captured probe, tissue interaction, physical robot or patient outcomes. A new trajectory or region is not an independent camera.

Lock numerical criteria, the confirmation sample and the final rule after development before evaluating the confirmation cases. These Git checkpoints document iteration, not external registration.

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

## Frozen confirmation schedule

- Original is the previously inspected 80-case set. Reproduce all old spring outcomes. Repeat uses those patches and calibration records with 80 fresh motions. New uses 80 additional disjoint patches and the shifted two-harmonic motion from the original simulator. Remove every earlier 11 × 11 region at each camera index. Use the original 25 Hz measurement stream with 80 ms delivery delay throughout. Evaluate 40 sites per source in each cohort. These three sets are related.
- Collect one independent, uncompensated-by-vision spring visit per site with the same injected fields and housing. Its trajectory comes from a different seed. First sustained slide above 0.25 mm in two consecutive delivered frames identifies the first of those frames as a calibration observation. Record the contact position from kinematics and the difference of target and tool errors. The test control path never reads the preparation trajectory or any reference depth. Calibration does not imply a real contact recording.
- Initial nine frames provide the visible surface. Predict a conservative occlusion mask and a tighter interior housing mask. Fit one free offset per ray with one shared radius change from cap and side crossings. No 14 mm rejection by absolute bias. Project to axial distance before combining offsets.
- Start corrections at exposure time 1.72 s. Require at least four crossings and eight supported footprint rays. Freeze the static anchor on exposure 2.08 s, delivered at 2.16 s, then update only the visible surface motion. Use 160 ms prediction from the last nine motion samples with a 9 mm/s slope bound. The 0.4 mm constant adjustment was chosen on the original 80 cases after comparing to zero. The previous single-exposure rule, contact-onset interpolation, different prediction horizons and a spatial plane fit were explored in development. Keep the existing command, actuator limits, filters, force loop and target time unchanged.
- Drift repeats the new trajectory with a common optical depth change of ±4 mm plus 1 mm standard deviation of per-pixel changes on both materials. Changed offsets the target only by ±4 mm. It deliberately violates the assumption that the two materials keep their differential. Both are simulations of changes between visits. They add no independent trajectories.
- The matched controller, earlier-pose reuse, live probe without a material record, stored target correction without live probe calibration, reversed ray order, no motion update, relative motion and single-visit sinusoid are defined in [observer.py](../demo/occlusion/observer.py). The full arm schedule is in [schedule.py](../demo/occlusion/schedule.py). Do not switch algorithms by source, test case or disturbance.

## Criteria fixed before fresh outcomes

For each of the six original, repeat and new comparisons against spring, require all of the following.

- Timing MAE improves by at least 25%, with improvement in six of eight scene indices and a positive paired interval lower bound.
- At least 36 of 40 approaches freeze an anchor before touch and move the visual command at least 0.1 mm before touch. Tool and visible surface precision each reach 98%. The simulator hit IDs go only to the scorer. Report recall as well.
- Mean waveform MAE and axial peak p95 rise by at most 0.005 N and 0.15 N respectively. No missed contact. At most two additional holds with any loss.

Use paired 99.17% percentile intervals, 30,000 draws of eight complete scene indices with seed 7013. This applies a six-comparison correction per family. The original cases are development evidence even with corrected intervals. For a second family require positive lower bounds against probe-only for both original and new on each source and against stored-only under shared drift for both sources. Report the stationary stored-only comparison, phase-only comparison and target-only mismatch even if unfavorable. Do not claim benefits of live probe matching over a fixed map unless the matched comparison supports them. These are engineering criteria for this simulation.

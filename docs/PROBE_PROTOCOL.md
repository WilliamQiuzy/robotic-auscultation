# Can an occluding tool correct an earlier depth reading?

## Hypothesis

For an axial approach to a moving surface, a pixel can observe the surface, the cylindrical housing and its rear face in sequence. A within-pixel side-to-cap difference can identify a radius error without knowing that pixel's static additive range bias. The resulting housing-depth residual can then correct a stored surface measurement at the same pixel. We test whether this improves first-touch timing over both the released rim controller and a strong shared calibration model.

This is an internal plan. Commit the plan before development, then freeze the implementation and its parameters before scoring fresh cases. Preserve unsuccessful comparisons. No physical robot or clinical task is involved.

## Design

Use the published contact dynamics, 10 s trajectory, 1 kHz solver, 25 Hz RobotCam, 121 rays, damping reference, controller gains, correction limits and 3.05 s handoff. Only the depth observation and its estimator change. Use the existing standard-regime surface and motion generator, with the same motion distribution in every group. Draw independent random streams for the camera field, camera noise and encoder noise. Use the same streams across controllers within each trial. A separate ray scene varies the visual housing radius without changing the collision disk or inertia.

The estimator can use camera calibration, nominal tool dimensions, delayed optical depth and synchronized noisy joint and slide positions. Exclude simulator mesh IDs, true motion, actual tool dimensions, injected biases, force from the solver and future frames. Start with an unblocked view. The nominal site and approach axis are given.

| Group | Static additive optical error | Housing radius error |
|---|---|---|
| Clean | None | None |
| Uniform | Random sign, 3 mm | None |
| Spatial | Smooth spatial variation plus pixel offsets | None |
| Joint | Same distribution as Spatial | Random sign and magnitude 0.6 to 1.2 mm |
| Transfer | Same as Joint plus a return-dependent mismatch | As in Joint |
| Outage | Same as Joint, no frames captured from 1.20 to 3.05 s | As in Joint |

Use four development seeds per group starting at 121000. Use 40 independent evaluation cases per group starting at 127000. Add 100 times the group index and the within-group index. Never tune on the evaluation cohort. Reuse the held-out cases in a second simulator environment as a sensitivity check.

## Comparisons

Keep the existing damping-only and released depth plus damping controllers. Compare shared offset and spatial affine fits using the same tool observations and radius correction as the proposed method. Include a direct per-pixel correction without radius estimation, a deliberately mismatched pixel assignment and an ideal additive-field removal reference. The last is privileged and cannot enter a controller in deployment. Test the proposed method with the identical feedback, displacement limits and camera cadence.

## Decision

The primary population is the 40 **Joint** cases. The primary endpoint is mean absolute first-touch timing error, measured in ms relative to 2.65 s at the first solver normal force above 0.05 N. A missed touch counts as a 7350 ms error. Require at least 20% lower error than the released depth controller and a positive paired mean reduction against the affine comparator. Require the lower endpoints of both two-sided 97.5% paired bootstrap intervals to exceed zero (20,000 resamples of trials, seed 681). Require the mean waveform MAE to increase by no more than 0.005 N and the 95th percentile of trial axial peak force by no more than 0.15 N versus the released depth controller. These are engineering criteria in a simulator.

Report timing, waveform and peak outcomes for every group. Also record axial displacement error before contact, the radius estimate, available matched rays, hold losses, extremes, and ablations. A weaker result in other groups limits the claim. The analytic field and dimensions are stress tests, with no claim that their distribution is typical of a sensor.

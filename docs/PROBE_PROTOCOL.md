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

## Implementation lock after development

The primary estimator is `paired`, with no extrapolation or attenuation. Development used the 24 pilot seeds. In the four Joint pilots the final simulator gave 111.75 ms for released, 101.25 for affine, 65.00 for a Gaussian kernel fit and 43.75 for paired. Transfer worsened from 66.75 to 114.75 ms. Keep that failure condition. Also retain three exploratory variants that remove or shrink the common correction or extrapolate rim motion. They cannot replace the primary estimator. No pooling or model selection on the 240 evaluation cases.

The [estimator](../demo/contact/ray_calibration.py), [observation generator](../demo/contact/probe_trials.py) and [scoring code](../demo/contact/probe_experiment.py) in this commit fix the parameters, trial order and random streams. Use MuJoCo 3.10.0 as primary and 4.2.0 for sensitivity. Query every ray separately for all arms. In a nominal geometry check the batched API on 3.10.0 disagreed with the analytical intersections on 147 of 2,504 gated rays. Single-ray queries agreed on all of them. The pilot was rerun after this change. The released **controller** is unchanged, with the same new sensor as all visual comparators.

Use paired percentile intervals for the mean difference in absolute errors, comparator minus paired. Generate 20,000 rows of 40 indices on the primary group with NumPy default_rng(681). Bounds are percentiles 1.25 and 98.75. Only released and affine timing comparisons in Joint contribute to the two-comparison decision. Other intervals describe uncertainty without family-wide guarantees. Waveform and peak criteria use observed estimates. Evaluate the pre-contact displacement proxy and identification diagnostics at 2.250 s using only exposures available by then. The proxy is the absolute difference between the filtered visual correction and the near decile of the discretized disk plus its motion. Spring has zero visual correction.

## Separate geometry challenge

An exploratory check of 53 rendered exposures from the existing seated replay showed a 6.92 mm change in estimated position on clean data when its multi-part housing was approximated by the study cylinder. With the nominal layer dimensions from the render code the change was 0.15 mm. Both values use the released estimate on that same clean depth sequence as reference. One development case (121300) exercised the new simulator path.

Freeze a separate secondary experiment now, without altering the main one. Use 40 new Joint seeds 133000–133039 and 40 Transfer seeds 133100–133139 in the primary environment. Apply the same hidden radial offset to every layer of the optical model. Add two guide bushings to the optical model only. Keep collision geometry fixed. Compare released, the mismatched single-cylinder estimator, a stepped affine fit, a stepped estimate without radius correction, stepped flat faces alone, and the stepped paired method. Report timing and paired intervals descriptively with no new pass criterion. The primary decision remains confined to the original Joint population.

## Follow-up lock after reading the original results

The primary results suggested different benefits from motion extrapolation and partial bias transfer. Keep all earlier outcomes. Test their combination on 160 new cases in the primary environment, using 40 seeds from each of 139000, 139100, 139200 and 139300 for cylinder Joint, cylinder Transfer, stepped Joint and stepped Transfer. No case-specific selection. Cross released, paired and regularized correction with a common motion extrapolator on and off. The six implementations, including both previously explored components, are fixed in [probe_followup.py](../demo/contact/probe_followup.py). We checked the wrapper against the earlier extrapolator on pilot case 121300.

Ask whether the combined method improves over released in **all four** groups. Use the same absolute timing endpoint and paired bootstrap draws with two-sided 98.75% intervals (four comparisons). In each group require a strictly positive lower limit and the original waveform and axial peak allowances of 0.005 N and 0.15 N. All groups must pass. Other comparisons use descriptive 97.5% intervals. This follow-up cannot change the main decision.

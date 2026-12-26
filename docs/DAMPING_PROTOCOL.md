# Contact transition follow-up · protocol 2

The first study missed its 20% waveform criterion. Its timing result and the discrepancy between the summed and axial forces motivate a separate experiment. The first study and its decision remain unchanged.

## Intervention

The spring is modeled with stiffness k = 500 N/m and damping b = 18 N s/m. The original tracking reference treats displacement as proportional to force. During loading and unloading, a slide moving at 13 mm/s adds about 0.23 N of damping in this model. Test a causal reference that includes that component. For a desired positive indentation d and a time step h = 1 ms, use the following backward Euler update with zero initial compression.

    s[i] = (b * s[i−1] + h * k * d[i]) / (b + h * k)

Send the sum of s and the negative part of the original nominal trajectory to the same feedback law. The independent scoring reference stays k times the original positive indentation. Keep rate 180/s, the 3.05 s handoff, contact model and camera settings fixed. No additional gain selection.

## Evaluation

Use 128 new cases with base seed 94000 and the same indexing and four regimes as [protocol 1](CONTACT_PROTOCOL.md). Compare the following four controllers in each case.

| ID | Visual updates | Reference damping |
|---|---|---|
| spring | None | None |
| rim | Rim until 3.05 s | None |
| compensated | None | 18 N s/m |
| combined | Rim until 3.05 s | 18 N s/m |

Run the full design in the two recorded environments. Use MuJoCo 3.10.0 for the primary comparison and 4.2.0 for numerical sensitivity. They reuse the same cases. Report outcomes separately. Also test the combined controller at assumed values of 12 and 24 N s/m with actual damping unchanged.

The primary comparison is **combined versus spring** with the same all-of-four decision as protocol 1. Require at least 20% lower mean waveform MAE, a positive lower confidence limit on the reduction, mean hold MAE increase at most 0.025 N and 95th percentile peak increase at most 0.15 N. Report maxima even if the percentile criterion passes. Use the same paired, stratified bootstrap and report the timing and axial outcomes separately.

To isolate attribution, compare combined versus compensated for the contribution of the camera, and combined versus rim for the contribution of the new reference. Summarize each regime separately. Auxiliary contrasts are descriptive and no additional independent trials are inferred from them.

# Which inputs affect a client update?

This synthetic check addresses B27, B29 and B34. The record-level argument requires a change to one fitting slot to affect only that client before perturbation at a fixed model state. In contrast, the transformation uses separate calibration data and may transmit a change in those inputs to every client. Test both directions on the current code. The raw operator, cohort selection, reshuffling in response to private data and joint release across rotations remain outside the claim.

Use the exact prepare, project, Fusion and clipped_blocks functions from the two training protocols. Inject artificial arrays in memory at the boundary immediately after eligibility filtering. Retain the 15,519-row movie layout and all five sound rotations of 7,049 rows. Use 64 synthetic coordinates per modality to keep computation small. Keep the 48-dimensional projected width, 23 movie labels or 223 sound classes, and ten client assignments. Use one fixed randomly initialized model per layout and the first fitting slot in each client. Change both inputs and the label on that slot together. Recompute preprocessing and all three clipped gradient sums for all clients. Verify that other fitting slots, calibration and evaluation coordinates stay fixed, that no other client sum changes, and that the affected client moves by at most twice the clipping radius in each block. Check the corresponding pooled sum separately.

As controls, replace one evaluation slot and one calibration slot in separate runs. Expect no change to the training pipeline from the former. Count affected clients for the latter. Verify the sound role counts over rotations independently. Retain all results, including unexpected directions. No noise, training, scoring, feature cache, official evaluation input or real data are needed. Use one CPU worker, a 120-second cap and the existing resource checks. Stop on any violated fitting-slot invariant, invalid partition, nonfinite value or resource warning. Finish by 13:40 Pacific, December 31, 2026. Report the check as a finite implementation test. It cannot prove privacy for an arbitrary release.

## Observations

[Six layouts](projection-check.csv) · [Synthetic test](projection_check.py)

Replacing the first fitting row of each client in turn left the other nine client sums unchanged in all 60 checks, using a tolerance of 0.0000000001. The largest observed change in a single block was 0.41009 before division by the fitting count. The pooled sum and the affected client's sum changed by the same amount to numerical tolerance. The analytical sensitivity bound stays at 0.5. A smaller observed maximum is insufficient to reduce the noise.

Replacing one evaluation row left fitting coordinates, calibration coordinates and client sums unchanged in each of six layouts. Replacing one calibration row and refitting the projection changed all ten client sums in every layout. Thus an observer cannot assume that labels or features used for calibration receive the fitting-slot guarantee.

The five sound rotations give each source three fitting roles, one calibration role and one evaluation role. The guarantee for a single idealized fit with its calibration set held fixed cannot apply to this collection of releases. Even adding the three fitting costs would leave the other roles unaccounted for. The same issue applies when releasing comparisons against unprotected controls or diagnostics that require unperturbed losses.

To rerun from the repository root with the pinned training dependencies, use the command below. The program creates artificial inputs in memory and removes the movie-cache environment variable. It reads no training archive. The direct check compares the stored numeric maxima with a tolerance of 0.0000001. Small deviations can arise from linear algebra implementations.

~~~sh
uv run --python 3.12 --with-requirements fema-checks/real/requirements.txt python3 fema-checks/rebuild/projection_check.py
~~~

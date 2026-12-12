# Same-sentence perturbation study

The study asks how errors injected into a tracked FLAME drive affect GaussianAvatars and whether fitting the avatar with the same error reduces the penalty. MICA-conditioned Metrical Tracker and SMIRK use the same benchmark procedure. See the [execution guide](same_sentence_execution.md) and [locked configuration](../config/same_sentence_study.json).

## Inputs and fitting

Use six NeRSemble participants and sentences SEN-01, SEN-09, and SEN-02, with three paired fitting seeds and one physical camera at 25 fps. Fit each avatar independently on its sentence's training frames for 3,500 steps with frozen FLAME. Score the reconstructions at those same timestamps. Reserve the first two eligible frames for lag history and exclude them from fitting and scoring in every condition.

Use the [common canvas](common_canvas.md) to match source RGB, alpha mattes, frame IDs, and splits. SMIRK shares the MICA run's matched inputs and estimates its own track and camera. Within each tracker, use the same camera, reference images, and training settings across perturbations.

## Perturbations and comparisons

Apply the perturbation to the [FLAME state](../scripts/perturb_avatar.py) after tracking and camera export.

- **Identity shape and expression.** Add 0.25 or 0.75 to the selected model coefficient for each family.
- **Jaw rotation.** Compose a 1° or 3° rotation about the local jaw X axis.
- **Chin bias.** Add a localized downward rest-mesh displacement targeting 1 or 3 mm RMS within its support.
- **Articulation lag.** Use jaw and expression from one or two frames earlier, corresponding to 40 or 80 ms at 25 fps. Keep head and eye pose, camera, and reference timestamps fixed.

For each family, drive the clean-fitted avatar with zero, low, and high doses. At the high dose, cross clean and perturbed fitting with clean and perturbed driving.

- **CC** uses clean fitting and clean driving as the baseline.
- **CP** changes the drive only. Comparing CP with CC measures drive sensitivity.
- **PC** fits with the perturbation and returns to clean driving. Comparing PC with CC measures the effect on clean driving.
- **PP** uses the same perturbation at fitting and driving. Comparing PP with CC gives the residual penalty. Comparing PP with CP measures recovery at the same perturbed drive.

## Evaluation

Use face LPIPS for identity shape, chin PSNR for chin bias, and normalized lip-aperture MAE for expression, jaw rotation, and articulation lag. Aperture MAE is the distance error between the rendered and reference inner-lip opening, scaled by the distance between the outer eye corners in the matching reference frame. Each tracker's chin crop comes from its zero-dose mesh and is fixed across conditions for a frame.

Compute each contrast on jointly valid frames within its clip and seed. Require 80% paired aperture coverage and record the coverage and detector failures. Summarize seeds within clip and report participant-level estimates, with the participant as the unit of analysis. The study evaluates monocular reconstruction on the observed training frames.

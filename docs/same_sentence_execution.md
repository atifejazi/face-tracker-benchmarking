# Running the same-sentence GaussianAvatars study

This runner executes the [same-sentence perturbation study](tracking_experiment_method.md) for MICA-conditioned Metrical Tracker and SMIRK. It fits a separate GaussianAvatars model for each NeRSemble sentence and scores its observed training timestamps. The [study configuration](../config/same_sentence_study.json) records the cohort, camera, seeds, doses, raster, and fitting budget.

Follow [SETUP.md](../SETUP.md) and apply the two [study-specific GaussianAvatars patches](../patches/README.md) for common-canvas cameras and explicit training seeds. Keep the NeRSemble inputs and model assets available locally. The config resolves relative paths from this checkout. Use `--config` with a local copy when dependency, data, identity-prior, or archive locations differ. If you use SMIRK from a different checkout, pass `--smirk-root PATH` at plan and launch.

## Plan, smoke-test, and launch

Use the workstation terminal with access to CUDA and the local Conda environments. From the benchmarking repository:

```bash
runner=scripts/tracking_experiments/same_sentence.py
python3 "$runner" plan runs/same_sentence_full
python3 "$runner" start runs/same_sentence_smoke_local --profile smoke
python3 "$runner" status runs/same_sentence_smoke_local
```

The smoke profile uses 017/SEN-01, fresh two-step clean and lag fits with seed 0, and up to 12 scored training timestamps. It reuses the prepared input if available. A completed smoke run exercises preparation, lock, training, both lag doses, all four high-dose cells, detector and LPIPS scoring, videos, and aggregation. Its scores are for pipeline validation.

With the corresponding local archive, use `--profile archive-smoke` to check the checkpoint audit and detector coverage on the same 12 frames. That profile performs no model training.

With the local archive, use the SEN-01 pilot to check the corresponding 3,500-step checkpoints on their original training timestamps:

```bash
python3 "$runner" start runs/same_sentence_sen01_pilot --profile archive-pilot
```

The archive pilot uses four subjects, all three seeds, and the clean, chin and lag checkpoints. The full profile uses the approved 3,500-step recipe. Use a separate reviewed run for a different budget.

When ready to start the full panel:

```bash
python3 "$runner" start runs/same_sentence_full
python3 "$runner" status runs/same_sentence_full
```

The default launch detaches from the invoking terminal. Use a new output path for every new run. The full plan has 18 clips, 324 model slots, and 1134 component render streams. Thirty-six model slots can use the November checkpoints if the archive audit passes. `start --fresh` requests new fits for every slot in a new run with the same protocol. Use `--foreground` for a terminal-attached validation run.

## Run the matched SMIRK study

SMIRK uses the same five perturbation families, dose levels, four training and drive conditions, six subjects, three sentences, three seeds, and 3,500-step GaussianAvatars recipe as the full MICA run. The runner uses the completed MICA run's common canvases and verifies the same RGB, mattes, frame IDs, splits, and scoring assets. SMIRK runs on the uncomposited images and fits its own shape, pose, expression and weak-perspective camera. It uses the existing fixed-pinhole export with a focal length of 1,024 pixels on the 512-pixel canvas. The adapter averages the shape estimates over the original training split and leaves out the SMIRK eyelid offsets. All 324 model slots are new fits.

From the benchmarking repository, set `runner=scripts/tracking_experiments/same_sentence.py` and run:

```bash
python3 "$runner" plan runs/same_sentence_smirk_full --tracker smirk
python3 "$runner" start runs/same_sentence_smirk_smoke_local --tracker smirk --profile smoke
python3 "$runner" status runs/same_sentence_smirk_smoke_local
```

The smoke profile uses 017/SEN-01, all five families, one seed, two training steps per model and 12 scored training frames. The full profile validates all 18 tracks, shared inputs and projection checks before training. To pause after those checks and review them before fitting the avatars, use:

```bash
python3 "$runner" start runs/same_sentence_smirk_full --tracker smirk --prepare-only
python3 "$runner" status runs/same_sentence_smirk_full
# Once status is prepared, start the complete checkpoint and evaluation queue.
python3 "$runner" resume runs/same_sentence_smirk_full
```

Omit `--prepare-only` to run the full queue in one command. Both commands detach by default, and `status.json` records progress, the log path and the final results. The default reference is `runs/same_sentence_full`. Use `--mica-run PATH` at `plan` or `start` for a different verified full MICA run. Keep that run and its input exports available through completion. SMIRK inference uses the existing `smirk` Conda environment on CPU with the local checkpoint and model cache. GaussianAvatars still uses the GPU environment.

The per-clip `prepared/projection_qa/` reports the SMIRK weak-to-pinhole residual and upright checks under the established 8-pixel mean-error gate. The scored pixels and Face Mesh face and mouth regions are matched across trackers. Each tracker's chin PSNR follows its own zero-dose projected chin region. The comparison therefore measures differences between tracking pipelines, including their camera estimates and the SMIRK adapter, under the same intervention and reconstruction recipe.

## Input selection and provenance

The plan lists the exact source video, source hash, selected prepared export, and model archive for every clip. The runner reuses compatible prepared inputs when available. For clips requiring preparation, it uses 25 fps Metrical Tracker and full-frame VHAP/RVM preprocessing, then `prepare_protocol_clip.py` verifies exact decoded RGB and crop lineage. Missing subject priors are fit from the first frame of that subject's SEN-01. Fresh tracking uses the November expansion settings, including `begin_frames: 1`, keyframes 0 and 1, and `bbox_scale: 3.5`. The local ResNet50 matte cache is required. Raw preparation and new outputs are stored under the chosen run.

`--prepared-root PATH` can supply a tree of previously prepared `SUBJECT/SEN-XX/` directories from the same exporter. The plan prints the paths it will use, with November inputs and then raw preparation covering unspecified clips. Review them before launch. `--config PATH` can point to a copy of the study config with local path overrides. Scientific fields must match the repository config for the full profile.

Every run records `plan.json`, `runtime.json`, per-clip input and frame manifests, hashes for references and rendered frames, checkpoint receipts, and scorer versions and weight hashes. The supervisor rejects changed code or runtime on resume. The archive audit also checks the recorded GA build and training arguments, original RGB/mask/mesh hashes, regenerated arm exports, and final Gaussian and FLAME states. GPU kernels can vary numerically across otherwise equivalent fits.

## Monitor and resume

`status.json` is the handoff file for people and future Codex sessions. It records the run state, last heartbeat, task counts, active or failed task, task log, and results directory. For long tasks it also records the last log write and byte count. The terminal `status` command detects interruption if an active-looking run no longer holds its lease. To watch a specific log on demand, use `tail -f` with the path in the status output. Each task attempt has its own log. A workstation lease serializes study runners that use the same checkout.

```bash
python3 "$runner" status runs/same_sentence_full
python3 "$runner" resume runs/same_sentence_full
```

Resolve a failure from its task log before issuing `resume`. The supervisor stops at the first failure. It verifies completed task receipts and reuses completed checkpoints with matching hashes. Rendering, scoring, and aggregation can continue with the same checkpoint after an interruption. For an incomplete training or raw preparation task, review its log and explicitly request a restart:

```bash
python3 "$runner" resume runs/same_sentence_full --restart-incomplete
```

The runner preserves the partial attempt and starts that task with its locked inputs and seed. The GA intermediate checkpoint omits RNG and sampler state, so restarting the interrupted model from its original inputs is the reproducible recovery path. Completed models with verified final artifacts remain available. A failed provenance check requires investigation or a new run.

## Results

The completion state is published after the final results are written. Inspect `results/summary.json` for identity-level contrasts, coverage, per-seed spread, and leave-one-subject-out summaries. The run also exports:

- `per_frame.csv` with reference and rendered aperture traces, RGB metrics, regional matte sensitivity scores, and aperture errors in pixels and under a clip-median scale.
- `geometry.csv` with per-frame face, lip, and chin displacement in millimeters and pixels, the realized jaw angle difference, and neutral chin RMS.
- `dose_response_by_seed.csv` and `four_cells_by_seed.csv` with paired-frame counts and matched comparisons. Recovery is positive when perturbed training improves the same perturbed drive.
- `sen09_vs_sen01.csv` with paired differences per subject for the primary metrics when both sentences are in the run.
- Per-clip `visuals/` folders with synchronized high-dose comparisons, original audio where present, and reference-selected contact sheets.

The primary unit of analysis is the participant.

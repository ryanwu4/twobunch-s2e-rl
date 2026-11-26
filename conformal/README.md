# Conformal prediction: calibration data

Calibration datasets for conformal prediction on the two-bunch CNF surrogates: the deployed model (facet2-twobunch-cnf, bundle `c_b3_ema`) and the research MFFF models. Each dataset is a campaign of independent FACET2-S2E simulations, run by `datagen/injector_campaign.py` with a `design.calibration` block.

## Layout

| Path | What |
|---|---|
| `datasets/<name>/campaign.yaml` | The campaign config |
| `datasets/<name>/design_check.json` | Pre-launch check: physics equal to the model's training campaign, knob box equal to the model bundle, checkpoint sha256, manifest sha256 |
| `datasets/<name>/SHA256SUMS`, `datasheet.json` | Written by `finalize_dataset.py` when the campaign is done |
| `datasets/repro_check_<date>/result.json` | Training rows re-run with the calibration code; must match bit for bit |
| `results.jsonl`, `RESULTS.md` | Results log (below) |
| `scripts/` | `check_design.py`, `launch_campaign.sh` (old frame, env bmad-qpad-dev), `launch_campaign_energyfb.sh` (energy-feedback frame, env bmad-qpad-20261023-clean, memory-capped scope), `repro_check.py`, `finalize_dataset.py`, `make_query.py` (query campaigns at given points, see `ONBOARDING.md`) |
| `data/<name>/` | Simulation output (gitignored), at `/home/rwu4/photoinjector-rl/twobunch-s2e-rl/conformal/data/` |

## Making a dataset

1. Write `datasets/<name>/campaign.yaml`.
2. Run `check_design.py` and commit its `design_check.json`.
3. Launch the campaign and its reproduction check with `launch_campaign.sh` (or `launch_campaign_energyfb.sh` for the energy-feedback frame), which runs a worktree pinned to the given commit.
4. When the campaign is done, run `finalize_dataset.py`. It writes the checksums and the datasheet, which lists every failed row. `--freeze` then makes the data read-only, and `--verify` re-checks the checksums at any time.

## Queries

Campaigns at user-given points (`design.query`), simulated as the energy-feedback-frame training data, are made with `make_query.py` and launched with `launch_campaign_energyfb.sh`, which also runs from another user's clone, env copy and FACET2-S2E checkout. Set-up, conventions and the subtleties found in the fits: `ONBOARDING.md` at the repo root.

## Rules

- **Never used for training or model selection.** Every row is tagged `purpose: calibration`, and `surrogate/preprocess.py` refuses tagged campaigns unless `--calibration` (and `--data-root conformal/data`) is given.
- **Failed simulations are listed, not dropped.** How they count is decided with the method.

## Results log

- `results.jsonl` gets one line per evaluation of a model on calibration data. Each line records:
  - time;
  - model checkpoint sha256;
  - dataset;
  - rows used;
  - score definition;
  - α;
  - result path;
  - git commit.
- `RESULTS.md` holds the curated headline results.

## Datasets

| Name | Box | Rows | Planes saved | Status |
|---|---|---|---|---|
| `narrow_uniform_2026-11-06` | deployed model, `c_b3_ema` (37 knobs), iid uniform | 1000 | MFFF, XTCAVF, PENT | done 11-08 04:37, frozen: 1000 succeeded, 0 failed; witness reaches XTCAVF in 994 |
| `energyfb_uniform_2026-11-16` | energy-feedback-frame models (`xtcav25_l0b25_inj13f`, 35 inputs, MFFF output), iid uniform, right-side sextupoles = left + U(-300, 300) kG as in training, FF quads / correctors fixed as in training | 1000 | MFFF, XTCAVF, PENT | done 2026-11-17 01:09: 985 of 1000 rows succeeded, 15 failed (bunch lost at BC20 quads Q6E / Q1ER / Q3ER_1 in the CSR calculation, the same failure as stage 2c's 10; all 15 have both S1 sextupoles above mid-range); 20 % of successes have XTCAVF transmission < 0.99 (stage 2c 8 %); frozen, checksums verified |

`narrow_uniform_2026-11-06` ran in three launches, all from commit 1418d2e. The server crashed on 11-06 at ~21:20, and on 11-07 a reboot at ~22:18 stopped the campaign again. Before each resume, every injector beam with `injector_info.json` was checked: it loads, has more than 90 % of its particles and all values finite. Beams cut off mid-run were deleted and generated again. After the crash, one finished beam was re-run and matched bit for bit, apart from timings. The launch records are in `datasheet.json`. They differ only in pid and start time, except for `versions.ImpactTexe.path`: the first launch records the slac-rl copy and the later two the bmad-qpad-dev copy. The two paths are hard links to the same file (same sha256), and every launch ran the bmad-qpad-dev one. The path differs only because the record comes from `PATH`, while the run uses the copy beside `sys.executable`.

`energyfb_uniform_2026-11-16` uses the physics of `data/energyfb_stage2c_2026-11-12` key by key (Bmad 20261023, cavity energy feedback on the design reference, single pass, ISR fluctuations off, 320 CSR bins, FACET2-S2E `no-l1xf-wake` 49f8a63). Its `l0af_reference.json` is a copy of the stage-2 campaigns' (identical in every campaign since Stage F). The reproduction check `repro_check_2026-11-16` re-runs 4 rows of that campaign. Three match bit for bit. The golden-paired row differs by at most 8e-7 relative (`result.json`): stage 2c tracked it from the golden injector beam made by Stage F in env bmad-qpad-dev, and the beam the check generated in the clean env has identical positions and momenta but particle times differing in the last bit (up to 3e-24 s). Re-run from Stage F's beam file, the row matches bit for bit (`result_golden_row_on_stageF_beam.json`). The timing reference (`reference_mean_t_l0afend_s`) is identical in both, and the calibration rows have no golden-injector rows.

Its MFFF calibration table is `processed/cal_energyfb_uniform_2026-11-16_mfff_P4096_2026-11-17.h5` (+ `_norm.json`, `_truth.h5`; not in git), built on stageG-retrack 1e903c8 with the training tables' flags (`preprocess --subdir energyfb_uniform_2026-11-16 --data-root conformal/data --calibration --sweep-set xtcav25_l0b25_inj13f --treaty-point MFFF --transmission per_sample --P 4096`; truth: `scripts/build_truth_table_2026-10-21.py --treaty-point MFFF`, run from `conformal/` so its `data/` is `conformal/data`). 985 rows (the 985 successes), 970 with both bunches density-valid, 984 with a spacing; knob keys, bounds and scaling settings equal the training table's and the with2abc_tw512 model's. sha256: table 0dec3f4e…, truth 24c9f466…, norm 1ff01078….

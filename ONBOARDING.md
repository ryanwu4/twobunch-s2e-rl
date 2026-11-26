# Onboarding: querying the FACET-II two-bunch simulator (Impact-T + Bmad)

For Jessie (`jdong27` on `bend`) and her coding agent. This page walks through running new points through the same start-to-end simulation that made the training data of the energy-feedback-frame surrogates, giving full beams for conformal prediction. The setup is Ryan's (`rwu4`); he is happy to help with anything here, especially questions about the physics or the machine.

**Why the care about "the same simulator".** Query rows are most useful when they come from exactly the simulator the training rows came from: same code, lattice, binaries, settings and reference files. That simulator is deterministic, so this can be checked bit for bit, once (section 2.5). Edits to the code under `src/twobunch_s2e_rl/sim/`, the lattice, the env, or the campaign's physics keys would make a different simulator, whose rows no longer compare directly with training. If a change like that looks useful, it is worth talking it through with Ryan first.

## 1. Practical notes

1. **Your own copies.** Everything runs as `jdong27`, from your own clones and env copy under `/home/jdong27/s2e`. Files under `/home/rwu4` are only read (everything there is world-readable), so nothing of Ryan's is touched.
2. **CPU, one thread per worker.** The launcher sets `OMP_NUM_THREADS=1`. Every training row and the reproduction check ran single-threaded, and multi-threaded Bmad has not been checked for identical output, so it is simplest to leave it at one. No GPUs are needed (both are in use by Ryan's jobs).
3. **Sharing the box.** `bend` has 128 cores and 503 GB and is shared with other users. Up to 120 workers is fine when the box is free. A quick look before a launch shows whether it is:
   ```bash
   pgrep -u rwu4 -fa '[d]atagen.injector_campaign'; uptime; free -g
   ```
   (The brackets stop the pattern from matching the shell that runs it.) If Ryan has a campaign running (the first command prints something) or the load average is already high (above ~20), check with him on a worker count.
4. **Calibration data.** Query campaigns are written with `purpose: calibration`, and `surrogate/preprocess.py` keeps such campaigns out of training tables unless `--calibration` is given. That keeps them usable as held-out data: they are not meant for training or for choosing models (hyperparameters, checkpoints).
5. **Failed rows are kept.** A failed simulation is a row with `success: false`, and `finalize_dataset.py` lists it with its knobs. How failures enter the conformal method is an open choice, worth deciding together with Ryan.
6. **Editing scripts during a run.** Bash re-reads a script while it runs it, so editing a launcher or runner that a run is using can break that run. Copying it to a new file first avoids that.

## 2. One-time setup

All commands assume these variables. A coding agent's tool calls often start a fresh shell each time, so put them at the top of every command block (or in `~/.bashrc`).

```bash
S=/home/jdong27/s2e
ENV=$S/env
export TWOBUNCH_SIM_ENV=$ENV FACET2_S2E_ROOT=$S/FACET2-S2E
export PYTHONPATH=$S/twobunch-s2e-rl/src:$S/FACET2-S2E/src
```

`COMMIT` (section 2.4) and `NAME` (section 3.3) are set in the blocks that use them.

### 2.1 Clones (pinned)

```bash
mkdir -p $S && cd $S
git clone --branch dev/2026-10-13 https://github.com/ryanwu4/twobunch-s2e-rl.git
git clone --branch no-l1xf-wake https://github.com/ryanwu4/FACET2-S2E.git    # git-lfs fetches the golden beam
git clone https://github.com/ryanwu4/facet2-twobunch-cnf.git && git -C facet2-twobunch-cnf checkout v0.1.0
git -C FACET2-S2E rev-parse HEAD     # must print 49f8a63b3a0bcb2255b6ad61cb1d5ac807b0e784
sha256sum FACET2-S2E/beams/2024-10-14_Impact_TwoBunch/2024-10-14_TwoBunch.h5   # b8d48846...0ed4ef
```

- **FACET2-S2E** is slaclab's start-to-end repo, upstream `361671f`, plus two commits on Ryan's fork: no X-band wake on L1XF (that cavity is not installed on the machine), and a `tao.init` that the newer Bmad accepts. The launcher refuses to run unless this checkout is clean at `49f8a63`.
- **facet2-twobunch-cnf** is imported only for `twobunch_cnf.beam_io.split_bunches`. Tag `v0.1.0` has it.
- **twobunch-s2e-rl:** the launcher checks out a pinned worktree of whichever commit you name, so pulling later never changes a running campaign.

### 2.2 Env copy (exact binaries)

The training rows were made in Ryan's conda env `bmad-qpad-20261023-clean`. It holds Bmad 20261023, pytao 1.3.3, impact-t 3.1.4 (`ImpactTexe`), distgen 2.1.7, lume-impact 0.10.1 and openpmd-beamphysics 0.16.4, all from conda-forge, plus `OpenPMD_to_Bmad` 0.1.0 installed by pip from `github.com/ericcropp/OpenPMD_to_Bmad` at commit `57a36f1`. Rebuilding it from a package list can pull different builds, so the steps below pack Ryan's env and unpack the exact files:

```bash
python3 -m venv $S/cpvenv && $S/cpvenv/bin/pip install conda-pack
$S/cpvenv/bin/conda-pack -p /home/rwu4/miniconda3/envs/bmad-qpad-20261023-clean -o $S/env.tar
mkdir -p $ENV && tar -xf $S/env.tar -C $ENV && $ENV/bin/conda-unpack && rm $S/env.tar
echo $S/facet2-twobunch-cnf/src > $ENV/lib/python3.13/site-packages/twobunch_cnf_src.pth
```

- A plain `.tar` works. **Avoid `--format no-archive`:** on this env it silently stops after about 10k of 86k files and still exits 0.
- The last line repoints the env's path file from Ryan's working copy of facet2-twobunch-cnf to your pinned clone.
- About 13 GB; about 5 min.
- Check: `$ENV/bin/python -c "import twobunch_cnf, FACET2_S2E, pytao, impact, distgen"` runs without error.

### 2.3 Lingering (so a run survives logout inside its memory cap)

The launcher runs each campaign in a systemd user scope capped at 350 GB, so a memory overrun stops only that campaign and not the box. A user scope ends at logout unless lingering is on:

```bash
loginctl enable-linger jdong27 ; loginctl show-user jdong27 -p Linger
```

If that is refused (it may need an admin), the launcher runs without the cap and prints a note; runs then survive logout but have no memory limit. Memory per worker is modest (each worker process tracks one row and exits; the 2-worker test peaked at 1.9 GB in total). Without the cap, keeping to modest worker counts is the safer choice.

### 2.4 Commit to pin

```bash
COMMIT=$(git -C $S/twobunch-s2e-rl rev-parse HEAD)
```

Each launch checks out this commit in its own worktree. Resume a campaign with the commit it started with: it is the `git_hash` in `$S/data/$NAME/runs.jsonl`. The launcher refuses an argument that is not a commit.

### 2.5 Reproduction check (once, before any real query)

This re-runs 4 rows of the training campaign `energyfb_stage2c_2026-11-12`: a full-box injector row, an operating-region row with ±2 mm movers, a golden-injector row and a held-out row. It requires every number and every particle of the saved MFFF and XTCAVF beams to be bit-identical to Ryan's originals (stage 2c saved no PENT beams).

```bash
cd $S/twobunch-s2e-rl
COMMIT=$(git rev-parse HEAD)
$ENV/bin/python conformal/scripts/make_query.py --repro-check --name repro_check_jdong27 \
    --datasets-root $S/datasets --data-root $S/data --workers 4
conformal/scripts/launch_campaign_energyfb.sh $S/datasets/repro_check_jdong27 $COMMIT --workers 4
# ~35 min on a quiet box, longer under load (3 Impact-T beams, then 4 Bmad rows); progress in $S/data/repro_check_jdong27/run.log
$ENV/bin/python conformal/scripts/repro_check.py compare $S/datasets/repro_check_jdong27 \
    --source /home/rwu4/photoinjector-rl/twobunch-s2e-rl/data/energyfb_stage2c_2026-11-12
```

- **Pass:** `"pass": true` for all 4 rows (written to `$S/datasets/repro_check_jdong27/result.json`).
- **Anything else** means some part of the setup differs from the training simulator. Ryan can help find it from the `result.json`.
- Ryan's session ran this exact path on 2026-11-25 (packed env copy, clones of the fork and of v0.1.0, these scripts); see section 9.

## 3. Making a query

### 3.1 Points file

A `.csv` whose header is the 35 knob names below (exact strings, any column order), one row per point. A `.json` list of `{knob: value}` dicts also works. Start from the template, which has every name and one row at the baseline at full precision:

```bash
mkdir -p $S/points
$ENV/bin/python $S/twobunch-s2e-rl/conformal/scripts/make_query.py --template $S/points/template.csv
```

Two optional columns:
- `tag`: your label, kept in the row as `query_tag`.
- `linac_id`: sets the row's Bmad random seed, `seed·10007 + linac_id + 1`; the default is the row index. With ISR fluctuations off the seed does not change the output: two training rows re-run with other seeds came out bit-identical (section 9). Leave it at the default.

"Baseline" is the sweep set's operating point, not the box centre (`XTCAV25_PARAMS` / `L0B25_PARAMS` in `sweep_params.py`): L1 / L2 at the pilot centre, sextupoles at the 04-15 readbacks, L0B at its DAQ readback, Q6E nominal, LI19 quads at the campaign's fixed values, offsets and movers at 0. For the 13 injector knobs it is the golden 2024-10-14 beam's values. The table rounds baselines and rounds box edges inward. Exact baselines come from the template; exact bounds from:

```bash
$ENV/bin/python -c "from twobunch_s2e_rl.datagen.sweep_params import resolve_sweep_set as r; [print(k, lo, hi) for k, lo, hi in zip(*r('xtcav25_l0b25_inj13f')[:3])]"
```

 A point whose 13 injector knobs equal the baseline exactly reuses the golden beam and needs no Impact-T run.

The file needs all 35 knobs and nothing else; `make_query.py` stops with an error naming any missing or unknown knob. Full-precision values (`repr(float)`) work best: a rounded value is a slightly different point, which makes a new Impact-T beam and can land just outside the box. A point outside the training box, or outside the right-sextupole band, still runs; the row records those knobs under `outside_box` and a warning is printed. Rows with identical injector settings (the 13 injector knobs) share one Impact-T beam.

| Knob | Unit | Box low | Box high | Baseline | Meaning |
|---|---|---|---|---|---|
| `L1PhaseSet` | deg | −27.5 | −16.5 | −21.5 | L1 RF phase (0 = crest, negative = chirp for compression) |
| `L2PhaseSet` | deg | −52 | −26 | −39 | L2 **vector-sum** phase. LI11 is on crest and LI12–14 sit at the one phase that gives this sum (`l2_topology: split`) |
| `BC14EnergyOffset` | eV | −22.5e6 | 22.5e6 | 0 | offset of the BC14 energy feedback's target from the bend energy (±0.5 %) |
| `BC20EnergyOffset` | eV | −30e6 | 30e6 | 0 | the same for BC20 (±0.3 %) |
| `S1ELkG`, `S2ELkG`, `S3ELkG` | kG | 300 / −4400 / −2000 | 2300 / −1500 / −200 | 1400.0248 / −3199.927 / −1150.0273 | BC20 left sextupole strengths (baseline = 04-15 machine readbacks) |
| `S1ERkG`, `S2ERkG`, `S3ERkG` | kG | 0 / −4700 / −2300 | 2600 / −1200 / 100 | as left | right sextupoles; **training always had right = left ± 300** (band) |
| `Q19851kG`, `Q19871kG` | kG | −71.4153 / 37.3998 | −56.1121 / 47.5996 | −63.7637 / 42.4997 | LI19 launch quads (±12 %) |
| `S1EL_xOffset`, `S1EL_yOffset`, `S2EL_xOffset`, `S2EL_yOffset`, `S2ER_xOffset`, `S2ER_yOffset`, `S1ER_xOffset`, `S1ER_yOffset` | **m** | −0.002 | 0.002 | 0 | sextupole mover offsets |
| `Q6EkG` | kG | −149 | −141 | −142.271 | BC20 quad Q6E |
| `L0BPhaseSet` | deg | −17 | −10 | −13 | L0B phase (machine readback −13; old golden −15 "by eye") |
| `laser_timing_ps` | ps | −0.3 | 0.3 | 0 | common laser-to-RF timing, both pulses (+ = later) |
| `GUNF:rf_field_scale` | V/m scale | 48351266.93 | 48837209.30 | 48594238.11 | gun amplitude (±0.5 %) |
| `GUNF:theta0_deg` | deg | −61.2 | −60.2 | −60.7 | gun phase (Impact-T convention, see 7.8) |
| `distgen:t_dist:dists:d2:avg_t:value` | ps | 6.5 | 12 | 9 | **cathode delay** of the drive pulse after the witness pulse |
| `drive_fraction` | – | 0.64 | 0.80 | 0.75 | drive pulse **peak-height** weight, *not* the charge share (see 7.1) |
| `distgen:total_charge:value` | pC | 1400 | 2300 | 1600 | total charge leaving the cathode |
| `L0AF_phase_offset_deg` | deg | −0.25 | 0.25 | 0 | added to the pinned L0AF phase |
| `SOL10111:solenoid_field_scale` | – | −0.24862 | −0.23888 | −0.24375 | gun solenoid (negative; ±2 %) |
| `distgen:r_dist:sigma_xy:value` | mm | 1.4602 | 1.5198 | 1.49 | laser spot rms |
| `distgen:r_dist:truncation_radius:value` | mm | 2.4696 | 2.5704 | 2.52 | laser spot truncation |
| `distgen:start:MTE:value` | meV | 360 | 440 | 400 | cathode mean transverse energy |
| `distgen:t_dist:dists:d1:sigma_t:value` | ps | 1.1 | 2.3 | 1.17 | witness laser pulse rms length |
| `distgen:t_dist:dists:d2:sigma_t:value` | ps | 1.1 | 2.8 | 1.17 | drive laser pulse rms length |

**Held fixed in every row** (`make_query.py` adds them from the training rows; not settable):
- the final-focus quads and correctors at their pilot values: `Q5FFkG −72.19`, `Q4FFkG −81.25`, `Q3FFkG 99.23`, `XC1FFkG 0.072774`, `YC1FFkG 0.0849`, `YC2FFkG −0.039703`, `XC3FFkG 0.021586`;
- every other lattice setting at the 2024-10-14 two-bunch baseline (`FACET2-S2E/setLattice_configs/2024-10-14_twoBunch_baseline.yml`), with LI19 quads and asymmetric sextupoles as knobs (above);
- injector settings not in the table at the 2024-10-14 golden beam's values.

The final-focus settings only affect XTCAVF and PENT. The surrogates' output plane MFFF sits before them.

### 3.2 Training distribution is not the box

The surrogates were trained on the ~14.6k rows of `energyfb_stage1_2026-11-10` and `energyfb_stage2{a,b,c}_2026-11-12`, drawn as follows:

| Inputs | How training drew them |
|---|---|
| L1 / L2 | 50 % near the measured scans (L1 −26 … −19.5°; L2 −45 … −32° in stage 1, −47 … −34° in stage 2), 50 % over the whole box |
| Left sextupole strengths | 80 % near the 04-15 readbacks (S1EL 1000–1700, S2EL −3600 … −2800, S3EL −1300 … −1000 kG), 20 % whole box |
| Right sextupoles | always left + U(−300, 300) kG |
| Movers | 70 % within ±1 mm, 30 % within ±2 mm |
| L0B phase, BC14 / BC20 setpoints, LI19 quads, Q6E | whole box |
| Injector (per Impact-T beam) | half Latin hypercube over the whole box; half with five beam-shape inputs in the operating region (witness pulse 1.4–2.1 ps, drive pulse 1.8–2.5 ps, delay 7–11.5 ps, charge 1500–2250 pC, drive fraction 0.68–0.76) |
| Golden-injector rows | in each stage-2 batch, 22 % of the 3,200 rows were repeated at the golden injector (1.17 / 1.17 ps pulses, 9 ps, 1600 pC, fraction 0.75) with the same linac settings and seed: 2,112 rows, 14 % of all |

Consequences seen so far:
- In the uniform calibration set `energyfb_uniform_2026-11-16`, 99 % of rows have both sextupole strengths and movers wide, against 6 % of training rows. On that set the energy-feedback model's error bars on beam properties looked worse than `c_b3_ema`'s; on held-out training rows they are equal, so the difference was the draw. Analysis of 11-22: `/home/rwu4/photoinjector-rl/xtcav-gpsr-tuning/docs/stageG_latent_test.md`, "Why".
- Losses grow toward the box edges. In stage 1, 14 % of the ±2 mm mover rows ended below 99 % transmission at XTCAVF (failures included), against 6 % of the ±1 mm rows; with the sextupole strengths also wide, 20 % and 14 %. In the uniform set 15 of 1000 rows failed (bunch lost at BC20 quads in the CSR calculation, all with both S1 sextupoles above mid-range), and 20 % of the successes have XTCAVF transmission below 0.99, against 8 % in stage 2c.
- How exchangeable a query set is with any other set depends on how its points are drawn. A short note next to the points file on how they were drawn makes the datasets easier to compare later.

### 3.3 Make, launch, watch, stop, resume

```bash
cd $S/twobunch-s2e-rl
COMMIT=$(git rev-parse HEAD)
NAME=query_2026-12-01_a                # a new name for each campaign
$ENV/bin/python conformal/scripts/make_query.py --name $NAME --points $S/points/$NAME.csv \
    --datasets-root $S/datasets --data-root $S/data --workers 32
conformal/scripts/launch_campaign_energyfb.sh $S/datasets/$NAME $COMMIT --workers 32
```

- **What `make_query.py` writes:**
  - `$S/datasets/$NAME/` gets `campaign.yaml` (stage 2c's physics key by key, with only design, saved planes, purpose, name, output dir and workers changed), a copy of the points file, and `design_check.json` (checksums, Impact-T beams in total and still to generate, rows outside the box). Outside-box warnings are printed here, at make time.
  - `$S/data/$NAME/` gets `manifest.json` (one row per point), `l0af_reference.json` and the golden-injector beam (`beams/71fce9496db14636/`), both copied from stage 2c and not regenerated.
- **Cost** (one core each): an Impact-T beam takes 23 min on a quiet box and up to ~65 min when the box is full; a Bmad row 10–25 min. Each row's Bmad stage starts as soon as its beam exists. With 32 workers, 100 new points (100 beams) take about 2–5 h.
- **Watch:** `tail -f $S/data/$NAME/run.log` prints one line per beam and per row (`[impact] ok`, `[bmad 12/100] idx=00011 ok 1400s`).
- **Stop:** `kill $(cat $S/data/$NAME/run.pid)`. The driver then stops its workers (and their Impact-T runs), removes `RUNNING.lock` and logs `stopped by SIGTERM`; nothing is left within ~10 s. With a scope, `systemctl --user stop "conformal-$NAME-*"` (quoted) does the same. Check with `pgrep -g $(cat $S/data/$NAME/run.pid)`: it lists the campaign's process group (driver, workers, Impact-T) and prints nothing once it is stopped.
- **Resume** (the make line is not needed again; it refuses an existing name). Launch again on the commit the campaign started with, read from its first launch record, so a clone that has moved on does not mix code versions:
  ```bash
  cd $S/twobunch-s2e-rl
  NAME=query_2026-12-01_a
  COMMIT=$($ENV/bin/python -c 'import json,sys; print(json.loads(open(sys.argv[1]).readline())["git_hash"])' $S/data/$NAME/runs.jsonl)
  conformal/scripts/launch_campaign_energyfb.sh $S/datasets/$NAME $COMMIT --workers 32
  ```
  Only missing rows run, and finished Impact-T beams are reused. The driver refuses to resume if the data-defining config changed; it does not check the commit, which is why the line above reads it. Rows cut off by a stop run again from the start.
- **Leftovers of a stop:** an Impact-T run cut off by a stop leaves its working folder `beams/<key>/tmp*/` (its `fort.*` files, ~20 MB), and Bmad rows leave files in `scratch/`. A finished beam never keeps a `tmp*` folder, so once the campaign is done, and before finalizing, remove them with `rm -rf $S/data/$NAME/beams/*/tmp*`. Otherwise they end up in `SHA256SUMS`; scratch files are harmless.
- **Retry failed rows:** add `--retry-failed` (up to 3 attempts in total).
- **Not editable after launch:** the points. A new or changed point set is a new `NAME`.

### 3.4 Finish a campaign

```bash
cd $S/twobunch-s2e-rl
$ENV/bin/python conformal/scripts/finalize_dataset.py $S/datasets/$NAME            # SHA256SUMS + datasheet.json
$ENV/bin/python conformal/scripts/finalize_dataset.py $S/datasets/$NAME --freeze   # then read-only
$ENV/bin/python conformal/scripts/finalize_dataset.py $S/datasets/$NAME --verify   # re-check any time
```

The datasheet lists failed and missing rows, attempts, median timings and every launch's software versions. Two quirks:
- Its `impact_wall_s_median` counts the copied golden beam's original Stage F time even when no Impact-T ran.
- `runs.jsonl` records `distgen 0.0.0` (package metadata of a dev build); the conda package is distgen 2.1.7.

**MFFF table** in the format the surrogates read (4096 particles per bunch, the flags used for `energyfb_uniform_2026-11-16`). Tested on 2026-11-25 in the env copy:

```bash
cd $S && mkdir -p processed
$ENV/bin/python -m twobunch_s2e_rl.surrogate.preprocess --subdir $NAME --data-root $S/data --calibration \
    --sweep-set xtcav25_l0b25_inj13f --treaty-point MFFF --transmission per_sample --P 4096 \
    --out $S/processed/cal_${NAME}_mfff_P4096.h5
$ENV/bin/python $S/twobunch-s2e-rl/scripts/build_truth_table_2026-10-21.py \
    --table $S/processed/cal_${NAME}_mfff_P4096.h5 --treaty-point MFFF --workers 8
```

Run the truth script from `$S`: it reads `data/<campaign>/` relative to the working directory. Expect it to print `N / N rows with a spacing` (fewer only for rows that lost a bunch). From the wrong directory it does not fail: it writes NaN rows and prints `0 / N`.

## 4. Outputs

```
$S/data/$NAME/
  campaign.json          what was run: config, fixed settings, l0af reference, golden-beam checksum, git hashes
  l0af_reference.json    pinned L0AF phase (copied from stage 2c)
  manifest.json          the rows (knobs, linac_id, query_tag, outside_box)
  manifest_meta.json     config hash (resume guard);  runs.jsonl: one line per launch (versions, git state)
  sample_00000.json      one per row: knobs, success / error, injector record, specs at 19 elements
  sample_00000_MFFF.h5   full beams (openPMD-beamphysics ParticleGroup), also _XTCAVF.h5, _PENT.h5
  beams/<key>/           Impact-T beam at L0AFEND per distinct injector setting (+ injector_info.json)
  run.log, run.pid, scratch/;  RUNNING.lock while a launch runs
```

### 4.1 Row json

- **Inputs:** `knobs` holds the 35 inputs plus the 7 fixed final-focus settings; `linac_knobs` and `injector_settings` are the two halves.
- **Outcome:** `success`, `error` (traceback) and `attempts`.
- **Seed:** `bmad_random_seed`.
- **Injector record:**
  - `injector`: `cache_key`, `dt_l0afend_ps` (the arrival-time shift kept from the injector, 5.5), and `n_drive` / `n_witness`;
  - `injected_charge_nC`: `{drive, witness}`;
  - `n_in`: macroparticles into Bmad (50,000 at the cathode, fewer if some were lost in Impact-T).
- **Feedback records:** `energy_feedback` (targets, per-section scales and residuals before correction) and `l2_split` (the L2 phases used).
- **`specs[element]`**, at the 19 recorded elements: `ENDDL10`, `BL11356`, `BL14888`, `BEGBC20`, `IM2452`, `BL20_4`, `MFFF`, `XTCAVF`, `PENT`, `PR10571`, `BX0FBEG`, `BC11CBEG`, `ENDL2F`, `BEGBC14_1`, `ENDL3F_2`, `S1EL#1`, `S2EL#1`, `S2ER#1`, `S1ER#1`.

| Spec key | Definition |
|---|---|
| `transmission_total`, `n_live_total`, `n_live_drive`, `n_live_witness` | live macroparticles / `n_in`; counts per bunch |
| `sigma_z_rms_drive`, `_witness`, `_total` | **full rms** of z [m]: **the bunch-length standard** |
| `PDrive_norm_emit_x` (…`_y`, `PWitness_…`) | normalized emittance of the **90 % core**, `P.twiss(fraction=0.9)` [m]: **the emittance standard**. Not the full-beam `P['norm_emit_x']`, which is up to ~10× larger |
| `P…_emitSI90_x/y` | another emittance (virtual quad scan of 90 % smallest-interval sizes); not the standard |
| `P…_sigmaSI90_x/y/xp/yp/energy/z` | sigma implied by the smallest interval holding 90 % (Gaussian-equivalent); z from `t·3e8` |
| `P…_median_x/y/xp/yp/energy` | medians per bunch |
| `P…_zCentroid` | median of `t·3e8` [m] (note c = 3e8 here) |
| `bunchSpacing` | `PWitness_zCentroid − PDrive_zCentroid` [m]; computed from t, so positive = witness arrives later. The order can flip through the chicanes ("crossing") |
| `transverseCentroidOffset` | distance between the bunches' median (x, y) [m] |
| `P…_BMAG_x/y`, `…_sliced_BMAG_*` | against the golden Twiss; only at PR10571, BEGBC20, MFFF, PENT |
| `P…_charge_nC`, `charge_C`, `mean_energy_eV`, `mean_x_m`, `mean_y_m` | per bunch / whole beam |

**When a bunch is lost entirely,** only one weight is left. `getBeamSpecs` then reports the survivor as `PDrive_*` whichever bunch it is, and `split_bunches` returns it as the drive. In that case `n_live_drive` / `n_live_witness`, the per-bunch `sigma_z_rms_*`, `zCentroid`, `bunchSpacing` and `transverseCentroidOffset` are absent. To tell which bunch survived, match its weight against the two weights of the row's L0AFEND beam (`beams/<cache_key>/beam_L0AFEND.h5`). A fully lost beam has `n_live_total: 0`. A `specs_error` key means `getBeamSpecs` failed on a degenerate beam; the row still counts as tracked.

### 4.2 Beam files (the conventions everything downstream relies on)

- **Lost particles are removed** (Bmad status ≠ 1 dropped), so counts fall along the beamline.
- **Two bunches, told apart by weight.** Each macroparticle has weight 1.001·q (drive) or 0.999·q (witness): two unique weights, drive = the higher, ratio 1.002002. Split with `np.unique(P.weight)` or `twobunch_cnf.beam_io.split_bunches(P)` (returns `(drive, witness)`; witness `None` if only one weight is left, see 4.1).
- **The charge split lives in the particle counts,** not in the weights: distgen launches the two pulses with particle numbers proportional to their charges.
- **z and t:** `z = −c·(t − ⟨t⟩_w)` at each saved plane (weighted mean). `t` is absolute on Bmad's clock, so a head-tail order or an arrival shift is in `t`.
- **XTCAVF** is the exit of the transverse deflecting cavity with the streak **off**. MFFF is the surrogates' output plane. PENT depends on the fixed final-focus settings.
- **Identical inputs give an identical beam.** The cathode sampling is Hammersley (quasi-random, fixed by the settings) and ISR fluctuations are off. Re-running a point gives no replicate: the simulator has no run-to-run noise, and macroparticle shot noise is frozen per point.

## 5. The simulation set-up baked into every row (the "energy-feedback frame")

What the rows mean physically, and choices to know about when you read them. Each item was decided or found during the fits; the dates are when.

1. **Chain.** Cathode: distgen, two Gaussian laser pulses. Then Impact-T through gun, L0A and L0AF to L0AFEND (s = 4.127 m), with space charge, 50k particles, grid 64. Then Bmad/Tao on the FACET2-S2E lattice from L0AFEND to PENT: L0B, DL10, L1, BC11, L2, BC14, L3, BC20, final focus.
2. **Bmad 20261023.** Bmad 20250811 had a defect: its 1D CSR blew the beam up in BC20 whenever the beam and Tao's reference orbit did not coincide through the chicanes (found 11-10). Rows made on the old build in this frame are invalid past BEGBC20.
3. **Design energy reference (11-10).** L0B's lattice voltage is solved per row so that the reference momentum is 125 MeV at BX0FBEG, then 335 / 4500 / 10000 MeV at BC11 / BC14 / BC20. Bmad's reference otherwise starts at 64.0 MeV, while Impact-T delivers 68.2 MeV.
4. **Beam energy feedback ("cavity" mode).** Section by section (L0B → BX0FBEG, L1 → BC11CBEG, L2 → ENDL2F, L3 → ENDL3F_2), the tracked beam's mean momentum is put on the design energy plus the BC14 / BC20 setpoint offsets. This is done by scaling the cavities' `GRADIENT_ERR`; magnets and the reference stay at design. Without it, wakes leave the beam 1–2 % low in energy. The DAQ shows the machine's dispersive BPMs held at zero, so the beam sits at the bend energies there.
   - The feedback is one shot, not iterated. The residual is in the row's specs at those elements.
   - On energy, BC20 compresses the pair about 8× harder than in the old frame. Old-frame rows and models are a different simulator.
5. **Absolute arrival time.** Each injector beam keeps its ⟨t⟩ shift at L0AFEND relative to the golden-injector beam (`dt_l0afend_ps`; reference value in `campaign.json`). Laser timing and gun-phase changes therefore reach the linac as timing errors. That is why the golden beam and `l0af_reference.json` are copied, not regenerated.
6. **L0AF phase pinned** once at the golden gun settings (`l0af_reference.json`), so injector changes propagate instead of being re-phased away.
7. **ISR fluctuations off.** They are required with the feedback: Bmad builds its ISR maps along the wakeless reference orbit, which the feedback leaves ~1.4 % high at BC20 and loses at the Q1EL aperture. ISR adds only ~1e-5 energy spread at 10 GeV.
8. **CSR:** 1D, 320 bins. The x emittance at XTCAVF is converged only at ~640 bins, and 40 bins gives a third of it, so treat core emittances downstream of BC20 as resolution-limited. Space charge is off in Bmad.
9. **Wakes:** longitudinal and transverse on. The transverse coefficients are marked untrusted in the lattice; turning them off changed no fit image. No L1XF X-band wake (that cavity is not installed).
10. **Not modelled:** laser heater (off), microbunching, the charge lost before BC11 (4–12 % in the E331 shift; cause open, the BC11 collimators are suspected), apertures beyond the lattice's.
11. **Bunch tags** are assigned at emission (which pulse a particle most likely came from). Where the pulses overlap (short delays, long pulses) up to 8 % of the charge can be tagged to the wrong bunch (median 0.5 %).

## 6. Using these rows against the surrogates

- **Only the energy-feedback-frame models** (sweep set `xtcav25_l0b25_inj13f`, MFFF output) were trained on this simulator: `with2abc_tw512_long` (bundle `c_h_long_ema`) and its successors in `/home/rwu4/photoinjector-rl/twobunch-s2e-rl/trained/energyfb_stage1_mfff_*`.
- **The deployed `c_b3_ema` is not one of them.** It and the `narrow_uniform_2026-11-06` set come from the old frame (no energy feedback, Bmad 20250811), so these rows are not calibration data for it.
- **The current model.** Since 11-25 the incumbent is the retrain without the beam latent, `with2abc_tw512_long_nolatent` (bundle `xtcav-gpsr-tuning/models/c_h_long_nolatent_ema`). The latent had turned out to be a shortcut, and without it the 6D region score is at `c_b3_ema`'s level. The earlier `with2abc_tw512_long` (bundle `c_h_long_ema`) is kept unchanged. Background: `xtcav-gpsr-tuning/docs/stageG_latent_test.md`. Which model suits the paper is a good thing to settle with Ryan.
- **Compare like with like.** Use the 90 % core emittance and full-rms σz on both sides. Surrogate tables resample to 4096 particles per bunch, against 50k here; even on its training rows the core emittance has a 4–6 % particle-noise floor.
- **Charge share:** if your score uses per-bunch charge, apply the formula in 7.1 to the surrogate's inputs.

## 7. Subtleties found in the fits to machine data

From fitting streaked DTOTR2 images (the E300 shift of 04-15 and the E331 shift of 05-01) with the surrogate and checking in Bmad. The full register, with evidence and status for each of its 26 items, is `/home/rwu4/photoinjector-rl/lab-notebook/claude/analyses/2026-11-18_fit-assumptions-register.md`. Most of these matter only if you connect rows to the machine. Items 1, 2 and 12 matter for any use.

1. **`drive_fraction` is not the charge share.** distgen normalizes each pulse by its peak, so the drive's share of the charge is `f·σd / (f·σd + (1−f)·σw)`, with σd, σw the drive and witness pulse lengths. Example: 0.78 at f = 0.75 with 2.24 / 1.86 ps. The fits' model used f itself until 11-24, and at E300 that defect was the whole Bmad-vs-fit gap.
2. **Pulse lengths move the charge split too** (through the same formula). Matched to the injector TCAV lengths: E331 witness / drive 1.86 / 2.24 ps, E300 1.56 / 2.15 ps.
3. **Delays.** The logbook's "separation" labels are Schottky phases (0.9726 ps per S-band degree), not cathode delays. The fits use E331 delays of 8.16 / 7.16 / 9.16 ps, from one injector-TCAV image and the delay stage at 1 ps per unit. Still partly open: the calibration applied to that image (400 or 455.8 µm/deg) is not recorded.
4. **L1.**
   - Machine readback: `KLYS:LI11:{11,21}:FB:FAST_PACT` (0 = crest). Fitted session offsets are +0.5 … +0.7° (E331) and +1.6 … +1.8° (E300).
   - Klystron phases drift by single-digit degrees per hour, and feedbacks hold the cavities.
   - The witness bunch length is mostly an L1 reading: BC11 sets most of its compression.
5. **L2.**
   - The model's `L2PhaseSet` is a vector-sum phase. The machine's L2 scan moves only LI12–14 (27 klystrons, 5 fixed): 0.88–0.89 model degrees per scan degree for a uniform phase, 0.84–0.87 read as the vector sum. The fits' scan gains have a median of 0.82.
   - The BC14 bunch-length monitor's peak: E331 fits put it at model L2 −31.5°, on the simulation's drive minimum. E300 fits put it at −34.7°, 2.5° from that minimum (open).
   - The recorded L2 phase drifted about 5°/h against the bunch-length peak on 05-01.
6. **BC14 / BC20 setpoint offsets** are feedback-target errors, not RF amplitude errors. The images cannot measure them.
7. **BC20 sextupoles and movers.**
   - The machine's mover setpoints are relative, with no absolute zero, and their sign against the model's offsets is unconfirmed.
   - Sextupole vertical offsets put vertical dispersion on the screen (several mm of dispersion per mm of offset).
   - The S2 x movers move the x-vs-energy bend strongly (83–164 µm per 100 µm).
   - Fitted S1EL sits at 890–980 kG, near the 5th percentile of training.
8. **Gun phase.** Operators run the gun 20° from the witness's extinction. The model's −60.7° is a different convention, and the mapping is inferred, not known. The surrogate's gun-phase range is only ±0.5°.
9. **Energy axis at the screen.** DTOTR2's dispersion was never measured (59.31 mm is nominal). Fits reach 44–47 mm through sextupole y offsets and correctors.
10. **Final-focus correctors.** Fits centre them on 0 ± 0.015 kG·m, while training holds them at the pilot values above. PENT and XTCAVF-to-screen beams depend on this; MFFF does not.
11. **Data conventions.**
    - Bunch-length monitor (BLEN) levels are never comparable across runs or sessions; only within-run changes are.
    - The E331 TCAV sign pairing is reversed relative to E300.
    - In the fits' image figures, the fit's "+" TCAV sign is the camera's TCAV −90° setting (`xtcav-gpsr-tuning/docs/stageD3_log.md`, 11-02).
12. **Horizontal phase space inside the bunches (open, 11-25).**
    - At the E331 states Bmad tracks a bend of x along z about as large as the witness is long. The surrogate has about two thirds of it, and Bmad itself is closer to the measured images without it.
    - This is most of the surrogate-vs-Bmad gap at E331: image distance 0.39, falling to 0.17 when both get the same horizontal phase space.
    - Expect x–z correlations to be the surrogate's weakest beam property, worst at strong compression.
13. **TCAV-off images (11-25).** The measured beam bends less in x over energy than Bmad's at the fitted states (~120 µm rms against 160–180). The fits' earlier row correction hid this; since 11-25 Ryan has decided on no row correction for either day, and E300 refitted that way matches the measured bend.

## 8. Talking to Ryan

Ryan knows the machine side and the history behind most of the choices above, so these are good to bring to him, ideally with what you found:
- machine-state or machine-to-model questions (anything in section 7);
- which surrogate to calibrate;
- how failed rows should count;
- worker counts when the box is busy;
- anything that seems to need a physics or code change.

## 9. Verified on 2026-11-25

Ryan's session ran section 2 end to end as a stand-in user, in `/home/rwu4/query_setup_test_2026-11-25`: packed env copy, fresh clones of the fork (`no-l1xf-wake`), facet2-twobunch-cnf v0.1.0 and this branch, and the scripts above.
- **Reproduction check:** all 4 rows bit-identical to stage 2c (specs at all 19 elements, every dataset of the MFFF and XTCAVF beams). That includes the golden-injector row, which on 11-16 differed in the last bit because the golden beam had been regenerated; it is now copied. 0.55 h with 4 workers.
- **2-point query** (`make_query.py` from a csv): a golden-injector training row and its paired partner, run with default `linac_id`s, i.e. other Bmad seeds than in training. Both came out bit-identical to the training rows, including the partner's Impact-T beam, regenerated in the env copy. So the Bmad seed does not affect the output in this setup.
- **Output conventions of section 4.2** checked on those beams: two weights with ratio 1.002002, only live particles, `z = −c(t − ⟨t⟩_w)` exactly.
- **MFFF table recipe of 3.4** run on that query in the env copy (table, norm file and truth table written).
- **Stop and resume:** a running query (one Impact-T beam in progress) was stopped with `kill` of the driver, resumed with the same command, then stopped with `systemctl --user stop`. Both times nothing was left in its process group and the lock was removed.
- **Independent dry run:** a separate agent followed this page literally (as `rwu4`, in its own directory, cloning from GitHub) and got the same results: reproduction check passed, and a 3-point query ran 3/3, including one point outside the box. The page was then corrected where it was wrong or unclear: exact values and the template, the stop procedure, shell variables, cross-references, the MFFF table commands, and several statements in sections 3.2, 5 and 7.
- **Not tested as `jdong27`:** whether `loginctl enable-linger` is allowed for her, and the launcher's path without a memory cap. Every file this page reads under `/home/rwu4` is world-readable.

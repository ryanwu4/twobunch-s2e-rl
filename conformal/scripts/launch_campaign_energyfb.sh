#!/usr/bin/env bash
# Launch (or resume) a calibration / query campaign in the energy-feedback frame, with the generator pinned at COMMIT
# (detached worktree), on the stage-2 generation's set-up (xtcav-gpsr-tuning scripts/stageG_campaign_run_cleanenv.sh):
# env bmad-qpad-20261023-clean (Bmad 20261023, pytao 1.3.3, its own ImpactTexe) and FACET2-S2E at no-l1xf-wake 49f8a63.
# The campaign runs in its own systemd scope capped at MEMORY_MAX (default 350G), so a memory overrun stops only it;
# without lingering (loginctl) a user scope would end at logout, so then it runs without the cap.
# Logs go to the campaign's output_dir (run.log, run.pid).
#   conformal/scripts/launch_campaign_energyfb.sh conformal/datasets/<name> <commit> [extra injector_campaign args]
# Other users (ONBOARDING.md) point it at their own copies:
#   TWOBUNCH_SIM_ENV=<env prefix>  FACET2_S2E_ROOT=<FACET2-S2E checkout at 49f8a63>  (repo = the clone holding this script)
set -euo pipefail
DS=$(realpath "$1"); SHA=$2; shift 2
HERE=$(dirname "$(realpath "$0")")
REPO=$(dirname "$(git -C "$HERE" rev-parse --path-format=absolute --git-common-dir)")
ENV=${TWOBUNCH_SIM_ENV:-/home/rwu4/miniconda3/envs/bmad-qpad-20261023-clean}
F2=${FACET2_S2E_ROOT:-$REPO/.worktrees/FACET2-S2E_361671f_noL1XFwake}
F2_SHA=49f8a63b3a0bcb2255b6ad61cb1d5ac807b0e784
if [ "$(git -C "$F2" rev-parse HEAD)" != "$F2_SHA" ] || [ -n "$(git -C "$F2" status --porcelain)" ]; then
  echo "FACET2-S2E checkout $F2 is not clean at $F2_SHA"; exit 1
fi
SHA=$(git -C "$REPO" rev-parse --verify "$SHA^{commit}")
WT=$REPO/.worktrees/conformal_run_${SHA:0:10}
[ -d "$WT" ] || git -C "$REPO" worktree add --detach "$WT" "$SHA"
OUT=$("$ENV/bin/python" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['output_dir'])" "$DS/campaign.yaml")
mkdir -p "$OUT"
cd "$WT"
ulimit -s unlimited
export FACET2_S2E_ROOT=$F2 PATH=$ENV/bin:$PATH PYTHONPATH=$WT/src:$F2/src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SCOPE=()
if [ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" = yes ]; then
  SCOPE=(systemd-run --user --scope --quiet --unit="conformal-$(basename "$OUT")-$(date +%m%d-%H%M)"
         -p MemoryMax="${MEMORY_MAX:-350G}" -p MemorySwapMax=0)
else
  echo "no lingering for $USER: running without the memory-capped scope (loginctl enable-linger to get it)"
fi
nohup setsid "${SCOPE[@]}" nice -n 10 "$ENV/bin/python" -u -m twobunch_s2e_rl.datagen.injector_campaign \
  "$DS/campaign.yaml" "$@" >> "$OUT/run.log" 2>&1 &
echo $! > "$OUT/run.pid"
echo "launched pid $(cat "$OUT/run.pid") from $WT"

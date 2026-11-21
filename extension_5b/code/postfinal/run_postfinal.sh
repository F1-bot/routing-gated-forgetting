#!/usr/bin/env bash
# Post-final chain (exploratory MI300X extension, outside the registered study), tmux window rgf:postfinal:
#   1. per-window evaluations of the 10 stage-2 exports and the 6 stage-1 models   (run_windows.sh pre)
#   2. stage C from the 5B bases in the isolated code copy, then slim exports       (run_stageC5b.sh)
#   3. per-window evaluations of the 6 new models                                    (run_windows.sh longctx_c5b)
#   4. protected-file manifest after the work, compared with the one taken before    (manifest_protected.py)
# GPU work runs one step at a time; each step runs even if the one before failed. Exit codes in
# /rgf/state/postfinal_*_exit; all GPU work must end by 2026-11-23T06:00Z (deadlines inside the steps).
cd /rgf/code/rgf_code || exit 1
t() { echo "[$(date -u +%FT%TZ)] $*"; }
t "postfinal chain start"
bash /rgf/state/run_windows.sh pre --deadline 2026-11-23T06:00:00Z; rc=$?
echo "W_PRE_EXIT=$rc" > /rgf/state/postfinal_windows_pre_exit; t "windows pre exit $rc"
bash /rgf/state/run_stageC5b.sh --cap-h 3.5 --deadline 2026-11-23T05:30:00Z; rc=$?
echo "C5B_EXIT=$rc" > /rgf/state/postfinal_stageC5b_exit; t "stage C5b exit $rc"
bash /rgf/state/run_windows.sh longctx_c5b --deadline 2026-11-23T06:00:00Z; rc=$?
echo "W_C5B_EXIT=$rc" > /rgf/state/postfinal_windows_c5b_exit; t "windows longctx_c5b exit $rc"
t "GPU work of the chain finished"
/usr/bin/python3 /rgf/state/manifest_protected.py snap after; rc=$?
/usr/bin/python3 /rgf/state/manifest_protected.py compare before after; rc2=$?
echo "MANIFEST_EXIT=$rc COMPARE_EXIT=$rc2" > /rgf/state/postfinal_manifest_exit; t "manifest after exit $rc, compare exit $rc2"
date -u +%FT%TZ > /rgf/state/postfinal.done
t "postfinal chain done"

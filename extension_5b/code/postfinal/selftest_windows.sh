#!/usr/bin/env bash
# Self-test of tools_mi300x/eval_windows.py against eval_ckpt.py on short runs (same environment, same arguments).
set -uo pipefail
. /rgf/code/rgf_code/scripts/common.sh
cd "$RGF_CODE" || exit 1
O=/rgf/results/windows/selftest; L=/rgf/results/logs/windows; mkdir -p "$O" "$L"
E4="env -u DCLM_ROPE_BASE -u DCLM_BLOCK_SIZE -u DCLM_DATA_PATH -u DCLM_INIT_CHECKPOINT -u DCLM_RUN_SUFFIX NESTOR_PROJECT_ROOT=$RGF_CODE NESTOR_GATHERED_VARLEN=0 NESTOR_ATTN_PACKED_VARLEN=0 NESTOR_TRITON_PACKED_ATTN=0"
EL="env -u DCLM_DATA_PATH -u DCLM_INIT_CHECKPOINT -u DCLM_RUN_SUFFIX -u NESTOR_GATHERED_CAP_BUCKET DCLM_NUM_WORKERS=0 NESTOR_GATHERED_VARLEN=0 NESTOR_ATTN_PACKED_VARLEN=0 NESTOR_TRITON_PACKED_ATTN=0 DCLM_BLOCK_SIZE=8192 DCLM_ROPE_BASE=500000"
V10=/rgf/data/dclm/dclm_val10.bin; LV=$RGF_CODE/data/longctx/dclm_longdoc_ge8192_val.bin
for m in moe nestor; do
  ck=/rgf/results/export/${m}_100m_lt5b_final_slim.pt
  $E4 $PY tools_mi300x/eval_windows.py ${m}_100m $ck $V10 --block 4096 --max-tokens 40950 --out $O/${m}_final_val10_10win.json > $L/selftest_ew_$m.log 2>&1 &
  $E4 $PY eval_ckpt.py ${m}_100m $ck $V10 --block 4096 --max-tokens 40950 > $L/selftest_ec_$m.log 2>&1 &
done
ck=/rgf/results/export_stage1/moe_100m_ext8192_equal_tokens_m4_final_slim.pt
$EL $PY tools_mi300x/eval_windows.py moe_100m $ck $LV --block 8192 --max-tokens 2000000 --first-per-doc --docs 3 --out $O/moe_ext8192_3docs.json > $L/selftest_ew_long.log 2>&1 &
$EL $PY eval_ckpt.py moe_100m $ck $LV --block 8192 --max-tokens 2000000 --first-per-doc --docs 3 > $L/selftest_ec_long.log 2>&1 &
wait
echo SELFTEST_DONE

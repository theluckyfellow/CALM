#!/usr/bin/env bash
# train_qlora_pod.sh — runs ON a RunPod CUDA pod (pytorch template), QLoRA
# fine-tuning Gemma-4 E4B on the CALM assembly corpus.
#
# Everything it writes to /workspace/out/ is readable off-pod via the network
# volume's S3 API — that's the telemetry + artifact channel (no creds on pod).
# Ends with `sleep infinity` so the container never exits (RunPod restart-loops
# exited pods); terminate on the DONE/FAILED sentinel or a hard deadline.
#
# Expects rsynced into /workspace beforehand:
#   train.jsonl  val.jsonl  train_qlora.py
set -uo pipefail
cd /workspace
mkdir -p out
: > out/STATUS; echo "START $(date -u)" > out/STATUS
fail() { echo "FAILED: $*" | tee -a out/STATUS; touch out/FAILED; echo "--- sleeping for inspection ---"; sleep infinity; }

echo "── inputs ──" | tee -a out/STATUS
[ -f train.jsonl ] || fail "train.jsonl missing (rsync it first)"
[ -f val.jsonl ] || fail "val.jsonl missing"
[ -f train_qlora.py ] || fail "train_qlora.py missing"
wc -l train.jsonl val.jsonl >> out/STATUS

echo "── deps ──" | tee -a out/STATUS
pip install -q unsloth trl datasets >> out/deps.log 2>&1 || fail "pip deps"
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" > out/env.txt 2>&1
python -c "import unsloth, trl; print('unsloth', unsloth.__version__, 'trl', trl.__version__)" >> out/env.txt 2>&1
cat out/env.txt >> out/STATUS

# gemma-4 weights may be gated on the google/ org; the unsloth mirror usually
# is not. If the load fails with 401/403, set HF_TOKEN on the pod and rerun.
echo "── train ──" | tee -a out/STATUS
# Best-effort first run: if the unsloth/trl APIs drifted, this fails within
# minutes and out/train.log says exactly how — cheap iteration, no wasted
# GPU-hours.
set +e
python train_qlora.py > out/train.log 2>&1
TRAIN_RC=$?
set -e
echo "train rc=$TRAIN_RC" >> out/STATUS
[ $TRAIN_RC -ne 0 ] && fail "training exited $TRAIN_RC (see out/train.log)"

ls -la out out/adapter out/merged >> out/STATUS 2>&1
echo "DONE $(date -u)" | tee -a out/STATUS
touch out/DONE
echo "── artifacts ready; sleeping for pickup ──"
sleep infinity

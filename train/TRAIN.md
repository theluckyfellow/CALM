# CALM assembly fine-tune (Gemma-4 E4B QLoRA)

Goal: an E4B that writes GNU-as x86-64 assembly well enough that CALM stops
leaning on the repair loop — and runs fast in its own llama.cpp instance so
CALM stops queueing behind the 12B.

**Hard rule: training never happens on the laptop.** Consumer AMD iGPUs have
no ROCm, and the machine has other full-time jobs. Training runs on a rented
RunPod GPU; the local machine generates the corpus and evaluates the result.

## 1. Corpus

**The built dataset is committed** (`train.jsonl` / `val.jsonl`, MIT like
everything here) so you can fine-tune without rebuilding anything. Rebuild
only to extend it or to re-target another machine — the system prompt baked
into each example comes from the machine `build_corpus.py` runs on.

- `specs/*.json` — LLM-written micro-program batches (Sonnet/Opus subagents).
  Two shapes: `{"c": ...}` items (C source; assembly is derived via `gcc -S`)
  and `{"asm": ...}` items (hand-written `_start` syscall programs with
  `expected_stdout`).
- `python3 build_corpus.py` — validates every item by actually building and
  running it (C output vs rebuilt-assembly output must match byte-for-byte;
  run twice to reject nondeterminism), then writes `train.jsonl` / `val.jsonl`
  with CALM's exact runtime system prompt. Drops + reasons: `corpus_report.txt`.
- To grow the corpus: add more spec batches (new themes, harder programs,
  repair-pair examples are a future extension), rerun `build_corpus.py`.

## 2. Pod

- GPU: one 24 GB card is plenty (RTX 4090 ≈ $0.35–0.70/hr on RunPod;
  A5000 works). E4B QLoRA fits far under 24 GB.
- Template: RunPod PyTorch (CUDA), with a network volume mounted at
  `/workspace` (its S3 API is the artifact/telemetry channel, same as the
  voice fine-tune).
- Expected wall clock for ~500 examples × 3 epochs: well under an hour.
  Budget ≈ $1–3 per experiment.

## 3. Run

```bash
# from CALM/train/ — pod id from the RunPod console
rsync -e "ssh -p <port>" train.jsonl val.jsonl train_qlora.py train_qlora_pod.sh root@<pod-ip>:/workspace/
ssh -p <port> root@<pod-ip> "cd /workspace && nohup bash train_qlora_pod.sh &"
# watch: out/STATUS, then out/train.log; DONE / FAILED sentinels as usual
```

Knobs (env vars for `train_qlora.py`): `MODEL_ID` (default
`unsloth/gemma-4-E4B-it`; set `HF_TOKEN` if the weights are gated),
`EPOCHS=3`, `LR=2e-4`, `MAX_SEQ=4096`, `LORA_RANK=16`.

First run is expected to need one or two small script fixes (unsloth/trl API
drift) — failures land in `out/train.log` within minutes, before meaningful
GPU spend.

## 4. Artifacts back home

```bash
rsync -e "ssh -p <port>" root@<pod-ip>:/workspace/out/*.gguf ~/models/
rsync -re "ssh -p <port>" root@<pod-ip>:/workspace/out/adapter ~/models/e4b-asm-adapter/
```

## 5. Serve + point CALM at it

CPU-only llama.cpp instance so it never touches the 780M (E4B is small enough
to decode usably on CPU):

```bash
~/llama.cpp/build/bin/llama-server -m ~/models/<merged>.gguf \
  --host 127.0.0.1 --port 8083 -c 16384 --threads 8
CALM_URL=http://127.0.0.1:8083/v1 ./calm "fizzbuzz" --run
```

## 6. Evaluate

CALM itself is the benchmark. Run a fixed prompt list against base-12B vs
tuned-E4B and compare: first-attempt build rate, attempts-to-success, wall
clock. (The corpus val split only measures loss; the build rate is what
actually matters.)

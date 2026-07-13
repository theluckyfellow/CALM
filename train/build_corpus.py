#!/usr/bin/env python3
"""build_corpus.py — turn spec batches into a QLoRA corpus whose bytes match
what CALM sends at inference.

Reads specs/*.json (LLM-written micro-programs: C, or _start assembly), and
proves every item real on THIS machine before it may teach anything:
  C items   — must compile, run deterministically (run twice, compare), and
              their gcc -S assembly must rebuild through CALM's own Assembler
              into a binary with byte-identical output.
  asm items — must assemble through CALM's Assembler and reproduce their
              expected stdout / exit code exactly.
Survivors become {"messages":[system,user,assistant]} lines using CALM's
exact runtime system prompt (imported from ../compiler.py — same
format-match lesson as dream/train_prep.py).

In:  specs/*.json
Out: train.jsonl, val.jsonl, corpus_report.txt
Run: python3 build_corpus.py
"""

import json
import random
import subprocess
import sys
from pathlib import Path

TRAIN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAIN_DIR.parent))

from assembler import Assembler
from compiler import SYSTEM_PROMPT
from machine import Machine

SPEC_DIR = TRAIN_DIR / "specs"
BUILD_DIR = TRAIN_DIR / ".build"
OUT_TRAIN = TRAIN_DIR / "train.jsonl"
OUT_VAL = TRAIN_DIR / "val.jsonl"
REPORT = TRAIN_DIR / "corpus_report.txt"

GCC_FLAGS = ["-O1", "-std=c99"]
RUN_TIMEOUT_SECONDS = 5
MAX_ASM_CHARS = 12000     # keeps examples inside the pod's 4096-token window
VAL_FRACTION = 0.05
SEED = 7


def main():
    machine = Machine()
    problems = machine.check()
    if problems:
        sys.exit("\n".join(f"build_corpus: {p}" for p in problems))
    assembler = Assembler(machine)
    system_prompt = SYSTEM_PROMPT.format(target=machine.describe(), conventions=machine.conventions())

    BUILD_DIR.mkdir(exist_ok=True)
    examples = []
    drops = {}
    seen_descriptions = set()

    for spec_path in sorted(SPEC_DIR.glob("*.json")):
        batch = json.loads(spec_path.read_text())
        for item in batch.get("items", []):
            label = f"{spec_path.stem}/{item.get('id', '?')}"
            normalized = " ".join(item.get("description", "").lower().split())
            if not normalized:
                drop(drops, "empty description", label)
                continue
            if normalized in seen_descriptions:
                drop(drops, "duplicate description", label)
                continue
            if "c" in item:
                asm, reason = validate_c(item, machine, assembler)
            elif "asm" in item:
                asm, reason = validate_asm(item, assembler)
            else:
                asm, reason = None, "no c or asm field"
            if reason:
                drop(drops, reason, label)
                continue
            seen_descriptions.add(normalized)
            examples.append({
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": item["description"]},
                    {"role": "assistant", "content": f"```asm\n{asm}\n```"},
                ],
                "meta": {"id": item.get("id"), "batch": spec_path.stem},
            })

    random.Random(SEED).shuffle(examples)
    val_count = max(1, int(len(examples) * VAL_FRACTION)) if examples else 0
    write_jsonl(OUT_VAL, examples[:val_count])
    write_jsonl(OUT_TRAIN, examples[val_count:])
    write_report(examples, val_count, drops)


def validate_c(item, machine, assembler):
    """C spec -> verified assembly text, or (None, drop reason)."""
    c_path = BUILD_DIR / "prog.c"
    c_binary = BUILD_DIR / "prog_c"
    raw_s = BUILD_DIR / "raw.s"
    clean_s = BUILD_DIR / "prog.s"
    asm_binary = BUILD_DIR / "prog_asm"
    c_path.write_text(item["c"] + "\n")

    compile_c = subprocess.run(
        [machine.c_compiler_path, *GCC_FLAGS, str(c_path), "-o", str(c_binary)],
        capture_output=True, text=True,
    )
    if compile_c.returncode != 0:
        return None, "c does not compile"
    first = run_binary(c_binary, item.get("stdin"))
    second = run_binary(c_binary, item.get("stdin"))
    if first is None or first[0] != 0:
        return None, "c binary failed or timed out"
    if first != second:
        return None, "nondeterministic output"

    emit_s = subprocess.run(
        [machine.c_compiler_path, *GCC_FLAGS, "-S", str(c_path), "-o", str(raw_s)],
        capture_output=True, text=True,
    )
    if emit_s.returncode != 0:
        return None, "gcc -S failed"
    asm = clean_assembly(raw_s.read_text())
    if len(asm) > MAX_ASM_CHARS:
        return None, "assembly too long"

    clean_s.write_text(asm + "\n")
    ok, _ = assembler.assemble(clean_s, asm_binary)
    if not ok:
        return None, "cleaned assembly does not build"
    rebuilt = run_binary(asm_binary, item.get("stdin"))
    if rebuilt != first:
        return None, "assembly output mismatch"
    return asm, None


def validate_asm(item, assembler):
    """Hand-written asm spec -> verified assembly text, or (None, drop reason)."""
    asm = item["asm"].strip()
    if len(asm) > MAX_ASM_CHARS:
        return None, "assembly too long"
    source = BUILD_DIR / "hand.s"
    binary = BUILD_DIR / "hand_bin"
    source.write_text(asm + "\n")
    ok, _ = assembler.assemble(source, binary)
    if not ok:
        return None, "asm does not build"
    result = run_binary(binary, item.get("stdin"))
    if result is None:
        return None, "asm binary crashed or timed out"
    expected = (item.get("expected_exit", 0), item.get("expected_stdout", ""))
    if result != expected:
        return None, "asm output mismatch"
    return asm, None


def run_binary(path, stdin_text):
    """Run a built binary; (exit_code, stdout), or None on crash/timeout."""
    try:
        completed = subprocess.run(
            [str(path)], input=stdin_text or "", capture_output=True,
            text=True, timeout=RUN_TIMEOUT_SECONDS, cwd=str(BUILD_DIR),
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    return completed.returncode, completed.stdout


def clean_assembly(text):
    """Strip .cfi_*/.ident noise; the result must still build (and is re-proven)."""
    kept = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(".cfi_") or stripped.startswith(".ident"):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def drop(drops, reason, label):
    drops.setdefault(reason, []).append(label)


def write_jsonl(path, rows):
    with open(path, "w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")


def write_report(examples, val_count, drops):
    lines = [f"kept {len(examples)} examples ({len(examples) - val_count} train / {val_count} val)"]
    batches = {}
    for example in examples:
        batches[example["meta"]["batch"]] = batches.get(example["meta"]["batch"], 0) + 1
    for batch, count in sorted(batches.items()):
        lines.append(f"  {batch}: {count}")
    dropped = sum(len(labels) for labels in drops.values())
    lines.append(f"dropped {dropped}:")
    for reason, labels in sorted(drops.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"  {len(labels):4d}  {reason}  (e.g. {labels[0]})")
    report = "\n".join(lines)
    REPORT.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

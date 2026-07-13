<p align="center">
  <img src="logo.svg" alt="A banana peel, lying in wait" width="170">
</p>

<h1 align="center">CALM</h1>
<p align="center"><em>one step from machine code</em></p>
<p align="center">A deeply unserious tool chain that produces completely real machine code.</p>

**CALM** is the **CALM Assembly Language Model** tool chain. (Yes, the logo is a banana peel.)

Language in, machine code out. You describe a program — pseudo code, a
sentence, whatever — and a local LLM "compiles" it straight to assembly for
*your* CPU. CALM assembles and links it, and if the build breaks, it feeds
the real assembler errors back to the model until the binary links. No C in
the middle. No IR. Just vibes and machine code.

```
$ ./calm "print the first 20 fibonacci numbers" -o fib
calm: target  x86_64 Linux, GNU assembler using AT&T syntax ...
calm: model   qwen2.5-coder:7b via Ollama at http://127.0.0.1:11434/v1
calm: compiling ...
        ... assembly streams by ...
calm: built ./fib (assembly kept at fib.s)
$ ./fib
```

## Quick start (Ollama)

```bash
ollama pull qwen2.5-coder:7b     # or any model you like
git clone https://github.com/theluckyfellow/CALM && cd CALM
./calm "say hello, then count down from 10" --run
```

That's it. CALM auto-detects a running **Ollama**, **llama.cpp**,
**LM Studio**, or **vLLM** server and uses the first model it lists. Name a
specific one with `--model`.

## Requirements

- Python 3 — standard library only, nothing to `pip install`
- A C compiler (`gcc` or `clang`) — it assembles and links the generated code
- Any OpenAI-compatible model server, local or cloud
- Linux or macOS (Windows: use WSL)

## Usage

```bash
./calm "reverse whatever comes in on stdin" -o rev
./calm -f idea.txt -o idea               # pseudo code from a file
echo "print a 12x12 times table" | ./calm
./calm "fizzbuzz" --model llama3.2 --run
```

The generated assembly is always kept next to the binary (`fib.s`) so you
can read what the model actually wrote. You should. See below.

## Flags & environment

| flag | env | default | meaning |
|---|---|---|---|
| `--url` | `CALM_URL` | auto-detect | OpenAI-compatible base URL |
| `--model` | `CALM_MODEL` | first listed | model name |
| — | `CALM_API_KEY` / `OPENAI_API_KEY` | none | bearer token for cloud endpoints |
| `-o` | | `program` | output binary path |
| `--attempts` | | `4` | build attempts (1 translation + repairs) |
| `--max-tokens` | | `16384` | output budget per generation; lower it on slow hardware |
| `--no-think` | | off | skip the model's planning phase (shown dimmed by default); faster, sometimes dumber |
| `--run` | | off | run the binary after a successful build |

Big programs need room on the server side too: make sure your model server's
context window is comfortably larger than `--max-tokens` (llama.cpp `-c`,
Ollama `OLLAMA_CONTEXT_LENGTH`).

Cloud works too — anything speaking the OpenAI API (together.ai, OpenRouter, ...):

```bash
CALM_URL=https://api.together.xyz/v1 CALM_API_KEY=... \
  ./calm "a tiny brainfuck interpreter" --model Qwen/Qwen2.5-Coder-32B-Instruct
```

## How it works

1. `Machine` detects your arch/OS and finds your C compiler.
2. `Compiler` prompts the model with the target description and streams
   back assembly, keeping the whole conversation.
3. `Assembler` builds it: on Linux, sources defining `_start` link
   freestanding (raw syscalls, no libc); sources defining `main` get libc.
   On macOS it's `_main` + libc.
4. Build errors go back to the model verbatim for a corrected source —
   up to `--attempts` rounds. The compiler front-end is a neural network
   and the back-end is `cc`.

## The fine-tune (dataset included)

`train/` holds the other half of the joke, played straight: a corpus builder
that generates micro-programs and **proves every training example** (each one
is compiled, run twice, rebuilt from its own assembly, and must reproduce its
output byte-for-byte — 429 examples survived, 1 didn't), plus QLoRA scripts
to teach a small Gemma to speak fluent GNU as. See `train/TRAIN.md`.

**The built dataset ships in this repo** — use it for anything (MIT):

- `train/train.jsonl` / `train/val.jsonl` — 408 + 21 verified examples as
  `{"messages": [system, user, assistant]}` chat lines. Target: x86-64 Linux,
  GNU as, AT&T syntax. Every assistant turn is assembly that provably builds
  and reproduces its expected output on a real machine.
- `train/specs/*.json` — the raw micro-program specs (C or hand-written
  syscall assembly) if you want to re-derive, extend, or re-target the
  corpus: run `python3 train/build_corpus.py` on the machine you're
  targeting and it validates + formats everything for *that* machine.
- `train/corpus_report.txt` — what survived validation and what got dropped.

## Is this a good idea?

No. That is the point. A few honest notes:

- **Read the `.s` before you `--run`.** You are executing machine code
  written by a language model. It is exactly as trustworthy as that
  sentence sounds.
- Bigger and code-tuned models do dramatically better. Small models produce
  abstract art that occasionally assembles.
- The repair loop fixes what the *assembler* catches. It does not fix
  "assembles fine, computes nonsense."
- Same prompt, different CPU → different program. Portability by rewrite.

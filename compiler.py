"""Compiler: turns pseudo code into assembly by prompting a model behind
any OpenAI-compatible endpoint (Ollama, llama.cpp, LM Studio, vLLM, cloud).

Holds one build's conversation so repair rounds show the model its own
previous attempt alongside the real build errors. Streams tokens because
local decode can be slow. resolve_host() finds a running backend when the
user doesn't name one; Machine supplies the target description and rules.
"""

import json
import re
import urllib.request

KNOWN_BACKENDS = (
    ("llama.cpp", "http://127.0.0.1:8080/v1"),
    ("Ollama", "http://127.0.0.1:11434/v1"),
    ("LM Studio", "http://127.0.0.1:1234/v1"),
    ("vLLM", "http://127.0.0.1:8000/v1"),
)
PROBE_TIMEOUT_SECONDS = 2
# Requests may queue behind whatever else the model server is doing; wait, don't fail.
READ_TIMEOUT_SECONDS = 3600
DEFAULT_MAX_TOKENS = 16384

# A greedy decode can wedge into emitting the same text forever; watch the
# stream and abort when the tail is pure whitespace or a short repeating
# pattern, instead of paying for the whole output budget at local speeds.
STALL_CHECK_EVERY = 256   # tokens between checks
STALL_WINDOW = 320        # chars of tail inspected
STALL_MAX_PERIOD = 32     # longest repeating pattern we look for
# "Low-effort thinking" is not a server knob (reasoning_effort is accepted
# but ignored for gemma) — this budget is the effort dial. Overrun means the
# round is retried with thinking disabled instead.
THINK_TOKEN_LIMIT = 3072
# Gemma's recommended sampling. Greedy (temp 0) reliably wedges both its
# thinking and its plain decode into repetition loops — observed repeatedly.
TEMPERATURE = 1.0
TOP_P = 0.95

SYSTEM_PROMPT = """You are CALM, an assembly language compiler. The user sends pseudo code or a plain-language description of a program. You reply with complete assembler source for this target:

{target}

Rules:
- Reply with ONE fenced code block containing the complete source. No text outside the block.
- The source must assemble exactly as written on the target above.
- Prefer the shortest complete program that satisfies the request; simple beats clever.
{conventions}
- When asked to fix build errors, reply with the complete corrected source, never a fragment.
"""

DISCARDED_STUB = "[previous reply discarded: it never finished]"


def resolve_host(url, model, api_key=None):
    """Pick (backend_name, base_url, model); probes known local backends when no URL is given."""
    if url:
        base_url = url.rstrip("/")
        chosen = model or first_model(base_url, api_key)
        if not chosen:
            raise RuntimeError(f"no model given and none listed at {base_url}/models")
        return "configured host", base_url, chosen
    for name, base_url in KNOWN_BACKENDS:
        found = first_model(base_url, api_key)
        if found:
            return name, base_url, model or found
    names = ", ".join(name for name, _ in KNOWN_BACKENDS)
    raise RuntimeError(f"no model server found (probed {names}); start one or pass --url")


def first_model(base_url, api_key=None):
    """Return the first model the server lists, or None if unreachable/empty."""
    request = urllib.request.Request(f"{base_url}/models", headers=_auth_headers(api_key))
    try:
        with urllib.request.urlopen(request, timeout=PROBE_TIMEOUT_SECONDS) as response:
            listing = json.load(response)
        return listing["data"][0]["id"]
    except Exception:
        return None


def _auth_headers(api_key):
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


class Compiler:
    def __init__(self, base_url, model, machine, api_key=None, on_token=None, on_thought=None,
                 max_tokens=DEFAULT_MAX_TOKENS, think=True):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.on_token = on_token
        self.on_thought = on_thought
        self.max_tokens = max_tokens
        self.think = think
        self._overthought = False
        self.stopped = None  # why the last generation ended early: None | "length" | "loop"
        prompt = SYSTEM_PROMPT.format(target=machine.describe(), conventions=machine.conventions())
        self.messages = [{"role": "system", "content": prompt}]

    def translate(self, request):
        """First pass: pseudo code / description -> assembler source."""
        self.messages.append({"role": "user", "content": request})
        return self._generate()

    def repair(self, errors):
        """Feed build errors back for a corrected complete source."""
        feedback = (
            "The build failed with these errors:\n\n"
            f"{errors}\n\n"
            "Reply with the complete corrected assembler source in one fenced code block. No explanation."
        )
        self.messages.append({"role": "user", "content": feedback})
        return self._generate()

    def shrink(self, reason):
        """After a runaway reply (hit the cap, or stuck looping): ask for a smaller program."""
        # Swap the giant partial out of history so it doesn't eat context on
        # every following round; the stub keeps the conversation coherent.
        self.messages[-1]["content"] = DISCARDED_STUB
        if reason == "loop":
            problem = "Your reply got stuck repeating the same text and was cut off."
        else:
            problem = "Your reply hit the output token limit before the program ended."
        feedback = (
            f"{problem} Start over: reply with a much shorter, simpler complete program "
            "— drop features if you must — in one fenced code block. No explanation."
        )
        self.messages.append({"role": "user", "content": feedback})
        return self._generate()

    def _generate(self):
        reply = self._stream_chat(self.think)
        if self._overthought:
            # The model couldn't wrap up its deliberation inside the budget;
            # cut to a direct answer for this round instead.
            if self.on_thought:
                self.on_thought("\n[thought budget spent — answering directly]\n")
            reply = self._stream_chat(think=False)
        self.messages.append({"role": "assistant", "content": reply})
        return self._extract_source(reply)

    def _stream_chat(self, think):
        payload = {
            "model": self.model,
            "messages": self.messages,
            "stream": True,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_tokens": self.max_tokens,
            # Local servers honor this (probed on llama.cpp); servers that
            # don't know the kwarg ignore it and their thinking still falls
            # under the client-side THINK_TOKEN_LIMIT.
            "chat_template_kwargs": {"enable_thinking": think},
        }
        headers = {"Content-Type": "application/json", **_auth_headers(self.api_key)}
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
        )
        pieces = []
        thought_tokens = 0
        streamed_tokens = 0
        recent = ""
        self.stopped = None
        self._overthought = False
        with urllib.request.urlopen(request, timeout=READ_TIMEOUT_SECONDS) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                data = line[len("data: "):]
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    raise RuntimeError(f"model error: {chunk['error']}")
                choice = chunk["choices"][0]
                if choice.get("finish_reason") == "length":
                    self.stopped = "length"
                delta = choice.get("delta", {})
                token = delta.get("content")
                thought = delta.get("reasoning_content")
                if thought:
                    thought_tokens += 1
                    if self.on_thought:
                        self.on_thought(thought)
                    if thought_tokens > THINK_TOKEN_LIMIT:
                        self._overthought = True
                        break
                if token:
                    pieces.append(token)
                    if self.on_token:
                        self.on_token(token)
                text = (thought or "") + (token or "")
                if text:
                    streamed_tokens += 1
                    recent = (recent + text)[-STALL_WINDOW:]
                    stall_due = streamed_tokens % STALL_CHECK_EVERY == 0 and len(recent) == STALL_WINDOW
                    if stall_due and self._is_stalled(recent):
                        # Abort the stream; the closed connection makes
                        # llama.cpp cancel the generation server-side.
                        self.stopped = "loop"
                        break
        return "".join(pieces)

    def _is_stalled(self, tail):
        """True when the tail is pure whitespace or one short pattern repeating."""
        if not tail.strip():
            return True
        for period in range(1, STALL_MAX_PERIOD + 1):
            copies = (STALL_WINDOW + period - 1) // period
            if (tail[:period] * copies)[:STALL_WINDOW] == tail:
                return True
        return False

    def _extract_source(self, reply):
        """Pull the assembler source out of the reply's fenced code block."""
        blocks = re.findall(r"```[^\n]*\n(.*?)```", reply, re.DOTALL)
        if blocks:
            # Models sometimes chat around tiny snippets; the longest
            # block is the program.
            return self._reconcile_dialect(max(blocks, key=len).strip())
        opened = re.search(r"```[^\n]*\n(.*)$", reply, re.DOTALL)
        if opened:
            # A fence that never closed, usually a cut-off reply; salvage the inside.
            return self._reconcile_dialect(opened.group(1).strip())
        return self._reconcile_dialect(reply.strip())

    def _reconcile_dialect(self, source):
        """Models love declaring `.intel_syntax` above visibly AT&T code
        (%-registers), which turns every operand into a syntax error the
        repair loop can't see past. When both appear, the directive loses."""
        if ".intel_syntax" in source and re.search(r"%\s*[re][a-z0-9]", source):
            lines = [line for line in source.splitlines() if ".intel_syntax" not in line]
            source = "\n".join(lines)
        # `%label(%rip)` is never valid AT&T (no register+RIP form exists), but
        # gemma emits it constantly; stripping the stray % is always safe.
        return re.sub(r"%(\w+)\(%rip\)", r"\1(%rip)", source)

"""Assembler: turns generated assembly into a runnable binary.

Uses the C compiler driver (cc/gcc/clang) so one command assembles and
links on any platform. Linux sources defining `_start` link freestanding
(-nostdlib); everything else gets crt + libc. Driver stderr comes back
verbatim so Compiler can repair against real error text.
"""

import re
import subprocess
from pathlib import Path


class Assembler:
    def __init__(self, machine):
        self.machine = machine

    def assemble(self, asm_path, binary_path):
        """Assemble + link asm_path into binary_path; return (ok, error_text)."""
        command = [self.machine.c_compiler_path, str(asm_path), "-o", str(binary_path)]
        if self.machine.system == "Linux":
            # -no-pie: model-generated assembly addresses data absolutely,
            # which PIE relocation rejects. (macOS clang has no such flag.)
            command.append("-no-pie")
            if self._defines_start(asm_path):
                command.append("-nostdlib")
        completed = subprocess.run(command, capture_output=True, text=True)
        return completed.returncode == 0, completed.stderr.strip()

    def _defines_start(self, asm_path):
        source = Path(asm_path).read_text()
        return re.search(r"\.globa?l\s+_start\b", source) is not None

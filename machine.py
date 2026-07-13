"""Machine: the build target CALM compiles for.

Detects the host architecture/OS and locates the C compiler driver that
assembles and links the generated source. Compiler reads describe() and
conventions() to aim the model at the right dialect and entry symbols;
Assembler runs the located driver.
"""

import platform
import shutil

C_COMPILER_NAMES = ("cc", "gcc", "clang")


class Machine:
    def __init__(self):
        self.architecture = platform.machine()
        self.system = platform.system()
        self.c_compiler_path = None
        for name in C_COMPILER_NAMES:
            path = shutil.which(name)
            if path:
                self.c_compiler_path = path
                break

    def check(self):
        """Return a list of problems that block building; empty means ready."""
        problems = []
        if self.system not in ("Linux", "Darwin"):
            problems.append(f"unsupported system: {self.system} (CALM targets Linux and macOS; on Windows use WSL)")
        if not self.c_compiler_path:
            problems.append("missing C compiler: install gcc or clang (it assembles and links the generated code)")
        return problems

    def describe(self):
        """One-line target description, used verbatim in the model's system prompt."""
        if self.system == "Darwin":
            return f"{self.architecture} macOS, clang integrated assembler; libc available"
        if self.architecture in ("x86_64", "i686"):
            dialect = "GNU assembler using AT&T syntax — NASM directives will not assemble"
        else:
            dialect = "GNU assembler"
        return f"{self.architecture} {self.system}, {dialect}; glibc available"

    def conventions(self):
        """Entry-symbol rules for the model's system prompt; the target owns these."""
        if self.system == "Darwin":
            return (
                "- Define `.globl _main` (macOS C symbols carry a leading underscore) and return from _main;"
                " the C library is linked automatically. Do not use raw syscalls."
            )
        rules = (
            "- Programs that need only Linux syscalls: define `.globl _start` and exit via the exit syscall.\n"
            "- Programs that need C library calls (printf, scanf, malloc, ...): define `.globl main` and"
            " return from main; the C library is linked automatically. Keep the stack correctly aligned"
            " before every libc call."
        )
        if self.architecture == "x86_64":
            rules += (
                "\n- Write AT&T syntax throughout (destination last, %-prefixed registers)."
                " NEVER emit an `.intel_syntax` directive.\n"
                "- Begin `main` with `pushq %rbp` then `movq %rsp, %rbp` (this also 16-byte aligns the"
                " stack); return via `popq %rbp` then `ret`.\n"
                "- Zero %eax with `xor %eax, %eax` before every call to a variadic function (printf,"
                " scanf, ...)."
            )
        return rules

#!/usr/bin/env python3
"""Guard rail for the two-instance CPU extension (ADR 0005): no AVX-512
instruction may live outside the AVX-512 instance.

``src/bluesv/cpu/_native*.so`` carries an AVX-512 and an AVX2+FMA instance of the
same kernels and picks one at import by CPUID.  That only works if every
AVX-512 instruction sits in code that is reached solely through the AVX-512
instance.  The failure mode this catches: a header-inline function (pybind11's
numpy-API loader was the first case) is instantiated in *both* kernel TUs, the
linker keeps one COMDAT copy, and when that copy is the one compiled with
``-mavx512f`` it carries ``kxnorw``/``vpgatherdq %zmm``/``vmovdqu64`` into
code that runs at import on every CPU -- SIGILL on an AVX2-only EPYC Milan
(GitHub-hosted runners included).

The rule, exactly
-----------------
1. An instruction is *AVX-512* when its AT&T text has any of

   * a ``%zmmN`` operand (also covers vgather/vscatter with a zmm index),
   * an ``%xmm16``..``%xmm31`` / ``%ymm16``..``%ymm31`` operand (EVEX-only
     registers, AVX512VL), or ``vpbroadcast{b,w,d,q}`` from a general
     register (AVX512VL; the AVX2 forms broadcast from xmm or memory),
   * an opmask register ``%k0``..``%k7`` -- this also catches every masked
     AVX512VL op on ``%ymm``/``%xmm`` and the ``kmov``/``kxnor``/``kortest``
     mask-manipulation family,
   * an EVEX-only decoration ``{1toN}``, ``{z}``, ``{sae}``, ``{rn-sae}``...
     or objdump's explicit ``{evex}`` prefix,
   * an EVEX-only mnemonic (``vmovdqu64/32/16/8``, ``vmovdqa64/32``,
     ``vpternlog*``, ``vpermt2*``/``vpermi2*``, ``vbroadcast*32x*/64x*``,
     ``vpcompress*``/``vpexpand*``, ``vscatter*``, ``vrndscale*``,
     ``vreduce*``, ``vfixupimm*``, ``vpmadd52*``, ``vpconflict*``,
     ``vplzcnt*``, the ``vpxord/q``-style typed logicals, ...; see
     ``EVEX_ONLY_MNEMONICS``).  The list is deliberately not exhaustive: the
     zmm and k-register rules do the heavy lifting, the mnemonics catch the
     unmasked AVX512VL/DQ/BW forms on narrower registers.

2. An instruction is *inside* the AVX-512 instance when the enclosing function
   symbol's name contains ``avx512`` (case-insensitive).  The match is done on
   the **mangled** name as stored in ``.symtab``/``.dynsym`` (``_ZN6bluesv6avx512...``,
   ``_ZN13bluesv_avx512...``); the substring survives mangling, so demangling
   (``c++filt``, when on PATH) is for display only and changes nothing.

3. The check passes iff the count outside is 0 **and** the count inside is
   > 0 -- a build that silently dropped the AVX-512 instance fails too
   (``--allow-none`` waives that half).

Attribution needs function symbols.  ``pybind11_add_module`` runs
``strip`` on the module after linking whenever ``CMAKE_STRIP`` is found (and
zig's ``c++`` treats ``-Wl,--strip-debug`` as strip-all), so a stock wheel may
carry only ``.dynsym`` with no function symbols.  In that case the AVX-512
instructions are still counted and listed by offset, but the script exits 2
and asks for an unstripped build, e.g.
``pip wheel . --no-deps -w dist -C cmake.define.CMAKE_STRIP=/bin/true``
(same flags, the post-build strip becomes a no-op).

Backends: ``objdump -d --no-show-raw-insn -M att`` (binutils) when on PATH,
otherwise capstone (``pip install capstone``) in AT&T syntax.  Both feed the
same textual rule; the ELF sections and symbol tables are read with a small
stdlib parser, so the objdump path needs nothing beyond Python.  With capstone
a second, independent classification (capstone's own AVX-512 instruction
groups) is computed and any disagreement with the textual rule is reported.

Usage::

    python src/bluesv/tools/check_isa_leak.py                       # in-tree .so
    python src/bluesv/tools/check_isa_leak.py dist/bluesv-*.whl     # .so inside a wheel
    python src/bluesv/tools/check_isa_leak.py path/to/_native.so --json --max 50

Exit status: 0 pass, 1 the rule is violated, 2 could not check (no
disassembler, no symbols, no such file).
"""

from __future__ import annotations

import argparse
import bisect
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

# ---------------------------------------------------------------------------
# the rule (textual, AT&T syntax; shared by both backends)

ZMM_RE = re.compile(r"%zmm\d+")
#: xmm16-31 / ymm16-31 exist only in EVEX encodings (AVX512VL)
HIGH_VEC_RE = re.compile(r"%[xy]mm(?:1[6-9]|2\d|3[01])\b")
KREG_RE = re.compile(r"%k[0-7]\b")
EVEX_MARK_RE = re.compile(r"\{(?:1to\d+|z|sae|r[nudz]-sae|evex)\}")
#: vpbroadcast{b,w,d,q} from a general-purpose register (AT&T: source first)
#: is AVX512VL; the AVX2 forms take an xmm or memory source
GPR_BCAST_RE = re.compile(r"^vpbroadcast[bwdq]\s+%(?![xyz]mm)[a-z0-9]+\s*,")

#: mnemonic prefixes that only exist in EVEX encodings (AVX-512 F/VL/DQ/BW/
#: CD/IFMA/VBMI/VBMI2/VPOPCNTDQ/BITALG/BF16).  Prefix match on the mnemonic
#: with its size/type suffix, so ``vpternlog`` covers vpternlogd/q.  Kept
#: away from names that AVX2 shares (vpmovsx*/vpmovzx*/vpmovmskb, vpcmpeq*,
#: vpcmpgt*, vpbroadcast*, vcvtps2pd, ...).
EVEX_ONLY_MNEMONICS = (
    # moves / loads
    "vmovdqu64", "vmovdqu32", "vmovdqu16", "vmovdqu8", "vmovdqa64", "vmovdqa32",
    "vbroadcasti32x", "vbroadcasti64x", "vbroadcastf32x", "vbroadcastf64x",
    "vpbroadcastmb2q", "vpbroadcastmw2d",
    "vextracti32x", "vextracti64x", "vextractf32x", "vextractf64x",
    "vinserti32x", "vinserti64x", "vinsertf32x", "vinsertf64x",
    "vshuff32x", "vshuff64x", "vshufi32x", "vshufi64x",
    "vpcompress", "vpexpand", "vcompress", "vexpand",
    "vscatter", "vpscatter", "vgatherpf", "vscatterpf",
    "valign", "vblendm", "vpblendm",
    # typed logicals / integer ops that AVX2 spells differently or lacks
    "vpternlog", "vpxord", "vpxorq", "vpandd", "vpandq", "vpandnd", "vpandnq",
    "vpord", "vporq", "vprol", "vpror", "vpsraq", "vpmullq",
    "vpminuq", "vpmaxuq", "vpminsq", "vpmaxsq", "vpabsq",
    "vpsllvw", "vpsrlvw", "vpsravw", "vdbpsadbw",
    "vpermt2", "vpermi2", "vpermb", "vpermw", "vpmultishiftqb",
    "vpconflict", "vplzcnt", "vpmadd52", "vpopcnt", "vpshld", "vpshrd",
    "vpshufbitqmb", "vp2intersect",
    # mask <-> vector, compares/tests into masks
    "vpmovm2", "vpmovb2m", "vpmovw2m", "vpmovd2m", "vpmovq2m",
    "vptestm", "vptestnm", "vpcmpu", "vpcmpb", "vpcmpw", "vpcmpd", "vpcmpq",
    "vfpclass",
    # down-converts (AVX2 has only the sx/zx up-converts and vpmovmskb)
    "vpmovqb", "vpmovqw", "vpmovqd", "vpmovdb", "vpmovdw", "vpmovwb",
    "vpmovsq", "vpmovsd", "vpmovsw", "vpmovusq", "vpmovusd", "vpmovusw",
    # float ops
    "vrndscale", "vreduce", "vfixupimm", "vrange", "vscalef", "vgetexp",
    "vgetmant", "vrcp14", "vrsqrt14", "vrcp28", "vrsqrt28", "vexp2",
    "vcvtqq2", "vcvtuqq2", "vcvtudq2", "vcvtusi2",
    "vcvtpd2qq", "vcvtpd2uqq", "vcvtps2qq", "vcvtps2uqq", "vcvtps2udq",
    "vcvtpd2udq", "vcvttpd2qq", "vcvttpd2uqq", "vcvttps2qq", "vcvttps2uqq",
    "vcvttps2udq", "vcvttpd2udq", "vcvtss2usi", "vcvtsd2usi", "vcvttss2usi",
    "vcvttsd2usi", "vcvtne2ps2bf16", "vdpbf16ps",
    # opmask register instructions
    "kmov", "kxnor", "kxor", "kand", "kor", "knot", "kortest", "ktest",
    "kshift", "kunpck", "kadd",
)

#: instruction prefixes objdump/capstone print in front of the mnemonic
_PREFIX_TOKENS = {"lock", "rep", "repe", "repz", "repne", "repnz", "data16",
                  "addr32", "notrack", "bnd", "cs", "ds", "es", "fs", "gs",
                  "ss", "{evex}", "{vex}", "{vex2}", "{vex3}", "{disp32}",
                  "{disp8}", "{rex}", "{rex2}", "{nf}", "{load}", "{store}"}


def strip_prefixes(text):
    """The instruction text without lock/rep/{evex}... prefix tokens, so it
    starts with the bare (lower-cased) mnemonic."""
    toks = text.split()
    while toks and toks[0] in _PREFIX_TOKENS:
        toks.pop(0)
    if toks:
        toks[0] = toks[0].lower()
    return " ".join(toks)


def is_avx512(text):
    """The rule, part 1, on the full AT&T instruction text."""
    if (ZMM_RE.search(text) or HIGH_VEC_RE.search(text) or KREG_RE.search(text)
            or EVEX_MARK_RE.search(text)):
        return True
    bare = strip_prefixes(text)
    return bare.startswith(EVEX_ONLY_MNEMONICS) or bool(GPR_BCAST_RE.match(bare))


def is_inside(function_name):
    """The rule, part 2, on the (mangled) enclosing symbol name."""
    return function_name is not None and "avx512" in function_name.lower()


# ---------------------------------------------------------------------------
# a small ELF64 reader (sections + function symbols); stdlib only

_SHT_SYMTAB, _SHT_DYNSYM = 2, 11
_STT_FUNC, _STT_GNU_IFUNC = 2, 10


class Elf:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as fh:
            self.data = fh.read()
        d = self.data
        if d[:4] != b"\x7fELF":
            raise ValueError(f"{path}: not an ELF file")
        if d[4] != 2 or d[5] != 1:
            raise ValueError(f"{path}: need a little-endian ELF64 (x86-64) object")
        e_machine = struct.unpack_from("<H", d, 0x12)[0]
        if e_machine != 62:
            raise ValueError(f"{path}: e_machine {e_machine} is not x86-64 (62)")
        shoff, = struct.unpack_from("<Q", d, 0x28)
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 0x3A)
        raw = []
        for i in range(shnum):
            f = struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * shentsize)
            raw.append(dict(name_off=f[0], type=f[1], flags=f[2], addr=f[3],
                            offset=f[4], size=f[5], link=f[6], info=f[7],
                            entsize=f[9]))
        strtab = raw[shstrndx] if shstrndx < len(raw) else None
        for s in raw:
            s["name"] = self._cstr(strtab, s["name_off"]) if strtab else ""
        self.sections = raw

    def _cstr(self, sec, off):
        start = sec["offset"] + off
        end = self.data.index(b"\0", start)
        return self.data[start:end].decode("utf-8", "replace")

    def section(self, name):
        for s in self.sections:
            if s["name"] == name:
                return s
        return None

    def bytes_of(self, sec):
        return self.data[sec["offset"]:sec["offset"] + sec["size"]]

    def function_symbols(self):
        """``[(start, end, mangled_name)]`` sorted by start, from .symtab
        then .dynsym (defined FUNC/IFUNC symbols with a size), plus which
        tables contributed."""
        out, seen, sources = [], set(), []
        for kind in (_SHT_SYMTAB, _SHT_DYNSYM):
            for sec in self.sections:
                if sec["type"] != kind or sec["entsize"] == 0:
                    continue
                strsec = self.sections[sec["link"]]
                n = 0
                for i in range(sec["size"] // sec["entsize"]):
                    st_name, st_info, _other, shndx, value, size = struct.unpack_from(
                        "<IBBHQQ", self.data, sec["offset"] + i * sec["entsize"])
                    if st_info & 0xF not in (_STT_FUNC, _STT_GNU_IFUNC):
                        continue
                    if shndx == 0 or size == 0:
                        continue
                    key = (value, size)
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append((value, value + size, self._cstr(strsec, st_name)))
                    n += 1
                sources.append(f"{sec['name']}({n} FUNC)")
        out.sort()
        return out, sources


#: below this fraction of .text covered by function symbols the module counts
#: as stripped and nothing is attributed (exit 2)
MIN_COVERAGE = 0.5


def symbol_coverage(funcs, text_sec):
    lo, hi = text_sec["addr"], text_sec["addr"] + text_sec["size"]
    covered, last = 0, lo
    for start, end, _name in funcs:  # sorted by start
        start, end = max(start, last, lo), min(end, hi)
        if end > start:
            covered += end - start
            last = end
    return covered / text_sec["size"] if text_sec["size"] else 0.0


class Attributor:
    """vaddr -> enclosing function name (mangled), via bisect over symbols."""

    def __init__(self, funcs):
        self.funcs = funcs
        self.starts = [f[0] for f in funcs]

    def __call__(self, vaddr):
        i = bisect.bisect_right(self.starts, vaddr) - 1
        # aliases at one address / a symbol nested in a larger one: look at a
        # few preceding entries too, the first that covers vaddr wins
        for j in range(i, max(i - 8, -1), -1):
            start, end, name = self.funcs[j]
            if start <= vaddr < end:
                return name
        return None


# ---------------------------------------------------------------------------
# disassembly backends -> iterator of (vaddr, text)

def _ranges(text_sec, funcs):
    """Disassembly restarts at every function start (so data between
    functions cannot desynchronize the sweep into a neighbour)."""
    lo, hi = text_sec["addr"], text_sec["addr"] + text_sec["size"]
    cuts = sorted({lo, hi} | {s for s, _e, _n in funcs if lo <= s < hi}
                  | {e for _s, e, _n in funcs if lo < e < hi})
    return list(zip(cuts, cuts[1:]))


def disasm_objdump(elf, text_sec, funcs, section):
    cmd = ["objdump", "-d", "--no-show-raw-insn", "-M", "att", "-w",
           "-j", section, elf.path]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    line_re = re.compile(r"^\s*([0-9a-f]+):\s+(.*?)\s*$")
    for line in proc.stdout.splitlines():
        m = line_re.match(line)
        if not m or line.endswith(">:"):
            continue
        text = m.group(2)
        text = re.sub(r"\s*#.*$", "", text)       # objdump's address comments
        text = re.sub(r"\s*<[^>]*>$", "", text)   # <symbol+0x..> annotations
        if not text or text.startswith("(bad)") or text.startswith("..."):
            continue
        yield int(m.group(1), 16), text, None


def disasm_capstone(elf, text_sec, funcs, section, detail):
    import capstone  # noqa: F401  (import error handled by the caller)
    from capstone import CS_ARCH_X86, CS_MODE_64, CS_OPT_SYNTAX_ATT, Cs
    md = Cs(CS_ARCH_X86, CS_MODE_64)
    md.syntax = CS_OPT_SYNTAX_ATT
    md.detail = detail
    md.skipdata = True  # emit .byte for undecodable bytes and keep going
    code = elf.bytes_of(text_sec)
    base = text_sec["addr"]
    for lo, hi in _ranges(text_sec, funcs):
        chunk = code[lo - base:hi - base]
        for insn in md.disasm(chunk, lo):
            if insn.mnemonic == ".byte":
                continue
            text = f"{insn.mnemonic} {insn.op_str}".strip()
            groups = None
            if detail:
                try:
                    groups = {insn.group_name(g) for g in insn.groups}
                except Exception:  # pragma: no cover - capstone detail quirks
                    groups = set()
            yield insn.address, text, groups


#: capstone group names that mean "needs some AVX-512 feature"
_CAPSTONE_AVX512_GROUPS = {"avx512", "vlx", "bwi", "dqi", "cdi", "eri", "pfi",
                           "ifma", "vbmi", "vbmi2", "vnni", "vpopcntdq",
                           "bitalg", "bf16", "vp2intersect"}


def pick_backend(requested):
    """``(name, version string)``: GNU objdump when on PATH, else capstone."""
    if requested in ("auto", "objdump") and shutil.which("objdump"):
        ver = subprocess.run(["objdump", "--version"], capture_output=True,
                             text=True).stdout.splitlines()
        ver = ver[0] if ver else "objdump"
        if requested == "objdump" or "GNU" in ver:  # llvm-objdump prints differently
            return "objdump", ver
    if requested in ("auto", "capstone"):
        try:
            import capstone
            return "capstone", f"capstone {capstone.__version__}"
        except ImportError:
            pass
    return None, None


# ---------------------------------------------------------------------------
# demangling (display only)

def demangle(names):
    names = [n for n in names if n]
    if not names or not shutil.which("c++filt"):
        return {}
    proc = subprocess.run(["c++filt"], input="\n".join(names) + "\n",
                          capture_output=True, text=True)
    out = proc.stdout.splitlines()
    return dict(zip(names, out)) if len(out) == len(names) else {}


# ---------------------------------------------------------------------------
# targets: a .so, a wheel, or the in-tree default

def resolve_target(arg, tmpdir):
    """Returns ``(so_path, origin_note)``; a wheel is unpacked into tmpdir."""
    if arg is None:
        here = os.path.dirname(os.path.abspath(__file__))
        cands = sorted(glob.glob(os.path.join(here, "..", "cpu", "_native*.so")))
        if not cands:
            raise FileNotFoundError("no in-tree src/bluesv/cpu/_native*.so; build it "
                                    "(pip install . / src/bluesv/cpu/native/build.sh) "
                                    "or pass a .so / .whl")
        return os.path.normpath(cands[-1]), "in-tree"
    if not os.path.exists(arg):
        raise FileNotFoundError(arg)
    if arg.endswith(".whl") or zipfile.is_zipfile(arg):
        with zipfile.ZipFile(arg) as z:
            names = [n for n in z.namelist()
                     if re.search(r"(^|/)bluesv/cpu/_native[^/]*\.so$", n)]
            if not names:
                names = [n for n in z.namelist() if n.endswith(".so")]
            if not names:
                raise FileNotFoundError(f"{arg}: no _native*.so inside the wheel")
            if len(names) > 1:
                raise ValueError(f"{arg}: several extensions inside: {names}")
            z.extract(names[0], tmpdir)
        return os.path.join(tmpdir, names[0]), f"from wheel {arg}"
    return arg, "file"


# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Fail if bluesv.cpu._native has AVX-512 instructions outside "
                    "functions whose name contains 'avx512' (ADR 0005 guard rail).")
    ap.add_argument("target", nargs="?",
                    help="_native*.so, or a .whl containing one (default: in-tree "
                         "src/bluesv/cpu/_native*.so)")
    ap.add_argument("--backend", choices=("auto", "objdump", "capstone"),
                    default="auto", help="disassembler (default: objdump if on "
                                         "PATH, else capstone)")
    ap.add_argument("--section", default=".text", help="section to sweep")
    ap.add_argument("--max", type=int, default=20, metavar="N",
                    help="offending instructions to list (default 20)")
    ap.add_argument("--allow-none", action="store_true",
                    help="do not fail when no AVX-512 instruction is found inside "
                         "avx512-named functions")
    ap.add_argument("--no-cross-check", action="store_true",
                    help="capstone only: skip the second classification by "
                         "capstone instruction groups")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    out = sys.stderr if args.json else sys.stdout

    def say(*a):
        print(*a, file=out)

    backend, backend_ver = pick_backend(args.backend)
    if backend is None:
        say("check_isa_leak: no disassembler: need binutils `objdump` on PATH or "
            "`pip install capstone`")
        return 2

    tmpdir = tempfile.mkdtemp(prefix="check_isa_leak.")
    try:
        try:
            so_path, origin = resolve_target(args.target, tmpdir)
        except (FileNotFoundError, ValueError) as exc:
            say(f"check_isa_leak: {exc}")
            return 2
        elf = Elf(so_path)
        text_sec = elf.section(args.section)
        if text_sec is None:
            say(f"check_isa_leak: {so_path}: no {args.section} section")
            return 2
        funcs, sym_sources = elf.function_symbols()
        attribute = Attributor(funcs)
        coverage = symbol_coverage(funcs, text_sec)
        # a stripped module still exports a handful of FUNC symbols through
        # .dynsym (PyInit__native, pybind11 internals); attribution is only
        # meaningful when the symbols actually cover the code
        have_symbols = coverage >= MIN_COVERAGE
        say(f"check_isa_leak: {so_path} ({origin})")
        say(f"  backend: {backend_ver}; symbols: "
            f"{' + '.join(sym_sources) if sym_sources else 'none'}, covering "
            f"{coverage:.1%} of {args.section}; "
            f"{args.section}: 0x{text_sec['size']:x} bytes at vaddr 0x{text_sec['addr']:x}, "
            f"file offset 0x{text_sec['offset']:x}")
        say("  rule: AVX-512 = %zmm or %xmm16-31/%ymm16-31 operand | %k0-7 opmask "
            "| EVEX-only mnemonic, GPR-source vpbroadcast, or {1toN}/{z}/{sae}/{evex} "
            "marker; inside = enclosing (mangled) symbol name contains 'avx512'")

        use_detail = backend == "capstone" and not args.no_cross_check
        if backend == "objdump":
            stream = disasm_objdump(elf, text_sec, funcs, args.section)
        else:
            stream = disasm_capstone(elf, text_sec, funcs, args.section, use_detail)

        n_insn = total = inside = outside = 0
        offenders = []                 # outside ones, in address order
        per_func_outside = {}
        per_func_inside = {}
        # cross-check bookkeeping (capstone detail groups)
        grp_only, rule_only, grp_total = [], [], 0
        vaddr_to_off = text_sec["offset"] - text_sec["addr"]
        for vaddr, text, groups in stream:
            n_insn += 1
            hit = is_avx512(text)
            if groups is not None:
                g = bool(groups & _CAPSTONE_AVX512_GROUPS)
                grp_total += g
                if g and not hit:
                    grp_only.append((vaddr, text, sorted(groups)))
                elif hit and not g:
                    rule_only.append((vaddr, text, sorted(groups)))
            if not hit:
                continue
            total += 1
            fn = attribute(vaddr) if have_symbols else None
            if is_inside(fn):
                inside += 1
                per_func_inside[fn] = per_func_inside.get(fn, 0) + 1
            else:
                outside += 1
                per_func_outside[fn] = per_func_outside.get(fn, 0) + 1
                offenders.append((vaddr + vaddr_to_off, vaddr, fn, text))

        names = demangle(list(per_func_outside) + list(per_func_inside))

        def show(fn):
            if fn is None:
                return "<no symbol>" if have_symbols else "<stripped: no function symbols>"
            return names.get(fn, fn)

        say(f"  instructions swept: {n_insn}")
        say(f"  AVX-512 instructions: total {total}, inside avx512-named functions "
            f"{inside}, OUTSIDE {outside}")
        if outside:
            top = sorted(per_func_outside.items(), key=lambda kv: -kv[1])
            say(f"  outside, by function ({len(top)} functions):")
            for fn, c in top[:args.max]:
                say(f"    {c:6d}  {show(fn)}")
            say(f"  outside, first {min(args.max, outside)} of {outside} "
                f"(file offset, vaddr, function, instruction):")
            for off, va, fn, text in offenders[:args.max]:
                say(f"    0x{off:06x}  0x{va:06x}  {show(fn)}")
                say(f"              {text}")
        if use_detail:
            say(f"  cross-check (capstone AVX-512 instruction groups, independent of "
                f"the textual rule): {grp_total} flagged; "
                f"{len(grp_only)} flagged by groups only, "
                f"{len(rule_only)} by the textual rule only")
            for label, lst in (("groups only", grp_only), ("rule only", rule_only)):
                for va, text, g in lst[:5]:
                    say(f"    {label}: 0x{va:06x}  {text}   groups={','.join(g)}")

        rc = 0
        verdict = []
        if not have_symbols:
            rc = 2
            verdict.append(
                f"function symbols cover only {coverage:.1%} of {args.section} "
                f"(stripped module), so nothing can be attributed; the "
                f"{total} AVX-512 instruction(s) above are listed by offset "
                "only: rebuild without the post-link strip (e.g. "
                "`pip wheel . --no-deps -w dist -C cmake.define.CMAKE_STRIP=/bin/true`; "
                "on a zig toolchain -Wl,--strip-debug also strips symbols) and "
                "re-run on that build")
        else:
            if outside:
                rc = 1
                verdict.append(f"{outside} AVX-512 instruction(s) outside "
                               f"avx512-named functions")
            if inside == 0 and not args.allow_none:
                rc = 1
                verdict.append("no AVX-512 instruction inside avx512-named "
                               "functions: the AVX-512 instance is missing "
                               "from this build (pass --allow-none if intended)")
        status = {0: "PASS", 1: "FAIL", 2: "CANNOT CHECK"}[rc]
        say(f"RESULT: {status}" + (": " + "; ".join(verdict) if verdict else ""))

        if args.json:
            json.dump({
                "target": so_path, "origin": origin, "backend": backend_ver,
                "symbols": sym_sources, "symbol_coverage": coverage,
                "section": args.section,
                "instructions": n_insn, "avx512_total": total,
                "avx512_inside": inside, "avx512_outside": outside,
                "outside_by_function": [
                    {"function": fn, "function_demangled": names.get(fn, fn),
                     "count": c}
                    for fn, c in sorted(per_func_outside.items(),
                                        key=lambda kv: -kv[1])],
                "offenders": [
                    {"file_offset": off, "vaddr": va, "function": fn,
                     "function_demangled": names.get(fn, fn) if fn else None,
                     "insn": text}
                    for off, va, fn, text in offenders[:args.max]],
                "cross_check": ({"groups_total": grp_total,
                                 "groups_only": len(grp_only),
                                 "rule_only": len(rule_only)}
                                if use_detail else None),
                "status": status, "verdict": verdict, "exit_code": rc,
            }, sys.stdout, indent=2)
            print()
        return rc
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())

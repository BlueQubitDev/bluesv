"""Drop the DWARF sections from an ELF64 shared object, keeping .symtab.

    python strip_debug.py path/to/_native.so [...]

Why this exists: the shipped extension must carry no debug info (it holds
the absolute source and build paths of the build box, and the zig-backed
toolchain's statically linked libc++/libc++abi/libunwind add ~3.7 MB of it)
but it must keep its function symbol table, because
src/bluesv/tools/check_isa_leak.py attributes every AVX-512 instruction to the
enclosing function by name and refuses to pass a binary it cannot attribute
(ADR 0005 changelog).  `strip --strip-debug` would do exactly that, but a
host may have no binutils, zig's `c++` treats `-Wl,--strip-debug` (and
`-Wl,-S`) as strip-all, and `zig objcopy --strip-debug` is unimplemented for
shared objects.  So CMakeLists.txt and build.sh run this after linking.

What it does: removes every non-allocated section whose name starts with
".debug" and rewrites the section header table.  Nothing the loader maps
moves: the file prefix covering the program headers and every allocated
section is copied verbatim, the surviving non-allocated sections (.comment,
.symtab, .strtab, .shstrtab, ...) are re-appended after it, and section
indices in sh_link / sh_info and e_shstrndx are remapped.  A file with no
.debug* section is left untouched.  Only ELF64 little-endian is handled,
which is all the x86-64 extension is.
"""
import os
import struct
import sys

SHF_ALLOC = 0x2
SHF_INFO_LINK = 0x40
SHT_NULL, SHT_RELA, SHT_NOBITS, SHT_REL = 0, 4, 8, 9
SHDR = "<IIQQQQIIQQ"  # name type flags addr offset size link info addralign entsize


def strip_debug(path):
    """Return (sections dropped, bytes before, bytes after)."""
    with open(path, "rb") as f:
        data = f.read()
    before = len(data)
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise SystemExit(f"{path}: not an ELF64 little-endian file")
    (e_phoff, e_shoff) = struct.unpack_from("<QQ", data, 0x20)
    (e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx) = struct.unpack_from("<HHHHH", data, 0x36)
    if e_shoff == 0 or e_shnum == 0:
        return 0, before, before
    if e_shentsize != struct.calcsize(SHDR):
        raise SystemExit(f"{path}: unexpected section header size {e_shentsize}")
    shdrs = [list(struct.unpack_from(SHDR, data, e_shoff + i * e_shentsize)) for i in range(e_shnum)]
    shstr = shdrs[e_shstrndx]
    names = data[shstr[4]:shstr[4] + shstr[5]]

    def name(sh):
        return names[sh[0]:names.index(b"\0", sh[0])].decode()

    drop = {i for i, sh in enumerate(shdrs)
            if name(sh).startswith(".debug") and not (sh[2] & SHF_ALLOC)}
    if not drop:
        return 0, before, before

    # The prefix that must stay put: the program headers and every byte a
    # segment or an allocated section covers.
    end = e_phoff + e_phnum * e_phentsize
    for i in range(e_phnum):
        (p_offset,) = struct.unpack_from("<Q", data, e_phoff + i * e_phentsize + 8)
        (p_filesz,) = struct.unpack_from("<Q", data, e_phoff + i * e_phentsize + 32)
        end = max(end, p_offset + p_filesz)
    for sh in shdrs:
        if (sh[2] & SHF_ALLOC) and sh[1] != SHT_NOBITS:
            end = max(end, sh[4] + sh[5])
    out = bytearray(data[:end])

    keep = [i for i in range(e_shnum) if i not in drop]
    remap = {old: new for new, old in enumerate(keep)}
    new_shdrs = []
    for old in keep:
        sh = list(shdrs[old])
        if not (sh[2] & SHF_ALLOC) and sh[1] not in (SHT_NULL, SHT_NOBITS) and sh[5]:
            align = max(sh[8], 1)
            out += b"\0" * (-len(out) % align)
            src = shdrs[old][4]
            sh[4] = len(out)
            out += data[src:src + sh[5]]
        sh[6] = remap.get(sh[6], 0)
        if (sh[2] & SHF_INFO_LINK) or sh[1] in (SHT_REL, SHT_RELA):
            sh[7] = remap.get(sh[7], 0)
        new_shdrs.append(sh)
    out += b"\0" * (-len(out) % 8)
    new_shoff = len(out)
    for sh in new_shdrs:
        out += struct.pack(SHDR, *sh)
    struct.pack_into("<Q", out, 0x28, new_shoff)
    struct.pack_into("<HH", out, 0x3C, len(new_shdrs), remap[e_shstrndx])

    tmp = path + ".strip-tmp"
    with open(tmp, "wb") as f:
        f.write(out)
    os.chmod(tmp, os.stat(path).st_mode)
    os.replace(tmp, path)
    return len(drop), before, len(out)


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    for path in argv:
        dropped, before, after = strip_debug(path)
        print(f"strip_debug: {path}: dropped {dropped} .debug* section(s), "
              f"{before / 1e6:.1f} MB -> {after / 1e6:.1f} MB (.symtab kept)")


if __name__ == "__main__":
    main(sys.argv[1:])

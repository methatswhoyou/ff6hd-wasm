#!/usr/bin/env python3
"""Fast exact caller extraction for all 160 epoxy_gl* (.rela.dyn R_X86_64_COPY) pointers using .eh_frame FDEs."""
import bisect
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from elftools.elf.elffile import ELFFile

ROOT = Path("/home/antigravity/ff6hd-wasm")
BIN_PATH = ROOT / "work" / "bin" / "ff6hd"
OUT_PATH = ROOT / "analysis" / "gl_xrefs_fast.json"


def main() -> None:
    with open(BIN_PATH, "rb") as f:
        ef = ELFFile(f)
        dynsym = ef.get_section_by_name(".dynsym")
        rela_dyn = ef.get_section_by_name(".rela.dyn")
        addr_to_gl: dict[int, str] = {}
        for rel in rela_dyn.iter_relocations():
            si = rel["r_info_sym"]
            if si == 0:
                continue
            name = dynsym.get_symbol(si).name
            if name.startswith("epoxy_gl"):
                addr_to_gl[rel["r_offset"]] = name

        text = ef.get_section_by_name(".text")
        text_va = text["sh_addr"]
        text_data = text.data()

    # Load .eh_frame FDE ranges so every xref maps to its exact function entry point
    eh = subprocess.check_output(["readelf", "--debug-dump=frames-interp", str(BIN_PATH)], stderr=subprocess.DEVNULL, text=True)
    fdes = sorted(
        (int(m.group(1), 16), int(m.group(2), 16))
        for m in re.finditer(r"FDE cie=[0-9a-f]+ pc=([0-9a-f]+)\.\.([0-9a-f]+)", eh)
    )
    starts = [x[0] for x in fdes]

    def enclosing_func(va: int) -> tuple[int, int] | None:
        i = bisect.bisect_right(starts, va) - 1
        if i >= 0 and fdes[i][0] <= va < fdes[i][1]:
            return fdes[i]
        return None

    # Disassemble .text with objdump? Faster: search bytes for common RIP-rel instructions loading/calling addr_to_gl!
    # Patterns:
    #   ff 15 disp32         (call [rip+disp32])
    #   ff 25 disp32         (jmp  [rip+disp32])
    #   (48|4c) 8b (05|0d|15|1d|25|2d|35|3d) disp32  (mov reg, [rip+disp32])
    gl_min = min(addr_to_gl)
    gl_max = max(addr_to_gl)
    gl_to_callers: dict[str, list[dict]] = defaultdict(list)
    gl_counts: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    func_sizes: dict[int, int] = {}
    func_to_gl: dict[int, set[str]] = defaultdict(set)

    n = len(text_data)
    # Scan for ff 15 / ff 25 and REX.W mov [rip+disp32]
    i = 0
    import struct
    unpack_i32 = struct.Struct("<i").unpack_from

    def check(va_insn_end: int, insn_va: int, disp: int) -> None:
        target = va_insn_end + disp
        if gl_min <= target <= gl_max:
            name = addr_to_gl.get(target)
            if name is not None:
                fn = enclosing_func(insn_va)
                fstart = fn[0] if fn else -1
                if fn:
                    func_sizes[fstart] = fn[1] - fn[0]
                gl_counts[name][fstart] += 1
                func_to_gl[fstart].add(name)

    for pat in (b"\xff\x15", b"\xff\x25"):
        pos = text_data.find(pat)
        while pos != -1:
            if pos + 6 <= n:
                disp = unpack_i32(text_data, pos + 2)[0]
                check(text_va + pos + 6, text_va + pos, disp)
            pos = text_data.find(pat, pos + 1)

    for rex in (b"\x48\x8b", b"\x4c\x8b"):
        pos = text_data.find(rex)
        while pos != -1:
            if pos + 7 <= n and (text_data[pos + 2] & 0xC7) == 0x05:
                disp = unpack_i32(text_data, pos + 3)[0]
                check(text_va + pos + 7, text_va + pos, disp)
            pos = text_data.find(rex, pos + 1)

    for name in sorted(addr_to_gl.values()):
        callers = gl_counts.get(name, {})
        gl_to_callers[name] = [
            {
                "func_addr": f"0x{fa:x}" if fa >= 0 else None,
                "func_size": func_sizes.get(fa, 0),
                "ref_count": cnt,
            }
            for fa, cnt in sorted(callers.items(), key=lambda x: -x[1])
        ]

    wrappers = sorted(
        (
            {
                "func_addr": f"0x{fa:x}",
                "func_size": func_sizes.get(fa, 0),
                "unique_gl_calls": len(calls),
                "gl_calls": sorted(calls),
            }
            for fa, calls in func_to_gl.items()
            if fa >= 0
        ),
        key=lambda x: -x["unique_gl_calls"],
    )

    out = {
        "total_epoxy_gl_symbols": len(addr_to_gl),
        "symbols_with_xrefs": sum(1 for v in gl_to_callers.values() if v),
        "symbols_without_xrefs": [k for k, v in gl_to_callers.items() if not v],
        "unique_caller_functions": len(wrappers),
        "top_30_gl_caller_functions": wrappers[:30],
        "gl_to_callers": dict(sorted(gl_to_callers.items())),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Mapped {out['symbols_with_xrefs']}/{out['total_epoxy_gl_symbols']} epoxy_gl* symbols across {out['unique_caller_functions']} functions")
    print("Top 10 GL caller functions:")
    for w in wrappers[:10]:
        print(f"  {w['func_addr']} (size={w['func_size']:6d}): {w['unique_gl_calls']:3d} unique GL calls")
    if out["symbols_without_xrefs"]:
        print(f"Without xrefs ({len(out['symbols_without_xrefs'])}):", out["symbols_without_xrefs"][:10])


if __name__ == "__main__":
    main()

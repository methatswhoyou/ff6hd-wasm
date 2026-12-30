#!/usr/bin/env python3
"""Fast exact ELF xref extractor for SDL3, FreeType, epoxy_gl*, key strings, and top 20 largest functions."""
import bisect
import json
import re
import struct
import subprocess
from collections import defaultdict
from pathlib import Path
from elftools.elf.elffile import ELFFile

ROOT = Path("/home/antigravity/ff6hd-wasm")
BIN_PATH = ROOT / "work" / "bin" / "ff6hd"
OUT_JSON = ROOT / "analysis" / "all_xrefs_fast.json"

KEY_STRINGS = [
    "cannot read shad",
    "GL_SHADER_DISK_CACHE",
    "world/terrain.tesc",
    "LakeSnes rejected ROM",
    "SDL_GetPrefPath",
    "[gl]",
    "[saves]",
    "[audio]",
    "[emu]",
    "ContinentLookahead",
    "RomPicker",
]


def main() -> None:
    unpack_i32 = struct.Struct("<i").unpack_from
    raw_file = BIN_PATH.read_bytes()

    with open(BIN_PATH, "rb") as f:
        ef = ELFFile(f)
        dynsym = ef.get_section_by_name(".dynsym")
        rela_dyn = ef.get_section_by_name(".rela.dyn")
        rela_plt = ef.get_section_by_name(".rela.plt")
        plt = ef.get_section_by_name(".plt")
        text = ef.get_section_by_name(".text")
        rodata = ef.get_section_by_name(".rodata")

        text_va, text_data = text["sh_addr"], text.data()
        ro_va, ro_size, ro_off = rodata["sh_addr"], rodata["sh_size"], rodata["sh_offset"]
        ro_end = ro_va + ro_size

        # Find main in .dynsym
        main_va = None
        for s in dynsym.iter_symbols():
            if s.name == "main" and s["st_value"] != 0:
                main_va = s["st_value"]
                break

        # Map .rela.dyn epoxy_gl* pointers
        got_to_gl: dict[int, str] = {}
        for rel in rela_dyn.iter_relocations():
            si = rel["r_info_sym"]
            if si == 0:
                continue
            name = dynsym.get_symbol(si).name
            if name.startswith("epoxy_gl"):
                got_to_gl[rel["r_offset"]] = name

        # Map .rela.plt GOT slots for SDL_*, FT_*, epoxy_*
        got_to_plt_sym: dict[int, str] = {}
        for rel in rela_plt.iter_relocations():
            si = rel["r_info_sym"]
            if si == 0:
                continue
            name = dynsym.get_symbol(si).name
            if name.startswith(("SDL_", "FT_", "epoxy_")):
                got_to_plt_sym[rel["r_offset"]] = name

        # Parse .plt stubs to map plt_stub_va -> symbol name
        plt_va = plt["sh_addr"]
        plt_data = plt.data()
        stub_to_sym: dict[int, str] = {}
        # x86-64 CET/standard PLT stubs jump indirectly via `jmp [rip+disp32]` (ff 25 <disp32>)
        pos = plt_data.find(b"\xff\x25")
        while pos != -1:
            if pos + 6 <= len(plt_data):
                disp = unpack_i32(plt_data, pos + 2)[0]
                target_got = plt_va + pos + 6 + disp
                if target_got in got_to_plt_sym:
                    # Handle endbr64 (f3 0f 1e fa) 4 bytes before jmp
                    stub_start = pos - 4 if (pos >= 4 and plt_data[pos - 4 : pos] == b"\xf3\x0f\x1e\xfa") else pos
                    stub_to_sym[plt_va + stub_start] = got_to_plt_sym[target_got]
            pos = plt_data.find(b"\xff\x25", pos + 1)

        # Fallback: also map direct `call [rip+disp32]` into .got.plt slots
        plt_got_min = min(got_to_plt_sym) if got_to_plt_sym else 0
        plt_got_max = max(got_to_plt_sym) if got_to_plt_sym else -1

    # Load .eh_frame FDE ranges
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

    def read_cstr(va: int, limit: int = 100) -> str | None:
        if not (ro_va <= va < ro_end):
            return None
        off = ro_off + (va - ro_va)
        end = raw_file.find(b"\x00", off, min(len(raw_file), off + limit))
        if end == -1:
            end = min(len(raw_file), off + limit)
        s = raw_file[off:end]
        if len(s) >= 4 and all(32 <= b < 127 or b in (9, 10, 13) for b in s):
            return s.decode("ascii", errors="ignore")
        return None

    # Pre-locate key string VAs in .rodata
    key_str_vas: dict[str, list[int]] = {}
    ro_bytes = raw_file[ro_off : ro_off + ro_size]
    for ks in KEY_STRINGS:
        kb = ks.encode("ascii")
        vas = []
        p = ro_bytes.find(kb)
        while p != -1 and len(vas) < 20:
            # Find start of enclosing C string (prev null)
            s_start = ro_bytes.rfind(b"\x00", max(0, p - 256), p)
            s_start = (s_start + 1) if s_start != -1 else max(0, p - 256)
            vas.append((ro_va + s_start, ro_va + p))
            p = ro_bytes.find(kb, p + len(kb))
        key_str_vas[ks] = vas

    # Map fast lookups for key strings
    target_str_start: dict[int, list[str]] = defaultdict(list)
    for ks, pairs in key_str_vas.items():
        for s_va, m_va in pairs:
            target_str_start[s_va].append(ks)
            if m_va != s_va:
                target_str_start[m_va].append(ks)

    # Scan .text for:
    # 1) e8 rel32 / e9 rel32 -> PLT stubs (SDL_*, FT_*, epoxy_has_gl_extension)
    # 2) ff 15 / ff 25 / 48 8b / 4c 8b [rip+disp32] -> epoxy_gl* or PLT GOT
    # 3) 48 8d / 4c 8d [rip+disp32] -> .rodata strings (key strings & top 20 funcs)
    n = len(text_data)
    sdl_callers: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    ft_callers: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    other_plt_callers: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    gl_callers: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    str_callers: dict[str, list[dict]] = defaultdict(list)
    str_seen: set[tuple[str, int]] = set()
    func_sizes: dict[int, int] = {st: en - st for st, en in fdes}

    def record_sym(sym: str, insn_va: int) -> None:
        fn = enclosing_func(insn_va)
        fa = fn[0] if fn else -1
        if sym.startswith("SDL_"):
            sdl_callers[sym][fa] += 1
        elif sym.startswith("FT_"):
            ft_callers[sym][fa] += 1
        elif sym.startswith("epoxy_gl"):
            gl_callers[sym][fa] += 1
        else:
            other_plt_callers[sym][fa] += 1

    # 1) Direct call/jmp rel32 to PLT stubs
    if stub_to_sym:
        stub_min, stub_max = min(stub_to_sym), max(stub_to_sym)
        for op in (b"\xe8", b"\xe9"):
            pos = text_data.find(op)
            while pos != -1:
                if pos + 5 <= n:
                    rel = unpack_i32(text_data, pos + 1)[0]
                    tgt = text_va + pos + 5 + rel
                    if stub_min <= tgt <= stub_max:
                        sym = stub_to_sym.get(tgt)
                        if sym:
                            record_sym(sym, text_va + pos)
                pos = text_data.find(op, pos + 1)

    # 2) Indirect call/jmp/mov [rip+disp32]
    gl_min, gl_max = min(got_to_gl), max(got_to_gl)
    for pat in (b"\xff\x15", b"\xff\x25"):
        pos = text_data.find(pat)
        while pos != -1:
            if pos + 6 <= n:
                disp = unpack_i32(text_data, pos + 2)[0]
                tgt = text_va + pos + 6 + disp
                if gl_min <= tgt <= gl_max and tgt in got_to_gl:
                    record_sym(got_to_gl[tgt], text_va + pos)
                elif plt_got_min <= tgt <= plt_got_max and tgt in got_to_plt_sym:
                    record_sym(got_to_plt_sym[tgt], text_va + pos)
            pos = text_data.find(pat, pos + 1)

    for rex in (b"\x48\x8b", b"\x4c\x8b"):
        pos = text_data.find(rex)
        while pos != -1:
            if pos + 7 <= n and (text_data[pos + 2] & 0xC7) == 0x05:
                disp = unpack_i32(text_data, pos + 3)[0]
                tgt = text_va + pos + 7 + disp
                if gl_min <= tgt <= gl_max and tgt in got_to_gl:
                    record_sym(got_to_gl[tgt], text_va + pos)
            pos = text_data.find(rex, pos + 1)

    # 3) LEA [rip+disp32] into .rodata for key strings
    for rex in (b"\x48\x8d", b"\x4c\x8d"):
        pos = text_data.find(rex)
        while pos != -1:
            if pos + 7 <= n and (text_data[pos + 2] & 0xC7) == 0x05:
                disp = unpack_i32(text_data, pos + 3)[0]
                tgt = text_va + pos + 7 + disp
                if tgt in target_str_start:
                    fn = enclosing_func(text_va + pos)
                    fa = fn[0] if fn else -1
                    for ks in target_str_start[tgt]:
                        if (ks, fa) not in str_seen and len(str_callers[ks]) < 25:
                            str_seen.add((ks, fa))
                            str_callers[ks].append({
                                "func_addr": f"0x{fa:x}" if fa >= 0 else None,
                                "func_size": func_sizes.get(fa, 0),
                                "ref_from": f"0x{text_va + pos:x}",
                                "string_preview": read_cstr(tgt, 100),
                            })
            pos = text_data.find(rex, pos + 1)

    # 4) Top 20 largest functions with sample strings inside each body
    top20_fdes = sorted(fdes, key=lambda x: -(x[1] - x[0]))[:20]
    top20 = []
    for st, en in top20_fdes:
        off0 = st - text_va
        off1 = en - text_va
        chunk = text_data[off0:off1]
        samples = []
        seen_s = set()
        for rex in (b"\x48\x8d", b"\x4c\x8d"):
            p = chunk.find(rex)
            while p != -1 and len(samples) < 8:
                if p + 7 <= len(chunk) and (chunk[p + 2] & 0xC7) == 0x05:
                    disp = unpack_i32(chunk, p + 3)[0]
                    tgt = st + p + 7 + disp
                    s = read_cstr(tgt, 80)
                    if s and s not in seen_s:
                        seen_s.add(s)
                        samples.append(s)
                p = chunk.find(rex, p + 1)
        top20.append({
            "func_addr": f"0x{st:x}",
            "func_size": en - st,
            "sample_strings": samples,
        })

    def fmt_map(m: dict[str, dict[int, int]]) -> dict[str, list[dict]]:
        return {
            sym: [
                {"func_addr": f"0x{fa:x}" if fa >= 0 else None, "func_size": func_sizes.get(fa, 0), "ref_count": cnt}
                for fa, cnt in sorted(callers.items(), key=lambda x: -x[1])
            ]
            for sym, callers in sorted(m.items())
        }

    out = {
        "main_va": f"0x{main_va:x}" if main_va is not None else None,
        "total_fde_functions": len(fdes),
        "plt_stubs_mapped": len(stub_to_sym),
        "gl_syms_count": len(got_to_gl),
        "gl_syms_with_callers": len(gl_callers),
        "sdl_syms_count": len(sdl_callers),
        "ft_syms_count": len(ft_callers),
        "top_20_largest_functions": top20,
        "key_string_callers": dict(sorted(str_callers.items())),
        "sdl_callers": fmt_map(sdl_callers),
        "ft_callers": fmt_map(ft_callers),
        "other_plt_callers": fmt_map(other_plt_callers),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"main={out['main_va']} | FDEs={len(fdes)} | PLT stubs={len(stub_to_sym)} | GL={len(gl_callers)}/{len(got_to_gl)} | SDL={len(sdl_callers)} | FT={len(ft_callers)}")
    for ks in KEY_STRINGS:
        print(f"  str {ks!r:24s}: {len(str_callers.get(ks, []))} caller(s) -> {[c['func_addr'] for c in str_callers.get(ks, [])[:5]]}")


if __name__ == "__main__":
    main()

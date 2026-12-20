#!/usr/bin/env python3
"""
Lucy Engine CUDA <-> Rust extern "C" ABI Parity Checker.

Scans:
  - CUDA C/C++ declarations & definitions in cuda/include/*.h, cuda/src/*.cu, cuda/src/*.cuh
  - Rust extern "C" declarations in rust/src/**/*.rs (ignoring comments and string literals)

Verifies:
  1. Every non-POSIX Rust extern "C" symbol has at least one CUDA definition (not header-only).
  2. Parameter counts, pointer depths, scalar widths/float categories, and return types match
     between Rust declarations and CUDA definitions/headers (x86_64 LP64 ABI).
  3. Multiple Rust declarations of the same symbol (if any) have compatible signatures.
  4. With --strict-single-ffi:
       - rust/src/cuda_ffi.rs exists and declares > 0 CUDA symbols.
       - No extern "C" declarations exist outside rust/src/cuda_ffi.rs except explicitly
         allowlisted local POSIX/Linux libc symbols (`mmap`, `munmap`, `syscall`) per AGENTS.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# Local extern "C" symbols explicitly permitted outside cuda_ffi.rs per AGENTS.md
LOCAL_POSIX_ALLOWLIST = {"mmap", "munmap", "syscall"}


def strip_c_comments(text: str) -> str:
    """Strip // and /* */ comments while preserving line numbers."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_str: str | None = None
    while i < n:
        c = text[i]
        if in_str is not None:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == in_str:
                in_str = None
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
            out.append(c)
            i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            out.append("  ")
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def strip_rust_comments_and_strings(text: str) -> str:
    """Strip Rust comments (including nested /* */) and blank out string/raw-string/byte-string
    literals while preserving line numbers and the literal `"C"` directly following `extern`.
    """
    out: list[str] = []
    i = 0
    n = len(text)

    def prev_word_is_extern() -> bool:
        # Look back over already-emitted characters for `extern` followed only by whitespace
        k = len(out) - 1
        while k >= 0 and out[k] in " \t\r\n":
            k -= 1
        end = k + 1
        while k >= 0 and (out[k].isalnum() or out[k] == "_"):
            k -= 1
        word = "".join(out[k + 1:end])
        return word == "extern"

    while i < n:
        c = text[i]
        # Line comment
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Nested block comment
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            out.append("  ")
            i += 2
            depth = 1
            while i < n and depth > 0:
                if text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    out.append("  ")
                    i += 2
                    depth += 1
                elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    depth -= 1
                else:
                    out.append("\n" if text[i] == "\n" else " ")
                    i += 1
            continue
        # Raw string literal: r"...", r#"..."#, br"...", br#"..."#, cr#"..."#
        if c in ("r", "b", "c"):
            j = i
            if c in ("b", "c") and j + 1 < n and text[j + 1] == "r":
                j += 1
            if text[j] == "r":
                # Must not be part of a longer identifier
                prev_ch = text[i - 1] if i > 0 else " "
                if not (prev_ch.isalnum() or prev_ch == "_"):
                    k = j + 1
                    while k < n and text[k] == "#":
                        k += 1
                    hashes = k - (j + 1)
                    if k < n and text[k] == '"':
                        # Blank raw string content
                        end_seq = '"' + ("#" * hashes)
                        out.append(" " * (k + 1 - i))
                        i = k + 1
                        while i < n:
                            if text.startswith(end_seq, i):
                                out.append(" " * len(end_seq))
                                i += len(end_seq)
                                break
                            out.append("\n" if text[i] == "\n" else " ")
                            i += 1
                        continue
            # Byte/C normal string b"..." or c"..."
            if c in ("b", "c") and i + 1 < n and text[i + 1] == '"':
                prev_ch = text[i - 1] if i > 0 else " "
                if not (prev_ch.isalnum() or prev_ch == "_"):
                    out.append("  ")
                    i += 2
                    while i < n:
                        ch = text[i]
                        if ch == "\\" and i + 1 < n:
                            out.append(" ")
                            out.append("\n" if text[i + 1] == "\n" else " ")
                            i += 2
                            continue
                        out.append("\n" if ch == "\n" else " ")
                        i += 1
                        if ch == '"':
                            break
                    continue
        # Normal string literal "..."
        if c == '"':
            if text.startswith('"C"', i) and prev_word_is_extern():
                out.extend(list('"C"'))
                i += 3
                continue
            out.append(" ")
            i += 1
            while i < n:
                ch = text[i]
                if ch == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if text[i + 1] == "\n" else " ")
                    i += 2
                    continue
                out.append("\n" if ch == "\n" else " ")
                i += 1
                if ch == '"':
                    break
            continue
        # Character literal (distinguish from lifetimes like 'a or 'static)
        if c == "'":
            if i + 2 < n and text[i + 1] == "\\":
                # Escaped char literal '\n', '\x7f', '\u{...}'
                k = i + 2
                while k < n and text[k] != "'" and text[k] != "\n":
                    k += 1
                if k < n and text[k] == "'":
                    out.append(" " * (k + 1 - i))
                    i = k + 1
                    continue
            elif i + 2 < n and text[i + 2] == "'" and text[i + 1] != "\n":
                out.append("   ")
                i += 3
                continue
        out.append(c)
        i += 1
    return "".join(out)


def strip_c_preproc(text: str, take_else: bool = False) -> str:
    """Blank out preprocessor directives and resolve #if/#else/#endif so braces stay balanced."""
    lines = text.splitlines(keepends=True)
    stack: list[int] = []
    has_alt: dict[int, bool] = {}
    is_if0: dict[int, bool] = {}
    in_cont = False
    for idx, ln in enumerate(lines):
        if in_cont:
            in_cont = ln.rstrip("\r\n").endswith("\\")
            continue
        st = ln.lstrip()
        if st.startswith("#"):
            in_cont = ln.rstrip("\r\n").endswith("\\")
            d = st[1:].lstrip()
            if re.match(r"^(?:ifdef|ifndef|if)\b", d):
                stack.append(idx)
                has_alt[idx] = False
                is_if0[idx] = bool(re.match(r"^if\s+0\b", d))
            elif re.match(r"^(?:elif|else)\b", d):
                if stack:
                    has_alt[stack[-1]] = True
            elif re.match(r"^endif\b", d):
                if stack:
                    stack.pop()

    out: list[str] = []
    frames: list[list[int]] = []
    in_cont = False
    for idx, ln in enumerate(lines):
        nl = "\n" if ln.endswith("\n") else ""
        if in_cont:
            in_cont = ln.rstrip("\r\n").endswith("\\")
            out.append(nl)
            continue
        st = ln.lstrip()
        if st.startswith("#"):
            in_cont = ln.rstrip("\r\n").endswith("\\")
            d = st[1:].lstrip()
            if re.match(r"^(?:ifdef|ifndef|if)\b", d):
                frames.append([idx, 0])
            elif re.match(r"^(?:elif|else)\b", d):
                if frames:
                    frames[-1][1] += 1
            elif re.match(r"^endif\b", d):
                if frames:
                    frames.pop()
            out.append(nl)
            continue

        active = True
        for if_idx, arm in frames:
            if is_if0.get(if_idx, False):
                if arm == 0:
                    active = False
                    break
                continue
            if has_alt.get(if_idx, False):
                want_arm = 1 if take_else else 0
                if arm != want_arm:
                    active = False
                    break
        out.append(ln if active else nl)
    return "".join(out)


def split_top_level_args(param_str: str) -> list[str]:
    s = param_str.strip()
    if not s or s == "void":
        return []
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in s:
        if ch in "([<{":
            depth += 1
            cur.append(ch)
        elif ch in ")]>}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            item = "".join(cur).strip()
            if item:
                parts.append(item)
            cur = []
        else:
            cur.append(ch)
    last = "".join(cur).strip()
    if last:
        parts.append(last)
    return parts


def find_matching(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    n = len(text)
    i = open_idx
    in_str: str | None = None
    while i < n:
        c = text[i]
        if in_str is not None:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == in_str:
                in_str = None
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
            i += 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def line_of(text: str, idx: int) -> int:
    return text.count("\n", 0, idx) + 1


# Canonical x86_64 Linux LP64 ABI type normalization
def normalize_c_abi_type(raw_decl: str, is_ret: bool = False) -> str:
    """Normalize a C/CUDA parameter declaration or return type into canonical LP64 ABI tag."""
    s = raw_decl.strip()
    # Strip default parameter value if any
    if not is_ret and "=" in s:
        s = s.split("=", 1)[0].strip()
    # Strip qualifiers / storage specifiers
    s = re.sub(r"\b(?:__restrict__|__restrict|restrict|const|volatile|struct|enum|inline|__host__|extern)\b", " ", s)
    s = " ".join(s.split())
    # Array parameter `T name[N]` decays to `T*`
    is_array = bool(re.search(r"\[[^\]]*\]\s*$", s))
    if is_array:
        s = re.sub(r"\[[^\]]*\]\s*$", "", s).strip()
    # Count pointer depth (typedefs `v100_graph_handle_t`, `cudaStream_t`, `cudaEvent_t` are opaque pointers)
    opaque_ptr = 1 if any(t in ("v100_graph_handle_t", "cudaStream_t", "cudaEvent_t") for t in s.replace("*", " ").split()) else 0
    ptr_depth = s.count("*") + (1 if is_array else 0) + opaque_ptr
    if ptr_depth >= 2:
        return f"ptr{ptr_depth}"
    if ptr_depth == 1:
        return "ptr1"
    # Strip parameter identifier if present (last identifier when > 1 token)
    if not is_ret:
        tokens = s.split()
        # Keep multi-word integer types like `unsigned long long`, `long long`, `unsigned int`
        c_type_words = {
            "void", "bool", "char", "short", "int", "long", "float", "double",
            "signed", "unsigned", "size_t", "ssize_t", "ptrdiff_t", "uintptr_t", "intptr_t",
            "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t",
            "int64_t", "uint64_t", "cudaStream_t", "cudaEvent_t",
            "v100_status_t", "v100_quant_t", "v100_gemm_lut_entry_t", "v100_relax_cfg_t",
        }
        if len(tokens) >= 2 and tokens[-1] not in c_type_words:
            tokens = tokens[:-1]
        s = " ".join(tokens)
    s = " ".join(s.split())
    c_map = {
        "void": "void",
        "bool": "bool",
        "int8_t": "i8", "signed char": "i8", "char": "i8",
        "uint8_t": "u8", "unsigned char": "u8",
        "int16_t": "i16", "short": "i16", "short int": "i16",
        "uint16_t": "u16", "unsigned short": "u16", "unsigned short int": "u16",
        "int": "i32", "signed int": "i32", "int32_t": "i32",
        "v100_status_t": "i32", "v100_quant_t": "i32",
        "unsigned": "u32", "unsigned int": "u32", "uint32_t": "u32",
        "int64_t": "i64", "long": "i64", "long int": "i64", "long long": "i64", "long long int": "i64", "ssize_t": "i64", "intptr_t": "i64",
        "uint64_t": "u64", "size_t": "u64", "unsigned long": "u64", "unsigned long int": "u64", "unsigned long long": "u64", "unsigned long long int": "u64", "uintptr_t": "u64",
        "float": "f32",
        "double": "f64",
        "cudaStream_t": "ptr1",
        "cudaEvent_t": "ptr1",
        "v100_gemm_lut_entry_t": "struct:V100GemmLutEntry",
        "v100_relax_cfg_t": "struct:V100RelaxCfg",
    }
    return c_map.get(s, f"unknown_c:{s}")


def normalize_rust_abi_type(ty: str) -> str:
    """Normalize a Rust FFI type into canonical x86_64 Linux LP64 ABI tag."""
    s = normalize_rust_type(ty)
    if s == "()":
        return "void"
    # Count leading pointer prefixes (`*const`, `*mut`, with or without intervening spaces)
    ptr_depth = 0
    rem = s
    while True:
        if rem.startswith("*const") and (len(rem) == 6 or rem[6] in " *"):
            ptr_depth += 1; rem = rem[6:].strip()
        elif rem.startswith("*mut") and (len(rem) == 4 or rem[4] in " *"):
            ptr_depth += 1; rem = rem[4:].strip()
        else:
            break
    if ptr_depth >= 2:
        return f"ptr{ptr_depth}"
    if ptr_depth == 1:
        return "ptr1"
    r_map = {
        "bool": "bool",
        "i8": "i8", "u8": "u8",
        "i16": "i16", "u16": "u16",
        "i32": "i32", "V100Status": "i32", "V100Quant": "i32",
        "u32": "u32",
        "i64": "i64", "isize": "i64",
        "u64": "u64", "usize": "u64",
        "f32": "f32", "f64": "f64",
        "V100GemmLutEntry": "struct:V100GemmLutEntry",
        "V100RelaxCfg": "struct:V100RelaxCfg",
    }
    return r_map.get(rem, f"unknown_rs:{rem}")


def parse_c_extern_c_block(body: str, base_line: int, rel_path: str, out: dict, seen: set):
    """Parse top-level function declarations/definitions inside an extern 'C' { ... } block."""
    i = 0
    n = len(body)
    while i < n:
        while i < n and body[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        rem = body[i:]
        if re.match(r"^(?:typedef|struct|enum|union)\b", rem):
            j = i
            while j < n and body[j] not in ";{":
                j += 1
            if j < n and body[j] == "{":
                end_b = find_matching(body, j, "{", "}")
                if end_b < 0:
                    break
                j = end_b + 1
            while j < n and body[j] != ";":
                j += 1
            i = j + 1
            continue
        paren = -1
        j = i
        while j < n and body[j] not in ";{":
            if body[j] == "(":
                paren = j
                break
            j += 1
        if paren < 0:
            if j < n and body[j] == "{":
                end_b = find_matching(body, j, "{", "}")
                i = (end_b + 1) if end_b >= 0 else n
            else:
                i = j + 1
            continue
        prefix = body[i:paren].strip()
        close_p = find_matching(body, paren, "(", ")")
        if close_p < 0:
            break
        params_str = body[paren + 1:close_p]
        k = close_p + 1
        while k < n and body[k] not in ";{":
            k += 1
        if k >= n:
            break
        is_def = body[k] == "{"
        if is_def:
            end_b = find_matching(body, k, "{", "}")
            next_i = (end_b + 1) if end_b >= 0 else n
        else:
            next_i = k + 1

        m_name = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", prefix)
        if m_name and not re.search(r"\bstatic\b", prefix):
            name = m_name.group(1)
            ret = prefix[:m_name.start()].strip()
            if ret and name not in {"if", "for", "while", "switch", "return"}:
                args = split_top_level_args(params_str)
                ln = base_line + body.count("\n", 0, i)
                abi_ret = normalize_c_abi_type(ret, is_ret=True)
                abi_params = [normalize_c_abi_type(a, is_ret=False) for a in args]
                abi_sig = f"({', '.join(abi_params)}) -> {abi_ret}"
                key = (rel_path, ln, name, len(args), is_def, abi_sig)
                if key not in seen:
                    seen.add(key)
                    out[name].append({
                        "file": rel_path,
                        "line": ln,
                        "argc": len(args),
                        "is_def": is_def,
                        "ret": " ".join(ret.split()),
                        "params": [" ".join(a.split()) for a in args],
                        "abi_sig": abi_sig,
                    })
        i = next_i


def parse_cuda_file(path: Path, root: Path, out: dict):
    raw = path.read_text(encoding="utf-8", errors="replace")
    nocomments = strip_c_comments(raw)
    rel = path.relative_to(root).as_posix()
    seen: set = set()
    ext_re = re.compile(r'\bextern\s+"C"\s*')

    for take_else in (False, True):
        cleaned = strip_c_preproc(nocomments, take_else=take_else)
        pos = 0
        n = len(cleaned)
        while True:
            m = ext_re.search(cleaned, pos)
            if not m:
                break
            idx = m.end()
            if idx >= n:
                break
            if cleaned[idx] == "{":
                end_b = find_matching(cleaned, idx, "{", "}")
                if end_b < 0:
                    break
                body = cleaned[idx + 1:end_b]
                parse_c_extern_c_block(body, line_of(cleaned, idx + 1), rel, out, seen)
                pos = end_b + 1
            else:
                paren = cleaned.find("(", idx)
                semi = cleaned.find(";", idx)
                if paren < 0 or (semi >= 0 and semi < paren):
                    pos = idx + 1
                    continue
                prefix = cleaned[idx:paren].strip()
                close_p = find_matching(cleaned, paren, "(", ")")
                if close_p < 0:
                    break
                params_str = cleaned[paren + 1:close_p]
                k = close_p + 1
                while k < n and cleaned[k] not in ";{":
                    k += 1
                if k >= n:
                    break
                is_def = cleaned[k] == "{"
                end_pos = find_matching(cleaned, k, "{", "}") + 1 if is_def else k + 1
                m_name = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", prefix)
                if m_name:
                    name = m_name.group(1)
                    ret = prefix[:m_name.start()].strip()
                    if ret:
                        args = split_top_level_args(params_str)
                        ln = line_of(cleaned, m.start())
                        abi_ret = normalize_c_abi_type(ret, is_ret=True)
                        abi_params = [normalize_c_abi_type(a, is_ret=False) for a in args]
                        abi_sig = f"({', '.join(abi_params)}) -> {abi_ret}"
                        key = (rel, ln, name, len(args), is_def, abi_sig)
                        if key not in seen:
                            seen.add(key)
                            out[name].append({
                                "file": rel,
                                "line": ln,
                                "argc": len(args),
                                "is_def": is_def,
                                "ret": " ".join(ret.split()),
                                "params": [" ".join(a.split()) for a in args],
                                "abi_sig": abi_sig,
                            })
                pos = max(end_pos, idx + 1)


def normalize_rust_type(ty: str) -> str:
    s = " ".join(ty.strip().split())
    s = s.replace("std::ffi::c_void", "c_void")
    s = s.replace("core::ffi::c_void", "c_void")
    s = s.replace("std::os::raw::c_void", "c_void")
    s = s.replace("std::os::raw::c_int", "i32")
    s = s.replace("std::ffi::c_int", "i32")
    s = s.replace("std::os::raw::c_char", "i8")
    s = s.replace("std::ffi::c_char", "i8")
    s = s.replace("crate::ffi::", "")
    s = re.sub(r"\s*\*\s*const\s+", "*const ", s)
    s = re.sub(r"\s*\*\s*mut\s+", "*mut ", s)
    return s


def parse_rust_file(path: Path, root: Path, out: dict):
    raw = path.read_text(encoding="utf-8", errors="replace")
    cleaned = strip_rust_comments_and_strings(raw)
    rel = path.relative_to(root).as_posix()

    ext_re = re.compile(r'\bextern\s+"C"\s*\{')
    pos = 0
    while True:
        m = ext_re.search(cleaned, pos)
        if not m:
            break
        open_b = m.end() - 1
        end_b = find_matching(cleaned, open_b, "{", "}")
        if end_b < 0:
            break
        block = cleaned[open_b + 1:end_b]
        base_line = line_of(cleaned, open_b + 1)

        fn_re = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
        fpos = 0
        while True:
            fm = fn_re.search(block, fpos)
            if not fm:
                break
            name = fm.group(1)
            paren = fm.end() - 1
            close_p = find_matching(block, paren, "(", ")")
            if close_p < 0:
                break
            semi = block.find(";", close_p + 1)
            if semi < 0:
                break
            params_raw = block[paren + 1:close_p]
            ret_raw = block[close_p + 1:semi].strip()
            if ret_raw.startswith("->"):
                ret_ty = normalize_rust_type(ret_raw[2:])
            else:
                ret_ty = "()"
            params_list = split_top_level_args(params_raw)
            param_types: list[str] = []
            param_full: list[str] = []
            for p in params_list:
                p_clean = " ".join(p.split())
                param_full.append(p_clean)
                if ":" in p_clean:
                    _, ty = p_clean.split(":", 1)
                    param_types.append(normalize_rust_type(ty))
                else:
                    param_types.append(normalize_rust_type(p_clean))
            norm_sig = f"({', '.join(param_types)}) -> {ret_ty}"
            abi_params = [normalize_rust_abi_type(t) for t in param_types]
            abi_ret = normalize_rust_abi_type(ret_ty)
            abi_sig = f"({', '.join(abi_params)}) -> {abi_ret}"
            ln = base_line + block.count("\n", 0, fm.start())
            out[name].append({
                "file": rel,
                "line": ln,
                "argc": len(param_types),
                "ret": ret_ty,
                "param_types": param_types,
                "params_full": param_full,
                "norm_sig": norm_sig,
                "abi_sig": abi_sig,
            })
            fpos = semi + 1
        pos = end_b + 1


def check_repo(root: Path, strict_single_ffi: bool = False, dump_path: Path | None = None) -> tuple[int, str]:
    root = root.resolve()
    cuda_syms: dict[str, list[dict]] = defaultdict(list)
    rust_syms: dict[str, list[dict]] = defaultdict(list)

    cuda_files = (
        sorted((root / "cuda" / "include").glob("*.h"))
        + sorted((root / "cuda" / "src").rglob("*.cu"))
        + sorted((root / "cuda" / "src").rglob("*.cuh"))
    )
    for cf in cuda_files:
        parse_cuda_file(cf, root, cuda_syms)

    rust_files = sorted((root / "rust" / "src").rglob("*.rs"))
    for rf in rust_files:
        parse_rust_file(rf, root, rust_syms)

    errors: list[str] = []
    duplicate_rust_syms = 0
    conflicting_rust_sigs = 0
    non_posix_rust_syms = 0
    outside_single_ffi: list[str] = []

    if strict_single_ffi:
        if not (root / "rust" / "src" / "cuda_ffi.rs").is_file():
            errors.append("MISSING SINGLE FFI FILE: rust/src/cuda_ffi.rs does not exist")
        if not cuda_files:
            errors.append("NO CUDA FILES FOUND under cuda/include or cuda/src")

    for name in sorted(rust_syms.keys()):
        decls = rust_syms[name]
        if name in LOCAL_POSIX_ALLOWLIST:
            continue
        non_posix_rust_syms += 1
        if len(decls) > 1:
            duplicate_rust_syms += 1
        sigs = sorted({d["norm_sig"] for d in decls})
        if len(sigs) > 1:
            conflicting_rust_sigs += 1
            locs = ", ".join(f"{d['file']}:{d['line']} => {d['norm_sig']}" for d in decls)
            errors.append(f"CONFLICTING RUST SIGNATURES for `{name}`: {locs}")

        if strict_single_ffi:
            for d in decls:
                if d["file"] != "rust/src/cuda_ffi.rs":
                    outside_single_ffi.append(f"{d['file']}:{d['line']} `{name}`")

        c_entries = cuda_syms.get(name, [])
        if not c_entries:
            locs = ", ".join(f"{d['file']}:{d['line']}" for d in decls)
            errors.append(f"MISSING IN CUDA: `{name}` declared in Rust ({locs})")
            continue

        c_defs = [c for c in c_entries if c["is_def"]]
        if not c_defs:
            clocs = ", ".join(f"{c['file']}:{c['line']}" for c in c_entries)
            errors.append(f"NO CUDA DEFINITION (header-only prototype): `{name}` ({clocs})")

        c_abi_sigs = sorted({c["abi_sig"] for c in c_entries})
        if len(c_abi_sigs) > 1:
            clocs = ", ".join(f"{c['file']}:{c['line']} => {c['abi_sig']}" for c in c_entries)
            errors.append(f"INCONSISTENT CUDA ABI SIGNATURES for `{name}`: {clocs}")
        for d in decls:
            if d["abi_sig"] not in c_abi_sigs:
                clocs = ", ".join(f"{c['file']}:{c['line']} => {c['abi_sig']}" for c in c_entries)
                errors.append(
                    f"ABI SIGNATURE MISMATCH for `{name}`: Rust {d['file']}:{d['line']} has {d['abi_sig']}, CUDA has {clocs}"
                )

    if strict_single_ffi and non_posix_rust_syms == 0:
        errors.append("EMPTY CUDA FFI: rust/src/cuda_ffi.rs declares 0 non-POSIX symbols")

    if outside_single_ffi:
        errors.append(
            f"OUTSIDE SINGLE FFI ({len(outside_single_ffi)} decls outside rust/src/cuda_ffi.rs): "
            + ", ".join(outside_single_ffi[:10])
            + (" ..." if len(outside_single_ffi) > 10 else "")
        )

    if dump_path:
        payload = {
            "cuda_files": len(cuda_files),
            "cuda_unique_symbols": len(cuda_syms),
            "rust_files": len(rust_files),
            "rust_unique_non_posix_symbols": non_posix_rust_syms,
            "rust_duplicate_symbols": duplicate_rust_syms,
            "rust_conflicting_signatures": conflicting_rust_sigs,
            "rust_symbols": {k: v for k, v in sorted(rust_syms.items())},
            "cuda_symbols": {k: v for k, v in sorted(cuda_syms.items()) if k in rust_syms},
            "errors": errors,
        }
        dump_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"[ABI PARITY] cuda_files={len(cuda_files)} cuda_syms={len(cuda_syms)} "
        f"rust_non_posix_syms={non_posix_rust_syms} dup_syms={duplicate_rust_syms} "
        f"sig_conflicts={conflicting_rust_sigs} errors={len(errors)}"
    ]
    for e in errors:
        lines.append(f"  ERROR: {e}")
    return (1 if errors else 0), "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Check CUDA <-> Rust extern 'C' ABI parity.")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--strict-single-ffi", action="store_true",
                    help="Enforce single FFI in rust/src/cuda_ffi.rs (except mmap/munmap/syscall) and non-empty symbols")
    ap.add_argument("--dump-rust-ffi", type=Path, default=None,
                    help="Write full Rust/CUDA FFI inventory JSON to this path")
    args = ap.parse_args()
    rc, report = check_repo(args.root, strict_single_ffi=args.strict_single_ffi, dump_path=args.dump_rust_ffi)
    print(report)
    return rc


if __name__ == "__main__":
    sys.exit(main())

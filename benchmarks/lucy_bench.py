#!/usr/bin/env python3
"""Lucy Bench Standard v1 — Official unified benchmark harness.

Pure Python 3 stdlib (zero external pip dependencies). Implements:
  - Track 1 (c1):      10 canonical domains (EN 5 + KO 5), T=0.0 vs T=0.7,
                       E[tau] capture, strict JSON Schema validation, 0-mismatch check
  - Track 2 (batch):   Concurrency scaling (C=1..64) across sjson / ko_biz / code
  - Track 3 (longctx): Cold prefill (4K/16K/32K) + warm prefix cache hit + multi-turn
  - Track 4 (offload): Low-VRAM / hybrid offload metadata & C=1 profile
  - Track 5 (gates):   bad=0, JSON schema 100%, 0 mismatch, CUDA Xid delta=0, meta.json
"""

import argparse
import concurrent.futures
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

SUITE_VERSION = "lucy-bench-v1"

# ---------------------------------------------------------------------------
# Canonical Track 1 — 10-Domain Prompt & Strict JSON Schema Suite (Frozen v1)
# ---------------------------------------------------------------------------

EN_GUIDED_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "service": {"type": "string"},
        "region": {"type": "string", "enum": ["us-east", "eu-west", "ap-northeast"]},
        "replicas": {"type": "integer"},
        "healthy": {"type": "boolean"},
        "latency_ms": {"type": "number"},
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "gpu_util": {"type": "integer"},
                    "status": {"type": "string", "enum": ["online", "draining", "standby"]},
                },
                "required": ["id", "gpu_util", "status"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["service", "region", "replicas", "healthy", "latency_ms", "nodes"],
    "additionalProperties": False,
}

KO_GUIDED_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "행사명": {"type": "string"},
        "장소": {"type": "string"},
        "좌석수": {"type": "integer"},
        "예매가능": {"type": "boolean"},
        "등급": {"type": "string", "enum": ["VIP", "R", "S", "A"]},
        "일정": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "회차": {"type": "integer"},
                    "시간": {"type": "string"},
                    "상태": {"type": "string", "enum": ["확정", "대기", "매진"]},
                },
                "required": ["회차", "시간", "상태"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["행사명", "장소", "좌석수", "예매가능", "등급", "일정"],
    "additionalProperties": False,
}

TRACK1_DOMAINS: List[Dict[str, Any]] = [
    {
        "id": "en_struct_200",
        "lang": "EN",
        "label": "EN Structured (1->200)",
        "label_ko": "EN 구조화 (1->200)",
        "kind": "structured",
        "max_tokens": 256,
        "prompt": "Output the integers from 1 to 200 separated by single spaces on one line, with no extra commentary.",
    },
    {
        "id": "en_code",
        "lang": "EN",
        "label": "EN Code",
        "label_ko": "EN 코드 (Code)",
        "kind": "code",
        "max_tokens": 256,
        "prompt": (
            "Write a clean Python 3 implementation of an O(1) LRU cache class with get(key), put(key, value), "
            "and stats() methods using a custom doubly linked list (no OrderedDict). Include brief docstrings."
        ),
    },
    {
        "id": "en_json_free",
        "lang": "EN",
        "label": "EN JSON Free",
        "label_ko": "EN JSON 자유",
        "kind": "json_free",
        "max_tokens": 256,
        "prompt": (
            "Return a single valid JSON object describing a 4-GPU inference cluster with keys "
            "cluster_name, gpus (list of 4 objects with id, vram_gb, temp_c, active), and summary."
        ),
    },
    {
        "id": "en_json_guided",
        "lang": "EN",
        "label": "EN JSON Guided",
        "label_ko": "EN JSON 가이드",
        "kind": "json_guided",
        "max_tokens": 256,
        "prompt": (
            "Generate a realistic cluster health report for service 'lucy-gateway' in region 'ap-northeast' "
            "with 3 replicas and 3 nodes."
        ),
        "json_schema": {"name": "cluster_health", "strict": True, "schema": EN_GUIDED_SCHEMA},
    },
    {
        "id": "en_prose",
        "lang": "EN",
        "label": "EN Prose",
        "label_ko": "EN 산문 (Prose)",
        "kind": "prose",
        "max_tokens": 256,
        "prompt": (
            "Explain in clear technical prose why memory bandwidth dominates single-user autoregressive LLM "
            "decoding and how speculative decoding converts a memory-bound phase into a compute-efficient batch verification."
        ),
    },
    {
        "id": "ko_struct_200",
        "lang": "KO",
        "label": "KO Structured (1->200)",
        "label_ko": "KO 구조화 (1->200)",
        "kind": "structured",
        "max_tokens": 256,
        "prompt": "설명 없이 1부터 200까지의 정수를 공백 하나로 구분해 한 줄로 차례대로 출력하세요.",
    },
    {
        "id": "ko_code",
        "lang": "KO",
        "label": "KO Code",
        "label_ko": "KO 코드 (Code)",
        "kind": "code",
        "max_tokens": 256,
        "prompt": (
            "파이썬 3으로 지연 시간(ms) 목록에서 p50, p95, p99와 이동 평균을 계산하는 LatencyTracker 클래스를 "
            "한국어 주석과 함께 깔끔하게 작성하세요."
        ),
    },
    {
        "id": "ko_json_free",
        "lang": "KO",
        "label": "KO JSON Free",
        "label_ko": "KO JSON 자유",
        "kind": "json_free",
        "max_tokens": 256,
        "prompt": (
            "서울에서 열리는 클래식 갈라 콘서트 기획안을 단일 JSON 객체로 작성하세요. "
            "키: 제목, 공연장, 날짜, 출연진(3명 배열), 예산항목(항목명·금액 3개 배열)."
        ),
    },
    {
        "id": "ko_json_guided",
        "lang": "KO",
        "label": "KO JSON Guided",
        "label_ko": "KO JSON 가이드",
        "kind": "json_guided",
        "max_tokens": 256,
        "prompt": (
            "예술의전당 콘서트홀에서 열리는 '2026 겨울 교향악 축제' 공연 정보를 스키마에 맞춰 "
            "3개 회차 일정으로 생성하세요."
        ),
        "json_schema": {"name": "concert_schedule", "strict": True, "schema": KO_GUIDED_SCHEMA},
    },
    {
        "id": "ko_prose",
        "lang": "KO",
        "label": "KO Prose",
        "label_ko": "KO 산문 (Prose)",
        "kind": "prose",
        "max_tokens": 256,
        "prompt": (
            "혼합 전문가(MoE) 대규모 언어 모델을 VRAM이 제한된 GPU에서 서빙할 때 전문가 단위 LRU 캐시와 "
            "CPU SIMD 병렬 실행이 지연 시간을 어떻게 줄이는지 자연스러운 한국어 산문으로 설명하세요."
        ),
    },
]

BATCH_WORKLOADS: Dict[str, Dict[str, Any]] = {
    "sjson": {
        "prompt": "Return a JSON array of 6 items, each with id (1..6), sku ('ITEM-001'..), qty, and price_krw. JSON only.",
        "max_tokens": 192,
    },
    "ko_biz": {
        "prompt": "공연 제작사 운영 회의에서 티켓 예매율 제고 방안 3가지를 항목별로 간결하게 보고서 형식으로 정리하세요.",
        "max_tokens": 192,
    },
    "code": {
        "prompt": "Write a Python function merge_intervals(intervals) with type hints and 3 unit assertions.",
        "max_tokens": 192,
    },
}

# ---------------------------------------------------------------------------
# Pure-Python Strict JSON Schema Validator & Output Sanity Checker
# ---------------------------------------------------------------------------

def strip_code_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        nl = s.find("\n")
        if nl != -1:
            s = s[nl + 1:]
        if s.endswith("```"):
            s = s[:-3]
    return s.strip()


def validate_json_schema(val: Any, schema: Dict[str, Any], path: str = "$") -> List[str]:
    errs: List[str] = []
    st = schema.get("type")
    if st == "object":
        if not isinstance(val, dict):
            return [f"{path}: expected object, got {type(val).__name__}"]
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in val:
                errs.append(f"{path}: missing required key '{req}'")
        if schema.get("additionalProperties") is False:
            for k in val:
                if k not in props:
                    errs.append(f"{path}: unexpected additional key '{k}'")
        for k, v in val.items():
            if k in props:
                errs.extend(validate_json_schema(v, props[k], f"{path}.{k}"))
    elif st == "array":
        if not isinstance(val, list):
            return [f"{path}: expected array, got {type(val).__name__}"]
        if "minItems" in schema and len(val) < schema["minItems"]:
            errs.append(f"{path}: len {len(val)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(val) > schema["maxItems"]:
            errs.append(f"{path}: len {len(val)} > maxItems {schema['maxItems']}")
        item_sch = schema.get("items")
        if isinstance(item_sch, dict):
            for idx, it in enumerate(val):
                errs.extend(validate_json_schema(it, item_sch, f"{path}[{idx}]"))
    elif st == "string":
        if not isinstance(val, str):
            return [f"{path}: expected string, got {type(val).__name__}"]
    elif st == "integer":
        if isinstance(val, bool) or not isinstance(val, int):
            return [f"{path}: expected integer, got {type(val).__name__}"]
    elif st == "number":
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return [f"{path}: expected number, got {type(val).__name__}"]
    elif st == "boolean":
        if not isinstance(val, bool):
            return [f"{path}: expected boolean, got {type(val).__name__}"]
    elif st == "null":
        if val is not None:
            return [f"{path}: expected null, got {type(val).__name__}"]
    if "enum" in schema and val not in schema["enum"]:
        errs.append(f"{path}: value {val!r} not in enum {schema['enum']!r}")
    if "const" in schema and val != schema["const"]:
        errs.append(f"{path}: value {val!r} != const {schema['const']!r}")
    return errs


def is_bad_output(text: str, ct: int) -> Tuple[bool, str]:
    if ct <= 0 or not text.strip():
        return True, "empty_output"
    if "!!!!" * 4 in text or "\ufffd\ufffd\ufffd" in text:
        return True, "garble_pattern"
    if re.search(r"(.)\1{31,}", text):
        return True, "char_collapse"
    if "NaN" in text and text.count("NaN") >= 4:
        return True, "nan_spam"
    return False, ""


# ---------------------------------------------------------------------------
# HTTP / SSE OpenAI Client & Telemetry Helpers
# ---------------------------------------------------------------------------

def http_get_json(url: str, timeout: float = 10.0) -> Optional[Dict[str, Any]]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def run_sse_request(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float = 0.9,
    seed: Optional[int] = None,
    json_schema: Optional[Dict[str, Any]] = None,
    timeout: float = 300.0,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temperature > 0.0:
        payload["top_p"] = top_p
    if seed is not None:
        payload["seed"] = seed
    if json_schema is not None:
        payload["response_format"] = {"type": "json_schema", "json_schema": json_schema}

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first: Optional[float] = None
    chunks: List[str] = []
    usage: Dict[str, Any] = {}
    finish_reason: str = ""
    headers_out: Dict[str, str] = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        headers_out = {k.lower(): v for k, v in resp.headers.items()}
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except Exception:
                continue
            if "usage" in obj and isinstance(obj["usage"], dict):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                ch = choices[0]
                delta = ch.get("delta") or {}
                content = delta.get("content")
                if content:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(content)
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]

    t_end = time.perf_counter()
    wall_s = max(t_end - t0, 1e-6)
    ttft_s = (t_first - t0) if t_first is not None else wall_s
    text = "".join(chunks)
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    gen_dt = max(wall_s - ttft_s, 1e-6)
    gen_tps = ((ct - 1) / gen_dt) if ct > 1 else (ct / wall_s)
    wall_tps = ct / wall_s

    spec_steps = int(usage.get("spec_steps", 0))
    spec_emitted = int(usage.get("spec_emitted_tokens", 0))
    spec_tau = usage.get("spec_mean_accept")
    if spec_tau is None:
        if spec_steps > 0:
            spec_tau = spec_emitted / spec_steps
        elif "x-lucy-spec-mean-accept" in headers_out:
            try:
                spec_tau = float(headers_out["x-lucy-spec-mean-accept"])
            except ValueError:
                spec_tau = None

    bad, bad_reason = is_bad_output(text, ct)
    res: Dict[str, Any] = {
        "pt": pt,
        "ct": ct,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "wall_s": round(wall_s, 4),
        "gen_tps": round(gen_tps, 2),
        "wall_tps": round(wall_tps, 2),
        "spec_steps": spec_steps,
        "spec_emitted_tokens": spec_emitted,
        "e_tau": round(float(spec_tau), 3) if spec_tau is not None else None,
        "finish_reason": finish_reason,
        "bad": bad,
        "bad_reason": bad_reason,
        "text": text,
    }
    if json_schema is not None:
        raw_j = strip_code_fences(text)
        try:
            parsed = json.loads(raw_j)
            errs = validate_json_schema(parsed, json_schema["schema"])
            res["json_valid"] = True
            res["schema_valid"] = len(errs) == 0
            res["schema_errors"] = errs[:5]
        except Exception as exc:
            res["json_valid"] = False
            res["schema_valid"] = False
            res["schema_errors"] = [f"json_parse_error: {exc}"]
    elif "json" in prompt.lower() or "JSON" in prompt:
        raw_j = strip_code_fences(text)
        try:
            json.loads(raw_j)
            res["json_valid"] = True
        except Exception:
            res["json_valid"] = False
    return res


# ---------------------------------------------------------------------------
# System Metadata & Hardware Gate Probes
# ---------------------------------------------------------------------------

def count_dmesg_xid() -> Optional[int]:
    try:
        out = subprocess.check_output(["dmesg"], stderr=subprocess.DEVNULL, text=True, timeout=5)
        return sum(1 for ln in out.splitlines() if "NVRM: Xid" in ln)
    except Exception:
        return None


def probe_nvidia_smi() -> List[Dict[str, Any]]:
    try:
        q = "index,name,memory.used,memory.total,clocks.current.mem,clocks.current.graphics,power.limit,utilization.gpu"
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        )
        gpus = []
        for ln in out.strip().splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 8:
                gpus.append({
                    "index": int(parts[0]),
                    "name": parts[1],
                    "vram_used_mib": int(float(parts[2])),
                    "vram_total_mib": int(float(parts[3])),
                    "mem_clk_mhz": parts[4],
                    "gfx_clk_mhz": parts[5],
                    "power_limit_w": parts[6],
                    "gpu_util_pct": parts[7],
                })
        return gpus
    except Exception:
        return []


def detect_model_name(base_url: str, override: Optional[str]) -> str:
    if override:
        return override
    m = http_get_json(base_url.rstrip("/") + "/v1/models")
    if m and isinstance(m.get("data"), list) and m["data"]:
        mid = m["data"][0].get("id")
        if mid:
            return str(mid)
    return "lucy-qwen4-35b-a3b"


# ---------------------------------------------------------------------------
# Track Runners
# ---------------------------------------------------------------------------

def run_track1_c1(
    base_url: str,
    model: str,
    temps: List[float],
    repeat: int,
    warmup: int,
    verify_ref: Optional[Dict[str, str]],
    save_ref_map: Dict[str, str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"temps": {}, "mismatches": [], "schema_pass": 0, "schema_total": 0, "bad_count": 0}
    for temp in temps:
        tkey = f"{temp:.1f}"
        dom_results: Dict[str, Any] = {}
        if warmup > 0:
            for _ in range(warmup):
                run_sse_request(base_url, model, "Reply OK.", 16, temp, seed=42)
        for dom in TRACK1_DOMAINS:
            did = dom["id"]
            runs = []
            for rep in range(repeat):
                seed = 101 + rep * 101 if temp > 0.0 else 42
                r = run_sse_request(
                    base_url, model, dom["prompt"], dom["max_tokens"],
                    temperature=temp, top_p=0.9, seed=seed,
                    json_schema=dom.get("json_schema"),
                )
                runs.append(r)
            gen_tps_med = round(statistics.median(r["gen_tps"] for r in runs), 2)
            wall_tps_med = round(statistics.median(r["wall_tps"] for r in runs), 2)
            ttft_med = round(statistics.median(r["ttft_ms"] for r in runs), 2)
            taus = [r["e_tau"] for r in runs if r["e_tau"] is not None]
            e_tau_med = round(statistics.median(taus), 3) if taus else None
            first = runs[0]
            any_bad = any(r["bad"] for r in runs)
            if any_bad:
                out["bad_count"] += 1
            entry: Dict[str, Any] = {
                "label": dom["label"],
                "label_ko": dom["label_ko"],
                "lang": dom["lang"],
                "kind": dom["kind"],
                "pt": first["pt"],
                "ct": first["ct"],
                "ttft_ms": ttft_med,
                "gen_tps": gen_tps_med,
                "wall_tps": wall_tps_med,
                "e_tau": e_tau_med,
                "spec_steps": first["spec_steps"],
                "spec_emitted_tokens": first["spec_emitted_tokens"],
                "bad": any_bad,
                "repeats": repeat,
            }
            if "json_valid" in first:
                entry["json_valid"] = all(r.get("json_valid", False) for r in runs)
            if "schema_valid" in first:
                ok_sch = all(r.get("schema_valid", False) for r in runs)
                entry["schema_valid"] = ok_sch
                entry["schema_errors"] = first.get("schema_errors", [])
                out["schema_total"] += 1
                if ok_sch:
                    out["schema_pass"] += 1
            if temp == 0.0:
                save_ref_map[did] = first["text"]
                if verify_ref is not None and did in verify_ref:
                    exact = (first["text"] == verify_ref[did])
                    entry["exact_vs_ref"] = exact
                    if not exact:
                        out["mismatches"].append({
                            "domain": did,
                            "ref_head": verify_ref[did][:120],
                            "got_head": first["text"][:120],
                        })
            dom_results[did] = entry
            tau_s = f"tau={e_tau_med:.2f}" if e_tau_med is not None else "tau=n/a"
            extra = ""
            if "schema_valid" in entry:
                extra += f" schema={'OK' if entry['schema_valid'] else 'FAIL'}" 
            if "exact_vs_ref" in entry:
                extra += f" match={'0-mis' if entry['exact_vs_ref'] else 'MISMATCH'}"
            print(f"  [T={tkey}] {did:16s} | gen={gen_tps_med:6.1f} wall={wall_tps_med:6.1f} tok/s | ttft={ttft_med:6.1f}ms | {tau_s} | ct={first['ct']}{extra}", flush=True)
        en_avg = statistics.mean(v["gen_tps"] for v in dom_results.values() if v["lang"] == "EN")
        ko_avg = statistics.mean(v["gen_tps"] for v in dom_results.values() if v["lang"] == "KO")
        all_avg = statistics.mean(v["gen_tps"] for v in dom_results.values())
        out["temps"][tkey] = {
            "domains": dom_results,
            "summary": {
                "en_mean_gen_tps": round(en_avg, 2),
                "ko_mean_gen_tps": round(ko_avg, 2),
                "all10_mean_gen_tps": round(all_avg, 2),
            },
        }
    return out


def run_track2_batch(
    base_url: str,
    model: str,
    concurrencies: List[int],
    temps: List[float],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"runs": {}, "bad_count": 0}
    for temp in temps:
        tkey = f"{temp:.1f}"
        out["runs"][tkey] = {}
        for wname, wcfg in BATCH_WORKLOADS.items():
            out["runs"][tkey][wname] = {}
            for c in concurrencies:
                t0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                    futs = [
                        ex.submit(
                            run_sse_request, base_url, model,
                            f"[req-{i}] " + wcfg["prompt"], wcfg["max_tokens"], temp, 0.9, 1000 + i
                        )
                        for i in range(c)
                    ]
                    res_list = [f.result() for f in futs]
                wall_s = max(time.perf_counter() - t0, 1e-6)
                tot_ct = sum(r["ct"] for r in res_list)
                bad_n = sum(1 for r in res_list if r["bad"])
                out["bad_count"] += bad_n
                ttfts = sorted(r["ttft_ms"] for r in res_list)
                p50 = ttfts[len(ttfts) // 2]
                p95 = ttfts[min(len(ttfts) - 1, int(math.ceil(0.95 * len(ttfts))) - 1)]
                agg_tps = round(tot_ct / wall_s, 2)
                out["runs"][tkey][wname][str(c)] = {
                    "concurrency": c,
                    "total_ct": tot_ct,
                    "wall_s": round(wall_s, 4),
                    "agg_tps": agg_tps,
                    "ttft_p50_ms": round(p50, 2),
                    "ttft_p95_ms": round(p95, 2),
                    "bad": bad_n,
                }
                print(f"  [BATCH T={tkey}] {wname:7s} C={c:<2d} | agg={agg_tps:7.1f} tok/s | p50={p50:6.1f}ms p95={p95:6.1f}ms | bad={bad_n}", flush=True)
    return out


def build_long_context_doc(target_tokens: int, salt: str) -> str:
    unit = (
        f"[Section {salt}] Lucy Engine telemetry log entry: Paged-Q8 KV block compaction verified with zero "
        "numerical drift, zero NaN, and deterministic prefix snapshot replay across 40 hybrid GDN/GQA layers.\n"
    )
    # ~32 tokens per unit
    reps = max(16, target_tokens // 32)
    return "".join(f"{i:04d} " + unit for i in range(reps))


def run_track3_longctx(base_url: str, model: str, sizes_k: List[int]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"cold": {}, "warm": {}, "multiturn": {}}
    for sk in sizes_k:
        salt = f"L{sk}K-{int(time.time()) % 10000}"
        doc = build_long_context_doc(sk * 1024, salt)
        p_cold = doc + "\nQuestion: Reply with the single tag 'VERIFIED_OK' and the final 4-digit line index."
        r_cold = run_sse_request(base_url, model, p_cold, 32, 0.0, seed=42)
        pf_tps = round(r_cold["pt"] / max(r_cold["ttft_ms"] / 1000.0, 1e-6), 1)
        out["cold"][f"{sk}K"] = {
            "pt": r_cold["pt"], "ttft_ms": r_cold["ttft_ms"], "prefill_tps": pf_tps, "bad": r_cold["bad"],
        }
        print(f"  [LONGCTX COLD {sk}K] pt={r_cold['pt']} ttft={r_cold['ttft_ms']:.1f}ms ({pf_tps:.1f} tok/s)", flush=True)
        # Warm full prefix hit
        r_warm = run_sse_request(base_url, model, p_cold, 32, 0.0, seed=42)
        exact_warm = (r_warm["text"] == r_cold["text"])
        speedup = round(r_cold["ttft_ms"] / max(r_warm["ttft_ms"], 0.1), 2)
        out["warm"][f"{sk}K"] = {
            "pt": r_warm["pt"], "ttft_ms": r_warm["ttft_ms"], "speedup_vs_cold": speedup, "exact_vs_cold": exact_warm,
        }
        print(f"  [LONGCTX WARM {sk}K] ttft={r_warm['ttft_ms']:.1f}ms ({speedup:.1f}x vs cold, exact={exact_warm})", flush=True)
        # Multi-turn partial hit
        p_turn2 = doc + "\nTurn 2 Question: Summarize the telemetry invariants in one short sentence."
        r_t2 = run_sse_request(base_url, model, p_turn2, 48, 0.0, seed=42)
        out["multiturn"][f"{sk}K"] = {
            "pt": r_t2["pt"], "ttft_ms": r_t2["ttft_ms"], "gen_tps": r_t2["gen_tps"], "bad": r_t2["bad"],
        }
    return out


def dry_run_self_check() -> int:
    assert len(TRACK1_DOMAINS) == 10, f"expected 10 domains, got {len(TRACK1_DOMAINS)}"
    en = [d for d in TRACK1_DOMAINS if d["lang"] == "EN"]
    ko = [d for d in TRACK1_DOMAINS if d["lang"] == "KO"]
    assert len(en) == 5 and len(ko) == 5
    # Verify strict JSON Schema validator on valid and invalid samples
    en_good = {
        "service": "lucy-gateway", "region": "ap-northeast", "replicas": 3, "healthy": True, "latency_ms": 12.5,
        "nodes": [{"id": "gpu0", "gpu_util": 82, "status": "online"}],
    }
    assert validate_json_schema(en_good, EN_GUIDED_SCHEMA) == []
    en_bad = dict(en_good, extra_key=1)
    assert len(validate_json_schema(en_bad, EN_GUIDED_SCHEMA)) == 1
    ko_good = {
        "행사명": "2026 겨울 교향악 축제", "장소": "예술의전당 콘서트홀", "좌석수": 2500, "예매가능": True, "등급": "VIP",
        "일정": [{"회차": 1, "시간": "19:30", "상태": "확정"}],
    }
    assert validate_json_schema(ko_good, KO_GUIDED_SCHEMA) == []
    print(f"[DRY-RUN OK] suite={SUITE_VERSION} domains=10 (EN=5, KO=5) schemas=2 batch_workloads={len(BATCH_WORKLOADS)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Lucy Bench Standard v1 unified runner")
    ap.add_argument("--url", default="http://127.0.0.1:18090", help="OpenAI server base URL")
    ap.add_argument("--model", default=None, help="Model id override (auto-detected from /v1/models)")
    ap.add_argument("--tracks", default="c1", help="Comma-separated tracks: c1,batch,longctx,offload")
    ap.add_argument("--temps", default="0.0,0.7", help="Comma-separated temperatures for Track 1/2")
    ap.add_argument("--concurrencies", default="1,8,16,32", help="Comma-separated C values for Track 2")
    ap.add_argument("--longctx-k", default="4,16,32", help="Comma-separated K lengths for Track 3")
    ap.add_argument("--repeat", type=int, default=1, help="Timed repeats per domain (median reported)")
    ap.add_argument("--warmup", type=int, default=1, help="Warmup requests per temperature")
    ap.add_argument("--label", default="", help="Human-readable series label for charts")
    ap.add_argument("--tag", default="run", help="Short run tag")
    ap.add_argument("--save-ref", default=None, help="Save T=0.0 outputs JSON for future 0-mismatch verification")
    ap.add_argument("--verify-ref", default=None, help="Verify T=0.0 outputs against saved reference JSON")
    ap.add_argument("--check-xid", action="store_true", help="Check dmesg CUDA Xid count before/after")
    ap.add_argument("--out", default="lucy_bench_result.json", help="Output JSON report path")
    ap.add_argument("--dry-run", action="store_true", help="Validate suite & schema definitions locally without a server")
    args = ap.parse_args()

    if args.dry_run:
        return dry_run_self_check()

    tracks = [t.strip().lower() for t in args.tracks.split(",") if t.strip()]
    temps = [float(x.strip()) for x in args.temps.split(",") if x.strip()]
    concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    long_ks = [int(x.strip()) for x in args.longctx_k.split(",") if x.strip()]

    health = http_get_json(args.url.rstrip("/") + "/health")
    model = detect_model_name(args.url, args.model)
    xid_before = count_dmesg_xid() if args.check_xid else None
    gpus_before = probe_nvidia_smi()

    verify_ref = None
    if args.verify_ref:
        with open(args.verify_ref, "r", encoding="utf-8") as f:
            verify_ref = json.load(f)

    report: Dict[str, Any] = {
        "suite_version": SUITE_VERSION,
        "label": args.label or model,
        "tag": args.tag,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "meta": {
            "url": args.url,
            "model": model,
            "platform": platform.platform(),
            "health": health,
            "gpus_before": gpus_before,
        },
        "tracks": {},
    }

    save_ref_map: Dict[str, str] = {}
    if "c1" in tracks:
        print(f"=== Track 1: C=1 10-Domain Matrix ({report['label']}) ===", flush=True)
        report["tracks"]["c1"] = run_track1_c1(args.url, model, temps, args.repeat, args.warmup, verify_ref, save_ref_map)
        if args.save_ref and save_ref_map:
            os.makedirs(os.path.dirname(os.path.abspath(args.save_ref)), exist_ok=True)
            with open(args.save_ref, "w", encoding="utf-8") as f:
                json.dump(save_ref_map, f, ensure_ascii=False, indent=2)
            print(f"Saved T=0.0 reference outputs -> {args.save_ref}")
    if "batch" in tracks:
        print(f"=== Track 2: Batch Concurrency Scaling ({concs}) ===", flush=True)
        report["tracks"]["batch"] = run_track2_batch(args.url, model, concs, temps)
    if "longctx" in tracks:
        print(f"=== Track 3: Long-Context Prefill & Warm Cache ({long_ks}K) ===", flush=True)
        report["tracks"]["longctx"] = run_track3_longctx(args.url, model, long_ks)
    if "offload" in tracks:
        print("=== Track 4: Low-VRAM / Offload Snapshot ===", flush=True)
        report["tracks"]["offload"] = {
            "health_config": (health or {}).get("config") if isinstance(health, dict) else None,
            "gpus_after": probe_nvidia_smi(),
        }

    xid_after = count_dmesg_xid() if args.check_xid else None
    xid_delta = (xid_after - xid_before) if (xid_before is not None and xid_after is not None) else None
    c1 = report["tracks"].get("c1", {})
    b2 = report["tracks"].get("batch", {})
    bad_total = int(c1.get("bad_count", 0)) + int(b2.get("bad_count", 0))
    mismatches = len(c1.get("mismatches", []))
    schema_ok = (c1.get("schema_pass", 0) == c1.get("schema_total", 0))
    gates = {
        "bad_total": bad_total,
        "mismatches": mismatches,
        "schema_pass": c1.get("schema_pass", 0),
        "schema_total": c1.get("schema_total", 0),
        "xid_before": xid_before,
        "xid_after": xid_after,
        "xid_delta": xid_delta,
        "all_pass": (bad_total == 0 and mismatches == 0 and schema_ok and (xid_delta in (None, 0))),
    }
    report["gates"] = gates
    report["meta"]["gpus_after"] = probe_nvidia_smi()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"=== LUCY BENCH SUMMARY: out={args.out} all_pass={gates['all_pass']} bad={bad_total} mismatches={mismatches} xid_delta={xid_delta} ===")
    return 0 if gates["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

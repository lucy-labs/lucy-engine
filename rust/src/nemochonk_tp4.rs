//! NemoChonk-Nano-95B-A7B-Preview (Mistral Large 5 Nano 95B) Phase 2 4xV100 TP4/EP4 추론·서빙 백엔드 (GDP 통합 GEMM · P2P AllReduce · 3-Depth Native MTP).
//!
//! 외부 크레이트 0% 순수 std + CUDA C ABI(`07_nemochonk.cu` + `ds41_sm70.cuh` Tensor Core GEMM) 구현.
//! - 4xV100 32GB VRAM 전량 상주 (랭크당 가중치 약 13.36 GiB, KV/활성 포함 약 14.5 GiB / 32 GiB)
//! - 44개 실물 레이어(Dense 4 + GDP-only 12 + GDP+MoE 20 + DSA+MoE 8) 포워드:
//!   - `kv_len <= 2048`: DSA Top-2048과 수학적으로 동일한 전체 인과 MQA
//!   - `kv_len > 2048`: 8층 DSA Indexer (`LayerNorm` + MXFP4 `ik` + `csa2_indexer_score`) Top-2048 희소 NoPE MQA 자동 전환
//! - 취소 가능한 세대별 Condvar 동기화 버스(`CancellableSyncBus`)로 부분 실패·패닉·취소 시 데드락 0% 보장
//! - 랭크당 `topk64_f32` 및 `top_k==0/>64` 전체 어휘 FP32 분산 샘플링(`min_p=0.005`, `top_p=1.0`, `temp=1.0`)
//! - 제어 토큰 인젝션 차단(`encode_nemochonk_chat`), 유계 큐(32), 동시 연결 상한(64), 클라이언트 끊김 즉시 취소

use std::sync::{Condvar, Mutex};

use crate::serve_http::{JsonParser, JsonVal, SamplingParams};
use crate::tokenizer::ChatMessage;

pub const DEFAULT_NEMOCHONK_MODEL_NAME: &str = "nemochonk-nano-95b";
/// Phase 1B 기본 최대 문맥 길이 (`<= 2048` 밀집 MQA, `> 2048` DSA Indexer Top-2048 희소 MQA 자동 전환).
pub const DEFAULT_MAX_SEQ: usize = 16_384;
pub const DSA_TOPK: usize = 2048;
pub const DSA_IDX_HEADS: usize = 4;
pub const DSA_IDX_DIM: usize = 128;
pub const DSA_IDX_W_SCALE: f32 = 0.04419417382415922; // 1 / sqrt(512)
pub const MAX_PREFILL_CHUNK: usize = 128;
pub const NEMOCHONK_BOS_ID: i32 = 1;
pub const NEMOCHONK_EOS_ID: i32 = 2;
pub const NEMOCHONK_THINK_START_ID: i32 = 34;
pub const NEMOCHONK_THINK_END_ID: i32 = 35;
pub const MAX_BATCH: usize = 64;

fn nemochonk_dsa_cpu_topk_from_env() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("LUCY_ML5_DSA_CPU_TOPK")
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE"))
            .unwrap_or(false)
    })
}
pub const MAX_HTTP_CONNS: usize = 128;
pub const MAX_QUEUE_DEPTH: usize = 128;
pub const MAX_MTP_DEPTH: usize = 3;

pub fn nemochonk_max_slots_from_env() -> Option<usize> {
    std::env::var("LUCY_NEMOCHONK_MAX_SLOTS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, MAX_BATCH))
}
pub const MAX_MTP_VERIFY: usize = 1 + MAX_MTP_DEPTH;

/// 환경변수 `LUCY_NEMOCHONK_MTP` 파싱 (`0`/`false`/`off`만 비활성, 기본 활성).
pub fn nemochonk_mtp_enabled_from_env() -> bool {
    match std::env::var("LUCY_NEMOCHONK_MTP") {
        Ok(v) => {
            let lv = v.trim().to_ascii_lowercase();
            !matches!(lv.as_str(), "0" | "false" | "off" | "no")
        }
        Err(_) => true,
    }
}

/// 환경변수 `LUCY_NEMOCHONK_PREFIX_CACHE_GB` 파싱 (기본 4.0 GiB, `<=0` 비활성, 최대 128 GiB).
pub fn nemochonk_prefix_cache_bytes_from_env() -> usize {
    let gb = std::env::var("LUCY_NEMOCHONK_PREFIX_CACHE_GB")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(4.0);
    if gb <= 0.0 {
        return 0;
    }
    let clamped = gb.min(128.0);
    (clamped * (1024.0 * 1024.0 * 1024.0)) as usize
}

pub struct NemoPrefixEntry {
    pub id: u64,
    pub tokens: Vec<i32>,
    pub vis_spans: Vec<(usize, u64)>,
    pub has_mtp: bool,
    pub gdp_ranks: [Vec<u8>; 4],
    pub dsa_shared: Vec<u8>,
    pub bytes: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NemoPrefixMetrics {
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub saved_tokens: u64,
    pub evictions: u64,
    pub used_bytes: usize,
    pub capacity_bytes: usize,
}

pub struct NemoPrefixCache {
    cap_bytes: usize,
    used_bytes: usize,
    next_id: u64,
    clock: u64,
    inflation_l: f64,
    /// (last_clock, freq, gdsf_priority, entry)
    entries: Vec<(u64, u64, f64, std::sync::Arc<NemoPrefixEntry>)>,
    hits: u64,
    misses: u64,
    saved_tokens: u64,
    evictions: u64,
}

impl NemoPrefixCache {
    pub fn new(cap_bytes: usize) -> Self {
        Self {
            cap_bytes,
            used_bytes: 0,
            next_id: 1,
            clock: 0,
            inflation_l: 0.0,
            entries: Vec::new(),
            hits: 0,
            misses: 0,
            saved_tokens: 0,
            evictions: 0,
        }
    }

    #[inline]
    fn gdsf_prio(l: f64, freq: u64, toks: usize, bytes: usize) -> f64 {
        l + (freq as f64) * ((toks.max(1) as f64) / (bytes.max(1) as f64))
    }

    pub fn metrics(&self) -> NemoPrefixMetrics {
        NemoPrefixMetrics {
            entries: self.entries.len(),
            hits: self.hits,
            misses: self.misses,
            saved_tokens: self.saved_tokens,
            evictions: self.evictions,
            used_bytes: self.used_bytes,
            capacity_bytes: self.cap_bytes,
        }
    }

    /// Longest compatible prefix strictly shorter than `prompt_ids.len()` so the last token runs forward for logits.
    pub fn lookup_longest(&mut self, prompt_ids: &[i32], need_mtp: bool) -> Option<std::sync::Arc<NemoPrefixEntry>> {
        self.lookup_longest_mm(prompt_ids, &[], need_mtp)
    }

    pub fn lookup_longest_mm(
        &mut self,
        prompt_ids: &[i32],
        vis_spans: &[(usize, u64)],
        need_mtp: bool,
    ) -> Option<std::sync::Arc<NemoPrefixEntry>> {
        if self.cap_bytes == 0 || prompt_ids.len() < 2 {
            return None;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_len: usize = 0;
        for (i, (_, _, _, e)) in self.entries.iter().enumerate() {
            let elen = e.tokens.len();
            if elen == 0 || elen >= prompt_ids.len() || elen <= best_len {
                continue;
            }
            if need_mtp && !e.has_mtp {
                continue;
            }
            if prompt_ids[..elen] == e.tokens[..] {
                let vis_ok = vis_spans.iter().copied().filter(|&(p, _)| p < elen).eq(e.vis_spans.iter().copied());
                if vis_ok {
                    best_len = elen;
                    best_idx = Some(i);
                }
            }
        }
        if let Some(idx) = best_idx {
            self.clock = self.clock.saturating_add(1);
            let ent = &mut self.entries[idx];
            ent.0 = self.clock;
            ent.1 = ent.1.saturating_add(1);
            ent.2 = Self::gdsf_prio(self.inflation_l, ent.1, ent.3.tokens.len(), ent.3.bytes);
            let arc = std::sync::Arc::clone(&ent.3);
            self.hits += 1;
            self.saved_tokens += best_len as u64;
            Some(arc)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn should_save(&self, tokens: &[i32], has_mtp: bool, est_bytes: usize) -> bool {
        self.should_save_mm(tokens, &[], has_mtp, est_bytes)
    }

    pub fn should_save_mm(&self, tokens: &[i32], vis_spans: &[(usize, u64)], has_mtp: bool, est_bytes: usize) -> bool {
        if self.cap_bytes == 0 || tokens.is_empty() || est_bytes == 0 || est_bytes > self.cap_bytes {
            return false;
        }
        let prefix_vis: Vec<(usize, u64)> = vis_spans.iter().copied().filter(|&(p, _)| p < tokens.len()).collect();
        for (_, _, _, e) in &self.entries {
            if e.tokens.as_slice() == tokens && e.vis_spans == prefix_vis {
                if !has_mtp || e.has_mtp {
                    return false;
                }
            }
        }
        true
    }

    pub fn insert(&mut self, tokens: Vec<i32>, has_mtp: bool, gdp_ranks: [Vec<u8>; 4], dsa_shared: Vec<u8>) {
        self.insert_mm(tokens, Vec::new(), has_mtp, gdp_ranks, dsa_shared)
    }

    pub fn insert_mm(
        &mut self,
        tokens: Vec<i32>,
        vis_spans: Vec<(usize, u64)>,
        has_mtp: bool,
        gdp_ranks: [Vec<u8>; 4],
        dsa_shared: Vec<u8>,
    ) {
        if self.cap_bytes == 0 || tokens.is_empty() {
            return;
        }
        let prefix_vis: Vec<(usize, u64)> = vis_spans.into_iter().filter(|&(p, _)| p < tokens.len()).collect();
        let bytes = gdp_ranks.iter().map(|v| v.len()).sum::<usize>()
            + dsa_shared.len()
            + tokens.len() * 4
            + prefix_vis.len() * 16;
        if bytes == 0 || bytes > self.cap_bytes {
            return;
        }
        let replace_pos = self.entries.iter().position(|(_, _, _, e)| e.tokens == tokens && e.vis_spans == prefix_vis);
        if let Some(pos) = replace_pos {
            if self.entries[pos].3.has_mtp && !has_mtp {
                self.clock = self.clock.saturating_add(1);
                let ent = &mut self.entries[pos];
                ent.0 = self.clock;
                ent.1 = ent.1.saturating_add(1);
                ent.2 = Self::gdsf_prio(self.inflation_l, ent.1, ent.3.tokens.len(), ent.3.bytes);
                return;
            }
        }
        let replace_bytes = replace_pos.map(|p| self.entries[p].3.bytes).unwrap_or(0);
        let base_used = self.used_bytes.saturating_sub(replace_bytes);
        let cand_prio = Self::gdsf_prio(self.inflation_l, 1, tokens.len(), bytes);
        if base_used.saturating_add(bytes) > self.cap_bytes {
            let mut ord: Vec<(f64, u64, u64, usize)> = self.entries.iter().enumerate()
                .filter(|(i, _)| Some(*i) != replace_pos)
                .map(|(_, (clk, freq, prio, e))| (*prio, *clk, *freq, e.bytes))
                .collect();
            ord.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let needed = base_used.saturating_add(bytes) - self.cap_bytes;
            let mut freed = 0usize;
            for (vp, _, vfreq, vsz) in ord {
                if vfreq >= 3 && vp > cand_prio * 4.0 {
                    return;
                }
                freed += vsz;
                if freed >= needed { break; }
            }
            if freed < needed {
                return;
            }
        }
        if let Some(pos) = replace_pos {
            let (_, _, _, old) = self.entries.remove(pos);
            self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
        }
        while self.used_bytes.saturating_add(bytes) > self.cap_bytes && !self.entries.is_empty() {
            let victim = self
                .entries
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)))
                .map(|(i, _)| i)
                .unwrap();
            let (_, _, v_prio, removed) = self.entries.remove(victim);
            if v_prio <= cand_prio {
                self.inflation_l = self.inflation_l.max(v_prio);
            }
            self.used_bytes = self.used_bytes.saturating_sub(removed.bytes);
            self.evictions += 1;
        }
        if self.used_bytes.saturating_add(bytes) > self.cap_bytes {
            return;
        }
        self.clock = self.clock.saturating_add(1);
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let tlen = tokens.len();
        let prio = Self::gdsf_prio(self.inflation_l, 1, tlen, bytes);
        let entry = std::sync::Arc::new(NemoPrefixEntry {
            id,
            tokens,
            vis_spans: prefix_vis,
            has_mtp,
            gdp_ranks,
            dsa_shared,
            bytes,
        });
        self.used_bytes += bytes;
        self.entries.push((self.clock, 1, prio, entry));
    }
}

/// 환경변수 `LUCY_NEMOCHONK_GRAPH` 파싱 (`0`/`false`/`off`/`no`만 비활성, 기본 활성).
pub fn nemochonk_graph_enabled_from_env() -> bool {
    match std::env::var("LUCY_NEMOCHONK_GRAPH") {
        Ok(v) => {
            let lv = v.trim().to_ascii_lowercase();
            !matches!(lv.as_str(), "0" | "false" | "off" | "no")
        }
        Err(_) => true,
    }
}

/// Greedy 3-Depth MTP 결정론적 수락 판정기.
/// - `drafts`: MTP가 제안한 드래프트 토큰 `[d_0, ..., d_{K-1}]` (`K <= 3`)
/// - `target_argmax`: 타깃이 `[cur_tok, d_0, ..., d_{K-1}]`에 대해 산출한 정답 `[v_0, ..., v_K]` (`len == K + 1`)
/// - 반환 `(n_acc, bonus_tok)`: 연속 일치 길이 `n_acc (0..=K)`와 다음 확정 토큰 `v_{n_acc}`.
pub fn verify_greedy_mtp_draft(drafts: &[i32], target_argmax: &[i32]) -> (usize, i32) {
    assert_eq!(target_argmax.len(), drafts.len() + 1, "target_argmax 길이는 drafts.len()+1이어야 함");
    let mut n_acc = 0usize;
    while n_acc < drafts.len() && drafts[n_acc] == target_argmax[n_acc] {
        n_acc += 1;
    }
    (n_acc, target_argmax[n_acc])
}

#[derive(Debug, Clone)]
pub struct NemoChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub images: Vec<String>,
    pub max_tokens: usize,
    pub stream: bool,
    pub sampling: SamplingParams,
    pub min_p: f32,
    pub stop: Vec<String>,
    pub enable_thinking: bool,
    pub reasoning_effort: Option<String>,
}

/// OpenAI `/v1/chat/completions` JSON 요청을 NemoChonk 공식 권장 기본값으로 파싱한다.
/// 공식 권장 (`README.md`): `temperature=1.0`, `top_p=1.0`, `min_p=0.005`.
pub fn parse_nemochonk_openai_request(body: &str, default_model: &str) -> Result<NemoChatRequest, String> {
    let mut p = JsonParser { s: body.as_bytes(), i: 0 };
    let root = p.parse_val().map_err(|e| format!("JSON 파싱 오류: {}", e))?;

    let model = match root.get("model") {
        Some(JsonVal::Str(s)) if !s.is_empty() => s.clone(),
        _ => default_model.to_string(),
    };
    let stream = matches!(root.get("stream"), Some(JsonVal::Bool(true)));
    let max_tokens = match root.get("max_tokens").or_else(|| root.get("max_completion_tokens")) {
        Some(JsonVal::Num(n)) if *n >= 1.0 && n.is_finite() => (*n as usize).clamp(1, 32768),
        _ => 1024,
    };

    let mut sampling = SamplingParams {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 64,
        seed: 0,
    };
    let mut min_p: f32 = 0.005;
    if let Some(JsonVal::Num(v)) = root.get("temperature") {
        if v.is_finite() && *v >= 0.0 { sampling.temperature = *v as f32; }
    }
    if let Some(JsonVal::Num(v)) = root.get("top_p") {
        if v.is_finite() && *v > 0.0 { sampling.top_p = (*v as f32).clamp(1e-4, 1.0); }
    }
    if let Some(JsonVal::Num(v)) = root.get("top_k") {
        if v.is_finite() && *v >= 0.0 { sampling.top_k = *v as usize; }
    }
    if let Some(JsonVal::Num(v)) = root.get("min_p") {
        if v.is_finite() && *v >= 0.0 { min_p = (*v as f32).clamp(0.0, 1.0); }
    }
    if let Some(JsonVal::Num(v)) = root.get("seed") {
        if v.is_finite() && *v >= 0.0 { sampling.seed = *v as u64; }
    }

    let mut enable_thinking = true;
    let mut reasoning_effort: Option<String> = Some("high".to_string());
    if let Some(JsonVal::Str(eff)) = root.get("reasoning_effort") {
        if eff.eq_ignore_ascii_case("none") || eff.eq_ignore_ascii_case("off") {
            enable_thinking = false;
            reasoning_effort = None;
        } else if !eff.is_empty() {
            reasoning_effort = Some(eff.clone());
        }
    }
    if let Some(kwargs) = root.get("chat_template_kwargs") {
        if let Some(JsonVal::Bool(b)) = kwargs.get("enable_thinking") {
            enable_thinking = *b;
            if !*b { reasoning_effort = None; }
        }
    }
    if let Some(JsonVal::Bool(b)) = root.get("enable_thinking") {
        enable_thinking = *b;
        if !*b { reasoning_effort = None; }
    }

    let mut stop = Vec::new();
    match root.get("stop") {
        Some(JsonVal::Str(s)) if !s.is_empty() => stop.push(s.clone()),
        Some(JsonVal::Arr(arr)) => {
            for item in arr {
                if let JsonVal::Str(s) = item {
                    if !s.is_empty() { stop.push(s.clone()); }
                }
            }
        }
        _ => {}
    }

    let mut messages = Vec::new();
    let mut images: Vec<String> = Vec::new();
    if let Some(JsonVal::Arr(arr)) = root.get("messages") {
        for m in arr {
            let role = match m.get("role") {
                Some(JsonVal::Str(r)) => r.clone(),
                _ => "user".to_string(),
            };
            let content = match m.get("content") {
                Some(JsonVal::Str(c)) => c.clone(),
                Some(JsonVal::Arr(parts)) => {
                    let mut joined = String::new();
                    let mut msg_has_img = false;
                    for part in parts {
                        if let Some(iu) = part.get("image_url") {
                            let url_opt = match iu {
                                JsonVal::Str(s) => Some(s.as_str()),
                                JsonVal::Obj(_) => iu.get("url").and_then(|v| v.as_str()),
                                _ => None,
                            };
                            if let Some(u) = url_opt {
                                if !u.is_empty() {
                                    if role != "user" {
                                        return Err("이미지는 user 역할 메시지에만 첨부할 수 있습니다".to_string());
                                    }
                                    msg_has_img = true;
                                    let idx = images.len();
                                    images.push(u.to_string());
                                    joined.push_str(&format!("\x1EIMG{}\x1F", idx));
                                }
                            }
                        }
                        if let Some(JsonVal::Str(t)) = part.get("text") {
                            if msg_has_img {
                                joined.push_str(&t.replace(['\x1E', '\x1F'], ""));
                            } else {
                                joined.push_str(t);
                            }
                        }
                    }
                    joined
                }
                _ => String::new(),
            };
            messages.push(ChatMessage { role, content });
        }
    }
    if messages.is_empty() {
        return Err("messages 배열이 비어 있습니다".to_string());
    }

    Ok(NemoChatRequest {
        model,
        messages,
        images,
        max_tokens,
        stream,
        sampling,
        min_p,
        stop,
        enable_thinking,
        reasoning_effort,
    })
}

/// `[THINK]` (ID 34) / `[/THINK]` (ID 35) 및 텍스트 태그를 증분 스트림에서 reasoning / content로 분리한다.
/// 정책(`allow_think`)과 실제 태그 상태(`in_think`, 초기값 `false`)를 분리하여
/// 태그 없이 바로 시작하는 답변이 `reasoning_content`로 오분류되지 않게 한다.
#[derive(Debug, Clone)]
pub struct NemoThinkSplitter {
    pub allow_think: bool,
    pub in_think: bool,
    pending: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NemoSplitChunk {
    Reasoning(String),
    Content(String),
}

impl NemoThinkSplitter {
    pub fn new(allow_think: bool) -> Self {
        Self { allow_think, in_think: false, pending: String::new() }
    }

    pub fn push_token(&mut self, token_id: i32, piece: &str) -> Vec<NemoSplitChunk> {
        if self.allow_think {
            if token_id == NEMOCHONK_THINK_START_ID {
                let mut out = self.flush_pending();
                self.in_think = true;
                out.retain(|c| !matches!(c, NemoSplitChunk::Reasoning(s) | NemoSplitChunk::Content(s) if s.is_empty()));
                return out;
            }
            if token_id == NEMOCHONK_THINK_END_ID {
                let mut out = self.flush_pending();
                self.in_think = false;
                out.retain(|c| !matches!(c, NemoSplitChunk::Reasoning(s) | NemoSplitChunk::Content(s) if s.is_empty()));
                return out;
            }
        }
        self.push_text(piece)
    }

    pub fn push_text(&mut self, text: &str) -> Vec<NemoSplitChunk> {
        if !self.allow_think {
            if text.is_empty() { return Vec::new(); }
            return vec![NemoSplitChunk::Content(text.to_string())];
        }
        self.pending.push_str(text);
        let mut out = Vec::new();
        loop {
            let tag = if self.in_think { "[/THINK]" } else { "[THINK]" };
            if let Some(pos) = self.pending.find(tag) {
                if pos > 0 {
                    let seg = self.pending[..pos].to_string();
                    out.push(if self.in_think {
                        NemoSplitChunk::Reasoning(seg)
                    } else {
                        NemoSplitChunk::Content(seg)
                    });
                }
                self.pending.drain(..pos + tag.len());
                self.in_think = !self.in_think;
                continue;
            }
            let keep = partial_tag_suffix_len(&self.pending, tag);
            let emit_len = self.pending.len().saturating_sub(keep);
            if emit_len > 0 {
                let seg = self.pending[..emit_len].to_string();
                self.pending.drain(..emit_len);
                out.push(if self.in_think {
                    NemoSplitChunk::Reasoning(seg)
                } else {
                    NemoSplitChunk::Content(seg)
                });
            }
            break;
        }
        out
    }

    pub fn flush_pending(&mut self) -> Vec<NemoSplitChunk> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        let seg = std::mem::take(&mut self.pending);
        vec![if self.in_think {
            NemoSplitChunk::Reasoning(seg)
        } else {
            NemoSplitChunk::Content(seg)
        }]
    }
}

fn partial_tag_suffix_len(s: &str, tag: &str) -> usize {
    let max_k = s.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if s.is_char_boundary(s.len() - k) && s.ends_with(&tag[..k]) {
            return k;
        }
    }
    0
}

/// 다중 토큰 경계·중간 일치를 정확히 처리하는 증분 정지 문자열 버퍼.
#[derive(Debug, Clone)]
pub struct NemoStopMatcher {
    stops: Vec<String>,
    max_hold: usize,
    pending: String,
    pub hit: bool,
}

impl NemoStopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_hold = stops.iter().map(|s| s.len().saturating_sub(1)).max().unwrap_or(0);
        Self { stops, max_hold, pending: String::new(), hit: false }
    }

    /// 새 조각을 입력하고 안전하게 출력 가능한 접두사와 정지 여부를 반환한다.
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        if self.hit {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (piece.to_string(), false);
        }
        self.pending.push_str(piece);
        let mut earliest: Option<usize> = None;
        for s in &self.stops {
            if let Some(pos) = self.pending.find(s.as_str()) {
                earliest = Some(match earliest { Some(e) => e.min(pos), None => pos });
            }
        }
        if let Some(pos) = earliest {
            let emit = self.pending[..pos].to_string();
            self.pending.clear();
            self.hit = true;
            return (emit, true);
        }
        if self.pending.len() <= self.max_hold {
            return (String::new(), false);
        }
        let mut cut = self.pending.len() - self.max_hold;
        while cut > 0 && !self.pending.is_char_boundary(cut) {
            cut -= 1;
        }
        let emit = self.pending[..cut].to_string();
        self.pending.drain(..cut);
        (emit, false)
    }

    pub fn flush(&mut self) -> String {
        if self.hit {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

/// DSA Indexer 인과 Top-K 선택기 (`O(N)` `select_nth_unstable_by` + 결정론적 오름차순 정렬).
/// - `scores`: `[m, k_stride]` FP32 스코어 행렬 (`k_stride >= pos_start + m` 또는 `max_seq` 상한)
/// - `out_sel`: `[m, topk]` 출력 인덱스 (`-1`은 패딩 센티널)
/// - `kv_end = (pos_start + mi + 1).min(max_seq).min(k_stride)` 이하의 과거 토큰만 허용(인과 유출 0%).
pub fn select_dsa_topk_causal(
    scores: &[f32],
    k_stride: usize,
    pos_start: usize,
    m: usize,
    max_seq: usize,
    topk: usize,
    out_sel: &mut [i32],
) {
    if m == 0 || topk == 0 {
        return;
    }
    assert!(out_sel.len() >= m * topk, "out_sel 크기 부족");
    assert!(scores.len() >= m * k_stride, "scores 크기 부족");
    let mut cand: Vec<(f32, i32)> = Vec::new();
    for mi in 0..m {
        let row_out = &mut out_sel[mi * topk..(mi + 1) * topk];
        let kv_end = pos_start
            .saturating_add(mi)
            .saturating_add(1)
            .min(max_seq)
            .min(k_stride);
        if kv_end <= topk {
            for t in 0..kv_end {
                row_out[t] = t as i32;
            }
            for s_slot in &mut row_out[kv_end..topk] {
                *s_slot = -1;
            }
            continue;
        }
        let row_sc = &scores[mi * k_stride..mi * k_stride + kv_end];
        cand.clear();
        cand.reserve(kv_end.saturating_sub(cand.capacity()));
        for (t, &v) in row_sc.iter().enumerate() {
            if v.is_nan() {
                continue;
            }
            cand.push((v, t as i32));
        }
        if cand.len() <= topk {
            for (i, &(_, tid)) in cand.iter().enumerate() {
                row_out[i] = tid;
            }
            row_out[..cand.len()].sort_unstable();
            for s_slot in &mut row_out[cand.len()..topk] {
                *s_slot = -1;
            }
            continue;
        }
        // 점수 내림차순, 동점 시 키 인덱스 오름차순(4랭크 완전 결정론)
        let cmp = |a: &(f32, i32), b: &(f32, i32)| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1));
        cand.select_nth_unstable_by(topk - 1, cmp);
        for i in 0..topk {
            row_out[i] = cand[i].1;
        }
        // 순차 메모리 접근(L2 캐시 극대화) 및 랭크 간 온라인 소프트맥스 순서 통일을 위해 오름차순 정렬
        row_out.sort_unstable();
    }
}

pub fn parse_gpu_ids4(spec: &str) -> Result<[i32; 4], String> {
    let vals: Vec<i32> = spec
        .split(',')
        .map(|s| s.trim().parse::<i32>().map_err(|_| format!("잘못된 GPU ID: {}", s)))
        .collect::<Result<Vec<_>, _>>()?;
    if vals.len() != 4 {
        return Err(format!("TP4/EP4는 정확히 4개의 GPU ID가 필요합니다 (입력: {})", spec));
    }
    for i in 0..4 {
        if vals[i] < 0 {
            return Err(format!("음수 GPU ID 불가: {}", vals[i]));
        }
        for j in (i + 1)..4 {
            if vals[i] == vals[j] {
                return Err(format!("중복 GPU ID 불가: {}", vals[i]));
            }
        }
    }
    Ok([vals[0], vals[1], vals[2], vals[3]])
}

pub use crate::sampling::{
    apply_min_p_filter, min_p_top64_covers as nemochonk_min_p_top64_covers,
    sample_from_top64_with_min_p,
};

/// 전체 어휘 FP32 로짓(`top_k == 0 || top_k > 64`)에 대해 `min_p` + `top_k` + `top_p`를 정확히 적용한다.
pub fn sample_from_full_logits(
    full_logits: &[f32],
    sampling: &SamplingParams,
    min_p: f32,
    rng_state: &mut u64,
) -> i32 {
    crate::sampling::sample_from_full_logits_with_fallback(
        full_logits,
        sampling,
        min_p,
        NEMOCHONK_EOS_ID,
        rng_state,
    )
}

/// 취소 가능한 4-랭크 세대별 동기화 버스 (`Barrier` 대체 — 부분 실패·패닉 시 데드락 0% 보장).
#[derive(Debug)]
struct SyncState {
    step_epoch: u64,
    step_arrived: usize,
    job_aborted: bool,
    job_err: Option<String>,
    done_epoch: u64,
    done_arrived: usize,
    last_done_err: Option<String>,
    engine_failed: bool,
    fatal_err: Option<String>,
    shutdown: bool,
}

pub struct CancellableSyncBus {
    n_ranks: usize,
    state: Mutex<SyncState>,
    cv: Condvar,
}

impl CancellableSyncBus {
    pub fn new(n_ranks: usize) -> Self {
        Self {
            n_ranks,
            state: Mutex::new(SyncState {
                step_epoch: 0,
                step_arrived: 0,
                job_aborted: false,
                job_err: None,
                done_epoch: 0,
                done_arrived: 0,
                last_done_err: None,
                engine_failed: false,
                fatal_err: None,
                shutdown: false,
            }),
            cv: Condvar::new(),
        }
    }

    pub fn is_engine_failed(&self) -> bool {
        let g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.engine_failed || g.shutdown
    }

    pub fn fatal_error(&self) -> Option<String> {
        let g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.fatal_err.clone()
    }

    pub fn abort_job(&self, err: String) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.job_aborted = true;
        if g.job_err.is_none() {
            g.job_err = Some(err);
        }
        self.cv.notify_all();
    }

    pub fn fail_engine(&self, err: String) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.engine_failed = true;
        g.job_aborted = true;
        if g.fatal_err.is_none() {
            g.fatal_err = Some(err.clone());
        }
        if g.job_err.is_none() {
            g.job_err = Some(err);
        }
        self.cv.notify_all();
    }

    pub fn shutdown(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.shutdown = true;
        g.job_aborted = true;
        self.cv.notify_all();
    }

    /// 작업 내부 집합 통신 스텝 배리어. 어느 랭크든 `abort_job` / `fail_engine` 시 즉시 깨어나 Err 반환.
    pub fn step_barrier(&self) -> Result<(), String> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if g.engine_failed || g.shutdown {
            return Err(g.fatal_err.clone().unwrap_or_else(|| "엔진 중단".to_string()));
        }
        if g.job_aborted {
            return Err(g.job_err.clone().unwrap_or_else(|| "작업 중단".to_string()));
        }
        let my_ep = g.step_epoch;
        g.step_arrived += 1;
        if g.step_arrived == self.n_ranks {
            g.step_arrived = 0;
            g.step_epoch = g.step_epoch.wrapping_add(1);
            self.cv.notify_all();
            return Ok(());
        }
        while g.step_epoch == my_ep && !g.job_aborted && !g.engine_failed && !g.shutdown {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        if g.engine_failed || g.shutdown {
            return Err(g.fatal_err.clone().unwrap_or_else(|| "엔진 중단".to_string()));
        }
        if g.step_epoch != my_ep {
            return Ok(());
        }
        if g.job_aborted {
            return Err(g.job_err.clone().unwrap_or_else(|| "작업 중단".to_string()));
        }
        Ok(())
    }

    /// 작업 경계 합류 배리어: 성공·부분 실패 모두 4랭크 합류 후 마지막 도착자가 상태를 원자적으로 리셋한다.
    /// `engine_failed` / `shutdown`이면 대기 없이 즉시 탈출해 스레드가 안전 종료된다.
    pub fn end_job_barrier(&self) -> Result<Option<String>, String> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if g.engine_failed || g.shutdown {
            return Err(g.fatal_err.clone().unwrap_or_else(|| "엔진 종료".to_string()));
        }
        let my_ep = g.done_epoch;
        g.done_arrived += 1;
        if g.done_arrived == self.n_ranks {
            let final_err = g.job_err.take();
            g.last_done_err = final_err.clone();
            g.done_arrived = 0;
            g.done_epoch = g.done_epoch.wrapping_add(1);
            g.step_arrived = 0;
            g.step_epoch = g.step_epoch.wrapping_add(1);
            g.job_aborted = false;
            self.cv.notify_all();
            return Ok(final_err);
        }
        while g.done_epoch == my_ep && !g.engine_failed && !g.shutdown {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        if g.engine_failed || g.shutdown {
            return Err(g.fatal_err.clone().unwrap_or_else(|| "엔진 종료".to_string()));
        }
        Ok(g.last_done_err.clone())
    }
}

// =========================================================================
// CUDA 4xV100 TP4/EP4 실행 백엔드 (`#[cfg(feature = "cuda")]`)
// =========================================================================

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use std::ffi::c_void;
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::io::Write;
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};
    use crate::nemochonk_prep::ml5_ffi::*;
    use crate::nemochonk_prep::{NemoChonkConfig, NemoChonkWeightsIndex, NemoLayerKind};
    use crate::nemochonk_vision::{nemo_vision_mode_from_env, NemoVisionTower, NC_IMG_TOKEN_ID};
    use crate::serve_http::{json_escape, sample_from_candidates};
    use crate::tokenizer::TekkenTokenizer;

    #[allow(unused_imports)]
    use crate::cuda_ffi::*;
    use crate::quant_linear::{LayerRole, QuantPolicy};
    use crate::quant_linear::cuda_ops::LinearWeight;

    struct PinnedBuf {
        ptr: *mut c_void,
        bytes: usize,
    }
    unsafe impl Send for PinnedBuf {}
    unsafe impl Sync for PinnedBuf {}
    impl PinnedBuf {
        fn alloc(bytes: usize) -> Result<Self, String> {
            let alloc_b = bytes.max(64);
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { v100_sm70_mg_host_alloc_pinned(&mut ptr, alloc_b) };
            if rc != 0 || ptr.is_null() {
                return Err(format!("pinned host alloc failed rc={}", rc));
            }
            Ok(Self { ptr, bytes: alloc_b })
        }
        #[inline]
        fn as_u16_slice(&self, n: usize) -> &[u16] {
            unsafe { std::slice::from_raw_parts(self.ptr as *const u16, n) }
        }
        /// Safety: caller must ensure `[start..start+len]` does not overlap any other rank's slice.
        #[inline]
        unsafe fn as_u16_mut_range(&self, start: usize, len: usize) -> &mut [u16] {
            std::slice::from_raw_parts_mut((self.ptr as *mut u16).add(start), len)
        }
    }
    impl Drop for PinnedBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { let _ = v100_sm70_mg_host_free_pinned(self.ptr); }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    struct PinnedArHost {
        in_bufs: [PinnedBuf; 4],
        sum_buf: PinnedBuf,
        max_elems: usize,
    }
    impl PinnedArHost {
        fn new(max_elems: usize) -> Result<Self, String> {
            let bytes = max_elems * 2;
            Ok(Self {
                in_bufs: [
                    PinnedBuf::alloc(bytes)?,
                    PinnedBuf::alloc(bytes)?,
                    PinnedBuf::alloc(bytes)?,
                    PinnedBuf::alloc(bytes)?,
                ],
                sum_buf: PinnedBuf::alloc(bytes)?,
                max_elems,
            })
        }
    }

    const LL8B_MAX_ELEMS: usize = MAX_MTP_VERIFY * 3840;
    const LL8B_MAX_H2_STRIDE: usize = LL8B_MAX_ELEMS / 2;
    const LL8B_INBOX_BYTES: usize = 8 * 4 * LL8B_MAX_H2_STRIDE * 8;
    const MTP_AR_COUNT: u32 = 2;

    #[inline]
    unsafe fn ml5_linear_f16(x: *const c_void, w: *const c_void, y: *mut c_void, m: i32, n: i32, k: i32, st: *mut c_void, ctx: &str) -> Result<(), String> {
        if m <= 4 {
            ck(v100_sm70_ds41_f16_gemv_f16(x, w, y, m, n, k, st), ctx)
        } else {
            ck(v100_sm70_ds41_f16_gemm_tc_f16(x, w, y, m, n, k, st), ctx)
        }
    }

    #[inline]
    unsafe fn ml5_linear_f32out(x: *const c_void, w: *const c_void, y: *mut f32, m: i32, n: i32, k: i32, st: *mut c_void, ctx: &str) -> Result<(), String> {
        if m <= 4 {
            ck(v100_sm70_ds41_f16_gemv_f32out(x, w, y, m, n, k, 1.0f32, st), ctx)
        } else {
            ck(v100_sm70_ds41_f16_gemm_tc_f32out(x, w, y, m, n, k, st), ctx)
        }
    }

    #[inline]
    fn ck(rc: i32, ctx: &str) -> Result<(), String> {
        if rc == 0 { Ok(()) } else { Err(format!("CUDA 오류 rc={} ({})", rc, ctx)) }
    }

    struct DevBuf {
        dev_id: i32,
        ptr: *mut c_void,
        bytes: usize,
    }
    unsafe impl Send for DevBuf {}

    impl DevBuf {
        fn alloc(dev_id: i32, bytes: usize) -> Result<Self, String> {
            let alloc_bytes = bytes.max(16);
            let mut ptr: *mut c_void = std::ptr::null_mut();
            unsafe {
                ck(v100_sm70_set_device(dev_id), "set_device")?;
                ck(v100_sm70_malloc(&mut ptr, alloc_bytes), "malloc")?;
            }
            Ok(Self { dev_id, ptr, bytes: alloc_bytes })
        }
        fn from_u16(dev_id: i32, data: &[u16], st: *mut c_void) -> Result<Self, String> {
            let bytes = data.len() * 2;
            let buf = Self::alloc(dev_id, bytes)?;
            if bytes > 0 {
                unsafe {
                    ck(v100_sm70_memcpy_h2d(buf.ptr, data.as_ptr() as *const c_void, bytes, st), "h2d_u16")?;
                    ck(v100_sm70_stream_sync(st), "sync_h2d_u16")?;
                }
            }
            Ok(buf)
        }
        fn from_f32(dev_id: i32, data: &[f32], st: *mut c_void) -> Result<Self, String> {
            let bytes = data.len() * 4;
            let buf = Self::alloc(dev_id, bytes)?;
            if bytes > 0 {
                unsafe {
                    ck(v100_sm70_memcpy_h2d(buf.ptr, data.as_ptr() as *const c_void, bytes, st), "h2d_f32")?;
                    ck(v100_sm70_stream_sync(st), "sync_h2d_f32")?;
                }
            }
            Ok(buf)
        }
        fn from_u8(dev_id: i32, data: &[u8], st: *mut c_void) -> Result<Self, String> {
            let bytes = data.len();
            let buf = Self::alloc(dev_id, bytes)?;
            if bytes > 0 {
                unsafe {
                    ck(v100_sm70_memcpy_h2d(buf.ptr, data.as_ptr() as *const c_void, bytes, st), "h2d_u8")?;
                    ck(v100_sm70_stream_sync(st), "sync_h2d_u8")?;
                }
            }
            Ok(buf)
        }
        fn zero(&self, st: *mut c_void) -> Result<(), String> {
            unsafe { ck(v100_sm70_memset_zero(self.ptr, self.bytes, st), "memset_zero") }
        }
        fn as_f32(&self) -> *const f32 { self.ptr as *const f32 }
        fn as_f32_mut(&self) -> *mut f32 { self.ptr as *mut f32 }
        fn as_u8(&self) -> *const u8 { self.ptr as *const u8 }
        fn as_u8_mut(&self) -> *mut u8 { self.ptr as *mut u8 }
        fn as_i32(&self) -> *const i32 { self.ptr as *const i32 }
        fn as_i32_mut(&self) -> *mut i32 { self.ptr as *mut i32 }
    }

    impl Drop for DevBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = v100_sm70_set_device(self.dev_id);
                    let rc = v100_sm70_free(self.ptr);
                    if rc != 0 {
                        eprintln!("[WARN][NemoChonk] dev {} cudaFree rc={}", self.dev_id, rc);
                    }
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    struct CudaStream {
        dev_id: i32,
        raw: *mut c_void,
    }
    impl CudaStream {
        fn create(dev_id: i32) -> Result<Self, String> {
            let mut raw: *mut c_void = std::ptr::null_mut();
            unsafe {
                ck(v100_sm70_set_device(dev_id), "set_device_stream")?;
                ck(v100_sm70_stream_create(&mut raw), "stream_create")?;
            }
            Ok(Self { dev_id, raw })
        }
    }
    impl Drop for CudaStream {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    let _ = v100_sm70_set_device(self.dev_id);
                    let _ = v100_sm70_stream_destroy(self.raw);
                }
                self.raw = std::ptr::null_mut();
            }
        }
    }

    struct WideConnDev { read_logit: DevBuf, write_logit: DevBuf, ret_logit: DevBuf }
    struct DenseLayerDev { ffn_norm: DevBuf, ffn_conn: WideConnDev, w1: LinearWeight, w2: LinearWeight }
    struct GdpAttnDev {
        att_norm: DevBuf, att_conn: WideConnDev,
        // Phase 2: 6개 투영(wq+wk+wv+w_beta+w_decay+wo_gate) 통합 행렬 [4632, 3072]
        w_all: LinearWeight, wo: LinearWeight,
        q_conv_w: DevBuf, k_conv_w: DevBuf, v_conv_w: DevBuf,
        o_norm: DevBuf, a_log: DevBuf, dt_bias: DevBuf,
        q_conv_st: DevBuf, k_conv_st: DevBuf, v_conv_st: DevBuf, gdp_state: DevBuf,
        // Phase 2 MTP 검증 롤백용 스텝별 [MAX_MTP_VERIFY, ...] 히스토리 버퍼
        q_conv_hist: Option<DevBuf>,
        k_conv_hist: Option<DevBuf>,
        v_conv_hist: Option<DevBuf>,
        gdp_state_hist: Option<DevBuf>,
    }
    struct DsaCoreDev {
        /// Phase 3: wq(1024)+wk(256)+wv(256)+idx_wk(128) = [1664, 3072] 연속 패킹
        w_qkv_idx: LinearWeight, wo: LinearWeight,
        k_cache: DevBuf, v_cache: DevBuf,
        // Phase 1B: DSA Indexer 가중치 (4랭크 복제) + MXFP4 ik 캐시 (68 B/tok)
        idx_q_in_w: DevBuf, idx_q_in_b: DevBuf,
        idx_wq_b: LinearWeight,
        idx_k_ln_w: DevBuf, idx_k_ln_b: DevBuf,
        idx_weights_proj: DevBuf,
        ik_fp4: DevBuf, ik_sc: DevBuf,
    }
    struct DsaAttnDev {
        att_norm: DevBuf, att_conn: WideConnDev,
        core: DsaCoreDev,
    }
    struct LatentMoeCoreDev {
        /// Phase 3: gate_w(512)+down_proj(768) = [1280, 3072] 연속 패킹
        w_gate_down: DevBuf, router_bias: DevBuf, routed_norm: DevBuf, up_proj: LinearWeight,
        shared_w1: LinearWeight, shared_w2: LinearWeight,
        exp_w1: DevBuf, exp_sc1: DevBuf, exp_w2: DevBuf, exp_sc2: DevBuf,
    }
    struct LatentMoeDev {
        ffn_norm: DevBuf, ffn_conn: WideConnDev, sc_norm: DevBuf, sc_read_logit: DevBuf,
        core: LatentMoeCoreDev,
    }
    /// Phase 2: 내장 단일 공유 블록 3-Depth Native MTP (`mtp_layers.0.*`, 단일 잔차, WideResidual 없음).
    struct MtpDev {
        norm_e: DevBuf,
        norm_h: DevBuf,
        linear_w: DevBuf,
        out_norm: DevBuf,
        att_norm: DevBuf,
        attn: DsaCoreDev,
        sc_norm: DevBuf,
        ffn_norm: DevBuf,
        moe: LatentMoeCoreDev,
    }
    enum LayerDev {
        Dense(DenseLayerDev),
        GdpOnly(GdpAttnDev),
        GdpMoe(GdpAttnDev, LatentMoeDev),
        DsaMoe(DsaAttnDev, LatentMoeDev),
    }

    struct RankScratch {
        emb_f16: DevBuf, x_state_f32: DevBuf, x_att: DevBuf, x_sc: DevBuf, x_ffn: DevBuf,
        u_att: DevBuf, u_ffn: DevBuf, peer_tmp: DevBuf,
        dense_h: DevBuf, dense_act: DevBuf,
        gdp_proj: DevBuf,
        q_conv: DevBuf, k_conv: DevBuf, v_conv: DevBuf,
        beta_raw: DevBuf, decay_raw: DevBuf, gate_raw: DevBuf, gdp_o: DevBuf, gdp_og: DevBuf,
        dsa_qkv: DevBuf, dsa_q: DevBuf, dsa_k: DevBuf, dsa_v: DevBuf, dsa_o: DevBuf,
        idx_qin: DevBuf, idx_q: DevBuf, idx_k_raw: DevBuf, idx_k: DevBuf, idx_w: DevBuf,
        idx_score_batch: usize, idx_scores_elems: usize, idx_scores: DevBuf, idx_sel: DevBuf,
        idx_host_scores: std::cell::RefCell<Vec<f32>>,
        idx_host_sel: std::cell::RefCell<Vec<i32>>,
        router_logits: DevBuf, topk_ids: DevBuf, topk_wts: DevBuf,
        h_lat: DevBuf, moe_mid: DevBuf, moe_ws: DevBuf, moe_lat_out: DevBuf, moe_lat_norm: DevBuf,
        routed_out: DevBuf, shared_out: DevBuf, moe_ar_pack: DevBuf,
        h_final: DevBuf, logits_f32: DevBuf, top64_ids: DevBuf, top64_vals: DevBuf,
        // Phase 2 MTP 전용 스크래치 (타깃 h_final/emb_f16와 완전 분리)
        mtp_emb: DevBuf, mtp_cat: DevBuf, mtp_res: DevBuf, mtp_res_tmp: DevBuf,
        mtp_out: DevBuf, mtp_prev_h: DevBuf, mtp_step_h: DevBuf, mtp_raw_h: DevBuf,
        // Phase 2B CUDA Graph + GPU-side LL8B NVLink PTX AllReduce (1.875 MiB L2-resident 8-bank inbox; LL8B_MAX_ELEMS=15360)
        d_ll8b_inbox: DevBuf,
        d_ll8b_peer_ptrs: DevBuf,
        d_ll8b_base_seq: DevBuf,
        d_ll8b_timeouts: DevBuf,
        d_pos: DevBuf,
        d_pos_mtp: DevBuf,
        d_tok_ids: DevBuf,
        d_verify_toks: DevBuf,
        d_batch_slots: DevBuf,
        d_batch_pos: DevBuf,
        d_p2p_bar: DevBuf,
        d_p2p_bar_ptrs: DevBuf,
        d_p2p_base_seq: DevBuf,
        d_p2p_timeout: DevBuf,
        p2p_send: [DevBuf; 2],
        d_vis_rows: DevBuf,
        d_vis_emb: DevBuf,
    }

    impl RankScratch {
        fn alloc(dev_id: i32, vocab_local: usize, max_seq: usize) -> Result<Self, String> {
            let c = MAX_PREFILL_CHUNK;
            // 16K -> batch=128 (8 MiB 1-shot), 128K -> batch=16 (8 MiB 서브배치)로 VRAM 상한 고정
            let idx_score_batch = (2_097_152usize / max_seq.max(1)).clamp(1, c);
            Ok(Self {
                emb_f16: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                x_state_f32: DevBuf::alloc(dev_id, c * 3 * 3072 * 4)?,
                x_att: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                x_sc: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                x_ffn: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                u_att: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                u_ffn: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                peer_tmp: DevBuf::alloc(dev_id, 2 * c * 3840 * 2)?,
                dense_h: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                dense_act: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                gdp_proj: DevBuf::alloc(dev_id, c * 4632 * 2)?,
                q_conv: DevBuf::alloc(dev_id, c * 768 * 2)?,
                k_conv: DevBuf::alloc(dev_id, c * 2304 * 2)?,
                v_conv: DevBuf::alloc(dev_id, c * 1152 * 2)?,
                beta_raw: DevBuf::alloc(dev_id, c * 18 * 2)?,
                decay_raw: DevBuf::alloc(dev_id, c * 6 * 2)?,
                gate_raw: DevBuf::alloc(dev_id, c * 384 * 2)?,
                gdp_o: DevBuf::alloc(dev_id, c * 384 * 2)?,
                gdp_og: DevBuf::alloc(dev_id, c * 384 * 2)?,
                dsa_qkv: DevBuf::alloc(dev_id, c * 1664 * 2)?,
                dsa_q: DevBuf::alloc(dev_id, c * 1024 * 2)?,
                dsa_k: DevBuf::alloc(dev_id, c * 256 * 2)?,
                dsa_v: DevBuf::alloc(dev_id, c * 256 * 2)?,
                dsa_o: DevBuf::alloc(dev_id, c * 1024 * 2)?,
                idx_qin: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                idx_q: DevBuf::alloc(dev_id, c * 512 * 2)?,
                idx_k_raw: DevBuf::alloc(dev_id, c * 128 * 2)?,
                idx_k: DevBuf::alloc(dev_id, c * 128 * 2)?,
                idx_w: DevBuf::alloc(dev_id, c * 4 * 4)?,
                idx_score_batch,
                idx_scores_elems: idx_score_batch * max_seq.max(1),
                idx_scores: DevBuf::alloc(dev_id, idx_score_batch * max_seq.max(1) * 4)?,
                idx_sel: DevBuf::alloc(dev_id, c * DSA_TOPK * 4)?,
                idx_host_scores: std::cell::RefCell::new(Vec::new()),
                idx_host_sel: std::cell::RefCell::new(vec![-1i32; c * DSA_TOPK]),
                router_logits: DevBuf::alloc(dev_id, c * 512 * 4)?,
                topk_ids: DevBuf::alloc(dev_id, c * 10 * 4)?,
                topk_wts: DevBuf::alloc(dev_id, c * 10 * 4)?,
                h_lat: DevBuf::alloc(dev_id, c * 768 * 2)?,
                moe_mid: DevBuf::alloc(dev_id, c * 10 * 4096 * 2)?,
                moe_ws: DevBuf::alloc(dev_id, 4608 * 1024)?,
                moe_lat_out: DevBuf::alloc(dev_id, c * 768 * 2)?,
                moe_lat_norm: DevBuf::alloc(dev_id, c * 768 * 2)?,
                routed_out: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                shared_out: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                moe_ar_pack: DevBuf::alloc(dev_id, c * 3840 * 2)?,
                h_final: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                logits_f32: DevBuf::alloc(dev_id, MAX_BATCH * vocab_local * 4)?,
                top64_ids: DevBuf::alloc(dev_id, MAX_BATCH * 64 * 4)?,
                top64_vals: DevBuf::alloc(dev_id, MAX_BATCH * 64 * 4)?,
                mtp_emb: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                mtp_cat: DevBuf::alloc(dev_id, c * 6144 * 2)?,
                mtp_res: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                mtp_res_tmp: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                mtp_out: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                mtp_prev_h: DevBuf::alloc(dev_id, 3072 * 2)?,
                mtp_step_h: DevBuf::alloc(dev_id, 3072 * 2)?,
                mtp_raw_h: DevBuf::alloc(dev_id, c * 3072 * 2)?,
                d_ll8b_inbox: DevBuf::alloc(dev_id, LL8B_INBOX_BYTES)?,
                d_ll8b_peer_ptrs: DevBuf::alloc(dev_id, 4 * std::mem::size_of::<u64>())?,
                d_ll8b_base_seq: DevBuf::alloc(dev_id, 4)?,
                d_ll8b_timeouts: DevBuf::alloc(dev_id, 4)?,
                d_pos: DevBuf::alloc(dev_id, 4)?,
                d_pos_mtp: DevBuf::alloc(dev_id, 4 * 4)?,
                d_tok_ids: DevBuf::alloc(dev_id, c * 4)?,
                d_verify_toks: DevBuf::alloc(dev_id, MAX_MTP_VERIFY * 4)?,
                d_batch_slots: DevBuf::alloc(dev_id, MAX_BATCH * 4)?,
                d_batch_pos: DevBuf::alloc(dev_id, MAX_BATCH * 4)?,
                d_p2p_bar: DevBuf::alloc(dev_id, 64)?,
                d_p2p_bar_ptrs: DevBuf::alloc(dev_id, 4 * std::mem::size_of::<u64>())?,
                d_p2p_base_seq: DevBuf::alloc(dev_id, 4)?,
                d_p2p_timeout: DevBuf::alloc(dev_id, 4)?,
                p2p_send: [DevBuf::alloc(dev_id, c * 3840 * 2)?, DevBuf::alloc(dev_id, c * 3840 * 2)?],
                d_vis_rows: DevBuf::alloc(dev_id, c * 4)?,
                d_vis_emb: DevBuf::alloc(dev_id, c * 3072 * 2)?,
            })
        }
    }

    #[derive(Clone, Copy)]
    struct GraphSlot {
        exec: *mut c_void,
        ar_count: u32,
        failed: bool,
    }
    impl Default for GraphSlot {
        fn default() -> Self {
            Self { exec: std::ptr::null_mut(), ar_count: 0, failed: false }
        }
    }
    struct NemoGraphCache {
        dev_id: i32,
        /// 0=m1_greedy, 1=m1_topk64, 2=m4_verify, 3=mtp_draft_m1, 4=mtp3_verify4_mega
        slots: [GraphSlot; 5],
    }
    impl NemoGraphCache {
        fn new(dev_id: i32) -> Self {
            Self { dev_id, slots: [GraphSlot::default(); 5] }
        }
        fn reset_all(&mut self) {
            unsafe {
                let _ = v100_sm70_set_device(self.dev_id);
                for sl in &mut self.slots {
                    if !sl.exec.is_null() {
                        let _ = v100_sm70_q4_graph_destroy(sl.exec);
                    }
                    *sl = GraphSlot::default();
                }
            }
        }
    }
    impl Drop for NemoGraphCache {
        fn drop(&mut self) {
            unsafe {
                let _ = v100_sm70_set_device(self.dev_id);
                for sl in &mut self.slots {
                    if !sl.exec.is_null() {
                        let _ = v100_sm70_q4_graph_destroy(sl.exec);
                        sl.exec = std::ptr::null_mut();
                    }
                }
            }
        }
    }

    struct RankModel {
        rank: usize,
        dev_id: i32,
        vocab_size: usize,
        vocab_start: usize,
        vocab_local: usize,
        max_seq: usize,
        max_slots: usize,
        avail_slots: usize,
        want_mtp: bool,
        stream: CudaStream,
        layers: Vec<LayerDev>,
        tok_emb: Option<DevBuf>,
        tok_emb_host: Option<Arc<Vec<u16>>>,
        emb_h2d_tmp: std::cell::RefCell<Vec<u16>>,
        readout_logit: DevBuf,
        final_norm: DevBuf,
        output_w: LinearWeight,
        mtp: Option<MtpDev>,
        mtp_pre_norm: bool,
        gdp_restore_ptrs: Option<DevBuf>,
        gdp_restore_n_layers: usize,
        graph_enabled: bool,
        ll8b_seq: std::cell::Cell<u32>,
        p2p_bar_seq: std::cell::Cell<u32>,
        graphs: std::cell::RefCell<NemoGraphCache>,
        prefix_stage: Option<PinnedBuf>,
        sc: RankScratch,
    }

    fn load_wide_conn(idx: &NemoChonkWeightsIndex, prefix: &str, dev_id: i32, st: *mut c_void) -> Result<WideConnDev, String> {
        let rl = idx.read_bf16_as_f32(&format!("{}.reader.read_logit", prefix), 3)?;
        let wl = idx.read_bf16_as_f32(&format!("{}.writer.write_logit", prefix), 3)?;
        let dl = idx.read_bf16_as_f32(&format!("{}.writer.discount.retention_logit", prefix), 3)?;
        Ok(WideConnDev {
            read_logit: DevBuf::from_f32(dev_id, &rl, st)?,
            write_logit: DevBuf::from_f32(dev_id, &wl, st)?,
            ret_logit: DevBuf::from_f32(dev_id, &dl, st)?,
        })
    }

    fn load_gdp_attn(idx: &NemoChonkWeightsIndex, lid: usize, rank: usize, dev_id: i32, alloc_hist: bool, policy: &QuantPolicy, st: *mut c_void) -> Result<GdpAttnDev, String> {
        let p = format!("layers.{}", lid);
        let att_norm = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16(&format!("{}.attention_norm.weight", p), 3072)?, st)?;
        let att_conn = load_wide_conn(idx, &format!("{}.attention_connection", p), dev_id, st)?;
        // Phase 2: wq(768)+wk(2304)+wv(1152)+w_beta(18)+w_decay(6)+wo_gate(384) = [4632, 3072] 단일 연속 패킹
        let mut w_all_host = Vec::with_capacity(4632 * 3072);
        w_all_host.extend_from_slice(&idx.read_bf16_as_f16_rows(&format!("{}.attention.wq.weight", p), rank * 768, 768, 3072)?);
        w_all_host.extend_from_slice(&idx.read_bf16_as_f16_rows(&format!("{}.attention.wk.weight", p), rank * 2304, 2304, 3072)?);
        w_all_host.extend_from_slice(&idx.read_bf16_as_f16_rows(&format!("{}.attention.wv.weight", p), rank * 1152, 1152, 3072)?);
        w_all_host.extend_from_slice(&idx.read_bf16_as_f16_rows(&format!("{}.attention.w_beta.weight", p), rank * 18, 18, 3072)?);
        w_all_host.extend_from_slice(&idx.read_bf16_as_f16_rows(&format!("{}.attention.w_decay.weight", p), rank * 6, 6, 3072)?);
        w_all_host.extend_from_slice(&idx.read_bf16_as_f16_rows(&format!("{}.attention.wo_gate.weight", p), rank * 384, 384, 3072)?);
        let w_all = LinearWeight::from_f16_host(dev_id, &w_all_host, 4632, 3072, LayerRole::AttentionQkv, policy, st)?;
        drop(w_all_host);
        let wo_host = idx.read_bf16_as_f16_cols(&format!("{}.attention.wo.weight", p), 3072, 1536, rank * 384, 384)?;
        let wo = LinearWeight::from_f16_host(dev_id, &wo_host, 3072, 384, LayerRole::AttentionOut, policy, st)?;
        let q_conv_w = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16_rows(&format!("{}.attention.q_conv1d.weight", p), rank * 768, 768, 4)?, st)?;
        let k_conv_w = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16_rows(&format!("{}.attention.k_conv1d.weight", p), rank * 2304, 2304, 4)?, st)?;
        let v_conv_w = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16_rows(&format!("{}.attention.v_conv1d.weight", p), rank * 1152, 1152, 4)?, st)?;
        let o_norm = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16_rows(&format!("{}.attention.o_norm.weight", p), rank * 384, 384, 1)?, st)?;
        let a_log = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16_rows(&format!("{}.attention.decay.A_log", p), rank * 6, 6, 1)?, st)?;
        let dt_bias = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16_rows(&format!("{}.attention.decay.dt_bias", p), rank * 6, 6, 1)?, st)?;
        // Deferred multi-slot pool allocation in allocate_slot_pools(max_slots)
        let q_conv_st = DevBuf::alloc(dev_id, 16)?;
        let k_conv_st = DevBuf::alloc(dev_id, 16)?;
        let v_conv_st = DevBuf::alloc(dev_id, 16)?;
        let gdp_state = DevBuf::alloc(dev_id, 16)?;
        let (q_conv_hist, k_conv_hist, v_conv_hist, gdp_state_hist) = if alloc_hist {
            (
                Some(DevBuf::alloc(dev_id, MAX_MTP_VERIFY * 768 * 3 * 2)?),
                Some(DevBuf::alloc(dev_id, MAX_MTP_VERIFY * 2304 * 3 * 2)?),
                Some(DevBuf::alloc(dev_id, MAX_MTP_VERIFY * 1152 * 3 * 2)?),
                Some(DevBuf::alloc(dev_id, MAX_MTP_VERIFY * 6 * 64 * 128 * 4)?),
            )
        } else {
            (None, None, None, None)
        };
        Ok(GdpAttnDev {
            att_norm, att_conn, w_all, wo,
            q_conv_w, k_conv_w, v_conv_w, o_norm, a_log, dt_bias,
            q_conv_st, k_conv_st, v_conv_st, gdp_state,
            q_conv_hist, k_conv_hist, v_conv_hist, gdp_state_hist,
        })
    }

    fn load_dsa_core(idx: &NemoChonkWeightsIndex, p: &str, rank: usize, dev_id: i32, max_seq: usize, alloc_slots: usize, policy: &QuantPolicy, st: *mut c_void) -> Result<DsaCoreDev, String> {
        let mut w_qkv_host = Vec::with_capacity(1664 * 3072);
        w_qkv_host.extend_from_slice(&idx.read_bf16_as_f16_rows(&format!("{}.attention.wq.weight", p), rank * 1024, 1024, 3072)?);
        w_qkv_host.extend_from_slice(&idx.read_bf16_as_f16(&format!("{}.attention.wk.weight", p), 256 * 3072)?);
        w_qkv_host.extend_from_slice(&idx.read_bf16_as_f16(&format!("{}.attention.wv.weight", p), 256 * 3072)?);
        w_qkv_host.extend_from_slice(&idx.read_bf16_as_f16(&format!("{}.attention.indexer.wk.weight", p), 128 * 3072)?);
        let w_qkv_idx = LinearWeight::from_f16_host(dev_id, &w_qkv_host, 1664, 3072, LayerRole::AttentionQkv, policy, st)?;
        drop(w_qkv_host);
        let wo_host = idx.read_bf16_as_f16_cols(&format!("{}.attention.wo.weight", p), 3072, 4096, rank * 1024, 1024)?;
        let wo = LinearWeight::from_f16_host(dev_id, &wo_host, 3072, 1024, LayerRole::AttentionOut, policy, st)?;
        let k_cache = DevBuf::alloc(dev_id, if alloc_slots > 0 { alloc_slots * max_seq * 256 * 2 } else { 16 })?;
        let v_cache = DevBuf::alloc(dev_id, if alloc_slots > 0 { alloc_slots * max_seq * 256 * 2 } else { 16 })?;
        let idx_q_in_w = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16(&format!("{}.attention.indexer.q_input_norm.weight", p), 3072)?, st)?;
        let idx_q_in_b = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16(&format!("{}.attention.indexer.q_input_norm.bias", p), 3072)?, st)?;
        let idx_wq_b_host = idx.read_bf16_as_f16(&format!("{}.attention.indexer.wq_b.weight", p), 512 * 3072)?;
        let idx_wq_b = LinearWeight::from_f16_host(dev_id, &idx_wq_b_host, 512, 3072, LayerRole::AttentionQkv, policy, st)?;
        let idx_k_ln_w = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16(&format!("{}.attention.indexer.k_norm.weight", p), 128)?, st)?;
        let idx_k_ln_b = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16(&format!("{}.attention.indexer.k_norm.bias", p), 128)?, st)?;
        let idx_weights_proj = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16(&format!("{}.attention.indexer.weights_proj.weight", p), 4 * 3072)?, st)?;
        let ik_fp4 = DevBuf::alloc(dev_id, if alloc_slots > 0 { alloc_slots * max_seq * (DSA_IDX_DIM / 2) } else { 16 })?;
        let ik_sc = DevBuf::alloc(dev_id, if alloc_slots > 0 { alloc_slots * max_seq * (DSA_IDX_DIM / 32) } else { 16 })?;
        Ok(DsaCoreDev {
            w_qkv_idx, wo, k_cache, v_cache,
            idx_q_in_w, idx_q_in_b, idx_wq_b, idx_k_ln_w, idx_k_ln_b, idx_weights_proj,
            ik_fp4, ik_sc,
        })
    }

    fn load_dsa_attn(idx: &NemoChonkWeightsIndex, lid: usize, rank: usize, dev_id: i32, max_seq: usize, policy: &QuantPolicy, st: *mut c_void) -> Result<DsaAttnDev, String> {
        let p = format!("layers.{}", lid);
        let att_norm = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16(&format!("{}.attention_norm.weight", p), 3072)?, st)?;
        let att_conn = load_wide_conn(idx, &format!("{}.attention_connection", p), dev_id, st)?;
        let core = load_dsa_core(idx, &p, rank, dev_id, max_seq, 0, policy, st)?;
        Ok(DsaAttnDev { att_norm, att_conn, core })
    }

    fn load_latent_moe_core(idx: &NemoChonkWeightsIndex, p: &str, rank: usize, dev_id: i32, policy: &QuantPolicy, st: *mut c_void) -> Result<LatentMoeCoreDev, String> {
        let mut w_gd_host = Vec::with_capacity(1280 * 3072);
        w_gd_host.extend_from_slice(&idx.read_bf16_as_f16(&format!("{}.gate.weight", p), 512 * 3072)?);
        w_gd_host.extend_from_slice(&idx.read_bf16_as_f16(&format!("{}.routed_expert_down_proj.weight", p), 768 * 3072)?);
        let w_gate_down = DevBuf::from_u16(dev_id, &w_gd_host, st)?;
        drop(w_gd_host);
        let router_bias = DevBuf::from_f32(dev_id, &idx.read_f32(&format!("{}.router_biases", p), 512)?, st)?;
        let routed_norm = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16(&format!("{}.routed_expert_norm.weight", p), 768)?, st)?;
        let up_host = idx.read_bf16_as_f16(&format!("{}.routed_expert_up_proj.weight", p), 3072 * 768)?;
        let up_proj = LinearWeight::from_f16_host(dev_id, &up_host, 3072, 768, LayerRole::MlpDown, policy, st)?;
        let sw1_host = idx.read_bf16_as_f16_rows(&format!("{}.shared_experts.w1.weight", p), rank * 1024, 1024, 3072)?;
        let shared_w1 = LinearWeight::from_f16_host(dev_id, &sw1_host, 1024, 3072, LayerRole::SharedExpert, policy, st)?;
        let sw2_host = idx.read_bf16_as_f16_cols(&format!("{}.shared_experts.w2.weight", p), 3072, 4096, rank * 1024, 1024)?;
        let shared_w2 = LinearWeight::from_f16_host(dev_id, &sw2_host, 3072, 1024, LayerRole::SharedExpert, policy, st)?;
        let (w1_u8, sc1_u8, w2_u8, sc2_u8) = idx.read_mxfp4_experts_ep_prefix(p, rank * 128, 128, 768, 4096, 4)?;
        let exp_w1 = DevBuf::from_u8(dev_id, &w1_u8, st)?;
        let exp_sc1 = DevBuf::from_u8(dev_id, &sc1_u8, st)?;
        let exp_w2 = DevBuf::from_u8(dev_id, &w2_u8, st)?;
        let exp_sc2 = DevBuf::from_u8(dev_id, &sc2_u8, st)?;
        Ok(LatentMoeCoreDev {
            w_gate_down, router_bias, routed_norm, up_proj,
            shared_w1, shared_w2, exp_w1, exp_sc1, exp_w2, exp_sc2,
        })
    }

    fn load_latent_moe(idx: &NemoChonkWeightsIndex, lid: usize, rank: usize, dev_id: i32, policy: &QuantPolicy, st: *mut c_void) -> Result<LatentMoeDev, String> {
        let p = format!("layers.{}", lid);
        let ffn_norm = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16(&format!("{}.ffn_norm.weight", p), 3072)?, st)?;
        let ffn_conn = load_wide_conn(idx, &format!("{}.ffn_connection", p), dev_id, st)?;
        let sc_norm = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16(&format!("{}.shortcut_moe_pre_norm.weight", p), 3072)?, st)?;
        let sc_read_logit = DevBuf::from_f32(dev_id, &idx.read_bf16_as_f32(&format!("{}.shortcut_moe_reader.read_logit", p), 3)?, st)?;
        let core = load_latent_moe_core(idx, &p, rank, dev_id, policy, st)?;
        Ok(LatentMoeDev { ffn_norm, ffn_conn, sc_norm, sc_read_logit, core })
    }

    fn load_mtp_dev(idx: &NemoChonkWeightsIndex, rank: usize, dev_id: i32, max_seq: usize, policy: &QuantPolicy, st: *mut c_void) -> Result<MtpDev, String> {
        let norm_e = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16("mtp_norm_e.weight", 3072)?, st)?;
        let norm_h = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16("mtp_norm_h.weight", 3072)?, st)?;
        let linear_w = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16("mtp_linear.weight", 3072 * 6144)?, st)?;
        let out_norm = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16("mtp_norm.weight", 3072)?, st)?;
        let att_norm = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16("mtp_layers.0.attention_norm.weight", 3072)?, st)?;
        let attn = load_dsa_core(idx, "mtp_layers.0", rank, dev_id, max_seq, 1, policy, st)?;
        let sc_norm = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16("mtp_layers.0.shortcut_moe_pre_norm.weight", 3072)?, st)?;
        let ffn_norm = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16("mtp_layers.0.ffn_norm.weight", 3072)?, st)?;
        let moe = load_latent_moe_core(idx, "mtp_layers.0", rank, dev_id, policy, st)?;
        Ok(MtpDev { norm_e, norm_h, linear_w, out_norm, att_norm, attn, sc_norm, ffn_norm, moe })
    }

    impl RankModel {
        fn load(cfg: &NemoChonkConfig, idx: &NemoChonkWeightsIndex, tok_emb_host_arc: Arc<Vec<u16>>, rank: usize, dev_id: i32, max_seq: usize) -> Result<Self, String> {
            cfg.validate_95b_phase1a()?;
            if max_seq == 0 || max_seq > 1_048_576 {
                return Err(format!("유효하지 않은 max_seq={} (허용 범위: 1..=1048576)", max_seq));
            }
            unsafe { ck(v100_sm70_set_device(dev_id), "rank_set_device")?; }
            let stream = CudaStream::create(dev_id)?;
            let st = stream.raw;
            let vocab_local = cfg.vocab_size / 4;
            let vocab_start = rank * vocab_local;
            let want_mtp = nemochonk_mtp_enabled_from_env() && cfg.supports_phase2_mtp()?;
            let quant_policy = QuantPolicy::from_env();

            let mut layers = Vec::with_capacity(cfg.layers.len());
            for spec in &cfg.layers {
                let lid = spec.layer_id;
                let ld = match spec.kind {
                    NemoLayerKind::DenseOnly => {
                        let p = format!("layers.{}", lid);
                        let ffn_norm = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16(&format!("{}.ffn_norm.weight", p), 3072)?, st)?;
                        let ffn_conn = load_wide_conn(idx, &format!("{}.ffn_connection", p), dev_id, st)?;
                        let w1_host = idx.read_bf16_as_f16_rows(&format!("{}.ffn.ffn.w1.weight", p), rank * 3072, 3072, 3072)?;
                        let w1 = LinearWeight::from_f16_host(dev_id, &w1_host, 3072, 3072, LayerRole::MlpGateUp, &quant_policy, st)?;
                        let w2_host = idx.read_bf16_as_f16_cols(&format!("{}.ffn.ffn.w2.weight", p), 3072, 12288, rank * 3072, 3072)?;
                        let w2 = LinearWeight::from_f16_host(dev_id, &w2_host, 3072, 3072, LayerRole::MlpDown, &quant_policy, st)?;
                        LayerDev::Dense(DenseLayerDev { ffn_norm, ffn_conn, w1, w2 })
                    }
                    NemoLayerKind::GdpOnly => LayerDev::GdpOnly(load_gdp_attn(idx, lid, rank, dev_id, want_mtp, &quant_policy, st)?),
                    NemoLayerKind::GdpMoe => LayerDev::GdpMoe(load_gdp_attn(idx, lid, rank, dev_id, want_mtp, &quant_policy, st)?, load_latent_moe(idx, lid, rank, dev_id, &quant_policy, st)?),
                    NemoLayerKind::DsaMoe => LayerDev::DsaMoe(load_dsa_attn(idx, lid, rank, dev_id, max_seq, &quant_policy, st)?, load_latent_moe(idx, lid, rank, dev_id, &quant_policy, st)?),
                    NemoLayerKind::DsaOnly => return Err("DsaOnly 레이어는 현재 체크포인트에 존재하지 않습니다".to_string()),
                };
                layers.push(ld);
            }

            // tok_emb(1.50 GiB/GPU)는 MTP·스크래치 적재 후 할당해 16GB급 GPU에서 호스트 RAM 공유 폴백 가능
            let readout_logit = DevBuf::from_f32(dev_id, &idx.read_bf16_as_f32("wide_residual_readout.read_logit", 3)?, st)?;
            let final_norm = DevBuf::from_u16(dev_id, &idx.read_bf16_as_f16("norm.weight", 3072)?, st)?;
            let output_w_host = idx.read_bf16_as_f16_rows("output.weight", vocab_start, vocab_local, 3072)?;
            let output_w = LinearWeight::from_f16_host(dev_id, &output_w_host, vocab_local, 3072, LayerRole::LmHead, &quant_policy, st)?;
            let mtp = if want_mtp {
                Some(load_mtp_dev(idx, rank, dev_id, max_seq, &quant_policy, st)?)
            } else {
                None
            };
            if rank == 0 && (quant_policy.w8a16_dense || quant_policy.w8a16_lmhead) {
                let mut act_b = output_w.vram_bytes();
                let mut eq_b = output_w.fp16_equiv_bytes();
                for l in &layers {
                    match l {
                        LayerDev::Dense(d) => {
                            act_b += d.w1.vram_bytes() + d.w2.vram_bytes();
                            eq_b += d.w1.fp16_equiv_bytes() + d.w2.fp16_equiv_bytes();
                        }
                        LayerDev::GdpOnly(g) => {
                            act_b += g.w_all.vram_bytes() + g.wo.vram_bytes();
                            eq_b += g.w_all.fp16_equiv_bytes() + g.wo.fp16_equiv_bytes();
                        }
                        LayerDev::GdpMoe(g, m) => {
                            act_b += g.w_all.vram_bytes() + g.wo.vram_bytes()
                                + m.core.up_proj.vram_bytes() + m.core.shared_w1.vram_bytes() + m.core.shared_w2.vram_bytes();
                            eq_b += g.w_all.fp16_equiv_bytes() + g.wo.fp16_equiv_bytes()
                                + m.core.up_proj.fp16_equiv_bytes() + m.core.shared_w1.fp16_equiv_bytes() + m.core.shared_w2.fp16_equiv_bytes();
                        }
                        LayerDev::DsaMoe(d, m) => {
                            act_b += d.core.w_qkv_idx.vram_bytes() + d.core.wo.vram_bytes() + d.core.idx_wq_b.vram_bytes()
                                + m.core.up_proj.vram_bytes() + m.core.shared_w1.vram_bytes() + m.core.shared_w2.vram_bytes();
                            eq_b += d.core.w_qkv_idx.fp16_equiv_bytes() + d.core.wo.fp16_equiv_bytes() + d.core.idx_wq_b.fp16_equiv_bytes()
                                + m.core.up_proj.fp16_equiv_bytes() + m.core.shared_w1.fp16_equiv_bytes() + m.core.shared_w2.fp16_equiv_bytes();
                        }
                    }
                }
                if let Some(ref mt) = mtp {
                    act_b += mt.attn.w_qkv_idx.vram_bytes() + mt.attn.wo.vram_bytes() + mt.attn.idx_wq_b.vram_bytes()
                        + mt.moe.up_proj.vram_bytes() + mt.moe.shared_w1.vram_bytes() + mt.moe.shared_w2.vram_bytes();
                    eq_b += mt.attn.w_qkv_idx.fp16_equiv_bytes() + mt.attn.wo.fp16_equiv_bytes() + mt.attn.idx_wq_b.fp16_equiv_bytes()
                        + mt.moe.up_proj.fp16_equiv_bytes() + mt.moe.shared_w1.fp16_equiv_bytes() + mt.moe.shared_w2.fp16_equiv_bytes();
                }
                eprintln!(
                    "[NemoChonk TP4] Unified Quant Layer W8A16(dense={}, lmhead={}, force_fp16=0x{:x}): linear_vram={:.2} GiB / GPU (FP16 {:.2} GiB, saved {:.2} GiB/GPU)",
                    quant_policy.w8a16_dense, quant_policy.w8a16_lmhead, quant_policy.force_fp16_roles,
                    act_b as f64 / (1024.0 * 1024.0 * 1024.0),
                    eq_b as f64 / (1024.0 * 1024.0 * 1024.0),
                    eq_b.saturating_sub(act_b) as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
            let (gdp_restore_ptrs, gdp_restore_n_layers) = (None, 0usize);
            let sc = RankScratch::alloc(dev_id, vocab_local, max_seq)?;
            sc.d_ll8b_inbox.zero(st)?;
            sc.d_ll8b_timeouts.zero(st)?;
            sc.d_p2p_bar.zero(st)?;
            sc.d_p2p_timeout.zero(st)?;
            unsafe {
                ck(v100_sm70_stream_sync(st), "ll8b_init_sync")?;
            }

            let mtp_pre_norm = std::env::var("LUCY_NEMOCHONK_MTP_PRE_NORM")
                .ok()
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
                .unwrap_or(false);
            let force_host_emb = std::env::var("LUCY_NEMOCHONK_HOST_EMB")
                .ok()
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
                .unwrap_or(false);
            const V100_ERR_OOM: i32 = 4;
            let (tok_emb, tok_emb_host) = if force_host_emb {
                if rank == 0 {
                    eprintln!("[NemoChonk TP4] LUCY_NEMOCHONK_HOST_EMB=1: tok_embeddings(1.50 GiB/GPU) 호스트 RAM 공유 활성화");
                }
                (None, Some(tok_emb_host_arc))
            } else {
                let emb_bytes = (tok_emb_host_arc.len() * 2).max(16);
                let mut emb_ptr: *mut c_void = std::ptr::null_mut();
                let alloc_rc = unsafe {
                    ck(v100_sm70_set_device(dev_id), "tok_emb_set_dev")?;
                    v100_sm70_malloc(&mut emb_ptr, emb_bytes)
                };
                if alloc_rc == 0 {
                    let buf = DevBuf { dev_id, ptr: emb_ptr, bytes: emb_bytes };
                    if !tok_emb_host_arc.is_empty() {
                        unsafe {
                            ck(
                                v100_sm70_memcpy_h2d(buf.ptr, tok_emb_host_arc.as_ptr() as *const c_void, tok_emb_host_arc.len() * 2, st),
                                "tok_emb_h2d",
                            )?;
                            ck(v100_sm70_stream_sync(st), "tok_emb_h2d_sync")?;
                        }
                    }
                    (Some(buf), None)
                } else if alloc_rc == V100_ERR_OOM {
                    eprintln!("[NemoChonk TP4] rank {} GPU VRAM OOM 감지: tok_embeddings(1.50 GiB) 호스트 RAM 공유 폴백 활성화", rank);
                    (None, Some(tok_emb_host_arc))
                } else {
                    return Err(format!("rank {} tok_embeddings GPU 할당 실패 (CUDA rc={})", rank, alloc_rc));
                }
            };
            let graph_enabled = nemochonk_graph_enabled_from_env();
            if rank == 0 && mtp.is_some() && mtp_pre_norm {
                eprintln!("[NemoChonk Phase 2] LUCY_NEMOCHONK_MTP_PRE_NORM=1 (pre-final_norm WideResidual hidden -> MTP h_prev)");
            }
            let n_gdp_layers = layers.iter().filter(|l| matches!(l, LayerDev::GdpOnly(_) | LayerDev::GdpMoe(_, _))).count();
            let n_dsa_layers = layers.iter().filter(|l| matches!(l, LayerDev::DsaMoe(_, _))).count();
            let per_slot_gdp = n_gdp_layers * (768 * 3 * 2 + 2304 * 3 * 2 + 1152 * 3 * 2 + 6 * 64 * 128 * 4);
            let per_slot_dsa = n_dsa_layers * max_seq * (256 * 2 + 256 * 2 + (DSA_IDX_DIM / 2) + (DSA_IDX_DIM / 32));
            let per_slot_bytes = (per_slot_gdp + per_slot_dsa).max(1);
            let mut free_b: usize = 0;
            let mut total_b: usize = 0;
            unsafe { ck(v100_sm70_mg_mem_info(dev_id, &mut free_b, &mut total_b), "nc_mem_info")?; }
            let reserve = if total_b >= 24usize * 1024 * 1024 * 1024 { 1280usize * 1024 * 1024 } else { 384usize * 1024 * 1024 };
            let avail_slots = (free_b.saturating_sub(reserve) / per_slot_bytes).clamp(1, MAX_BATCH);
            if rank == 0 {
                eprintln!(
                    "[NemoChonk TP4] VRAM 자동 슬롯 계산: free={:.2} GiB, per_slot={:.1} MiB -> avail_slots={}",
                    free_b as f64 / (1024.0 * 1024.0 * 1024.0),
                    per_slot_bytes as f64 / (1024.0 * 1024.0),
                    avail_slots
                );
            }
            Ok(Self {
                rank, dev_id, vocab_size: cfg.vocab_size, vocab_start, vocab_local, max_seq,
                max_slots: 1, avail_slots, want_mtp,
                stream, layers,
                tok_emb, tok_emb_host,
                emb_h2d_tmp: std::cell::RefCell::new(vec![0u16; MAX_PREFILL_CHUNK * 3072]),
                readout_logit, final_norm, output_w, mtp, mtp_pre_norm,
                gdp_restore_ptrs, gdp_restore_n_layers,
                graph_enabled,
                ll8b_seq: std::cell::Cell::new(1u32),
                p2p_bar_seq: std::cell::Cell::new(1u32),
                graphs: std::cell::RefCell::new(NemoGraphCache::new(dev_id)),
                prefix_stage: PinnedBuf::alloc(32 * 1024 * 1024).ok(),
                sc,
            })
        }

        fn allocate_slot_pools(&mut self, max_slots: usize) -> Result<(), String> {
            let ms = max_slots.clamp(1, MAX_BATCH);
            unsafe { ck(v100_sm70_set_device(self.dev_id), "pool_set_dev")?; }
            let st = self.stream.raw;
            let qb = 768 * 3 * 2;
            let kb = 2304 * 3 * 2;
            let vb = 1152 * 3 * 2;
            let sb = 6 * 64 * 128 * 4;
            for l in &mut self.layers {
                match l {
                    LayerDev::GdpOnly(g) | LayerDev::GdpMoe(g, _) => {
                        g.q_conv_st = DevBuf::alloc(self.dev_id, ms * qb)?;
                        g.k_conv_st = DevBuf::alloc(self.dev_id, ms * kb)?;
                        g.v_conv_st = DevBuf::alloc(self.dev_id, ms * vb)?;
                        g.gdp_state = DevBuf::alloc(self.dev_id, ms * sb)?;
                        g.q_conv_st.zero(st)?;
                        g.k_conv_st.zero(st)?;
                        g.v_conv_st.zero(st)?;
                        g.gdp_state.zero(st)?;
                    }
                    LayerDev::DsaMoe(d, _) => {
                        d.core.k_cache = DevBuf::alloc(self.dev_id, ms * self.max_seq * 256 * 2)?;
                        d.core.v_cache = DevBuf::alloc(self.dev_id, ms * self.max_seq * 256 * 2)?;
                        d.core.ik_fp4 = DevBuf::alloc(self.dev_id, ms * self.max_seq * (DSA_IDX_DIM / 2))?;
                        d.core.ik_sc = DevBuf::alloc(self.dev_id, ms * self.max_seq * (DSA_IDX_DIM / 32))?;
                    }
                    LayerDev::Dense(_) => {}
                }
            }
            if self.want_mtp {
                let mut ptrs: Vec<u64> = Vec::new();
                let mut n_gdp = 0usize;
                for l in &self.layers {
                    if let LayerDev::GdpOnly(g) | LayerDev::GdpMoe(g, _) = l {
                        if let (Some(qh), Some(kh), Some(vh), Some(sh)) = (
                            g.q_conv_hist.as_ref(), g.k_conv_hist.as_ref(),
                            g.v_conv_hist.as_ref(), g.gdp_state_hist.as_ref(),
                        ) {
                            ptrs.push(g.q_conv_st.ptr as u64);
                            ptrs.push(qh.ptr as u64);
                            ptrs.push(g.k_conv_st.ptr as u64);
                            ptrs.push(kh.ptr as u64);
                            ptrs.push(g.v_conv_st.ptr as u64);
                            ptrs.push(vh.ptr as u64);
                            ptrs.push(g.gdp_state.ptr as u64);
                            ptrs.push(sh.ptr as u64);
                            n_gdp += 1;
                        }
                    }
                }
                if n_gdp > 0 {
                    let bytes = unsafe {
                        std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, ptrs.len() * std::mem::size_of::<u64>())
                    };
                    self.gdp_restore_ptrs = Some(DevBuf::from_u8(self.dev_id, bytes, st)?);
                    self.gdp_restore_n_layers = n_gdp;
                }
            }
            self.max_slots = ms;
            unsafe { ck(v100_sm70_stream_sync(st), "pool_alloc_sync") }
        }

        fn reset_slot_state(&self, slot: usize) -> Result<(), String> {
            unsafe { ck(v100_sm70_set_device(self.dev_id), "reset_set_device")?; }
            let st = self.stream.raw;
            let qb = 768 * 3 * 2;
            let kb = 2304 * 3 * 2;
            let vb = 1152 * 3 * 2;
            let sb = 6 * 64 * 128 * 4;
            for l in &self.layers {
                match l {
                    LayerDev::GdpOnly(g) | LayerDev::GdpMoe(g, _) => unsafe {
                        ck(v100_sm70_memset_zero((g.q_conv_st.ptr as *mut u8).add(slot * qb) as *mut c_void, qb, st), "rst_q")?;
                        ck(v100_sm70_memset_zero((g.k_conv_st.ptr as *mut u8).add(slot * kb) as *mut c_void, kb, st), "rst_k")?;
                        ck(v100_sm70_memset_zero((g.v_conv_st.ptr as *mut u8).add(slot * vb) as *mut c_void, vb, st), "rst_v")?;
                        ck(v100_sm70_memset_zero((g.gdp_state.ptr as *mut u8).add(slot * sb) as *mut c_void, sb, st), "rst_g")?;
                    },
                    _ => {}
                }
            }
            unsafe { ck(v100_sm70_stream_sync(st), "reset_sync") }
        }

        fn upload_p2p_bar_ptrs(&self, bus: &SharedPeerBus) -> Result<(), String> {
            let ptrs = *bus.p2p_bars.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                ck(v100_sm70_set_device(self.dev_id), "p2p_ptrs_dev")?;
                ck(
                    v100_sm70_memcpy_h2d(
                        self.sc.d_p2p_bar_ptrs.ptr,
                        ptrs.as_ptr() as *const c_void,
                        ptrs.len() * std::mem::size_of::<u64>(),
                        self.stream.raw,
                    ),
                    "p2p_ptrs_h2d",
                )?;
                ck(v100_sm70_stream_sync(self.stream.raw), "p2p_ptrs_sync")
            }
        }

        fn check_p2p_timeout(&self) -> Result<(), String> {
            let mut cnt = 0u32;
            unsafe {
                ck(v100_sm70_set_device(self.dev_id), "p2p_to_dev")?;
                ck(v100_sm70_memcpy_d2h(&mut cnt as *mut u32 as *mut c_void, self.sc.d_p2p_timeout.ptr, 4, self.stream.raw), "p2p_to_d2h")?;
                ck(v100_sm70_stream_sync(self.stream.raw), "p2p_to_sync")?;
            }
            if cnt != 0 {
                return Err(format!("rank {} P2pGpu 배리어 타임아웃 (count={})", self.rank, cnt));
            }
            Ok(())
        }

        fn estimate_prefix_snapshot_bytes(&self, prefix_len: usize, include_mtp: bool) -> usize {
            let mut n_gdp = 0usize;
            let mut n_dsa = 0usize;
            for l in &self.layers {
                match l {
                    LayerDev::GdpOnly(_) | LayerDev::GdpMoe(_, _) => n_gdp += 1,
                    LayerDev::DsaMoe(_, _) => n_dsa += 1,
                    _ => {}
                }
            }
            let gdp_bytes = 4 * n_gdp * (768 * 3 * 2 + 2304 * 3 * 2 + 1152 * 3 * 2 + 6 * 64 * 128 * 4);
            let per_tok_dsa = 256 * 2 + 256 * 2 + (DSA_IDX_DIM / 2) + (DSA_IDX_DIM / 32);
            let mut dsa_bytes = n_dsa * prefix_len * per_tok_dsa;
            if include_mtp && self.mtp.is_some() {
                dsa_bytes += prefix_len.saturating_sub(1) * per_tok_dsa + 3072 * 2;
            }
            gdp_bytes + dsa_bytes + prefix_len * 4
        }

        fn capture_prefix_rank_state(&self, slot: usize, prefix_len: usize, save_dsa: bool, include_mtp: bool) -> Result<(Vec<u8>, Vec<u8>), String> {
            struct SyncGuard { dev: i32, st: *mut c_void, armed: bool }
            impl Drop for SyncGuard {
                fn drop(&mut self) {
                    if self.armed {
                        unsafe {
                            let _ = v100_sm70_set_device(self.dev);
                            let _ = v100_sm70_stream_sync(self.st);
                        }
                    }
                }
            }
            let st = self.stream.raw;
            unsafe { ck(v100_sm70_set_device(self.dev_id), "pf_cap_set_dev")?; }
            let qb = 768 * 3 * 2;
            let kb = 2304 * 3 * 2;
            let vb = 1152 * 3 * 2;
            let sb = 6 * 64 * 128 * 4;
            let gdp_layer_bytes = qb + kb + vb + sb;
            let n_gdp = self.layers.iter().filter(|l| matches!(l, LayerDev::GdpOnly(_) | LayerDev::GdpMoe(_, _))).count();
            // Declare output Vecs BEFORE SyncGuard so SyncGuard drops first (syncing GPU DMA before heap free on error).
            let mut gdp_buf = vec![0u8; n_gdp * gdp_layer_bytes];
            let mut dsa_buf = Vec::new();
            let mut guard = SyncGuard { dev: self.dev_id, st, armed: true };
            let pb_opt = self.prefix_stage.as_ref();
            let run_d2h_list = |dst: &mut [u8], items: &[(*const c_void, usize, &str)]| -> Result<(), String> {
                let mut off = 0usize;
                let mut staged = 0usize;
                let mut flush_off = 0usize;
                for &(src_dev, bytes, tag) in items {
                    if bytes == 0 { continue; }
                    if let Some(pb) = pb_opt {
                        let mut rem = bytes;
                        let mut dev_off = 0usize;
                        while rem > 0 {
                            if staged == pb.bytes {
                                unsafe {
                                    ck(v100_sm70_stream_sync(st), "pf_cap_stage_sync")?;
                                    let src_s = std::slice::from_raw_parts(pb.ptr as *const u8, staged);
                                    dst[flush_off..flush_off + staged].copy_from_slice(src_s);
                                }
                                flush_off += staged;
                                staged = 0;
                            }
                            let take = rem.min(pb.bytes - staged);
                            unsafe {
                                ck(
                                    v100_sm70_memcpy_d2h(
                                        (pb.ptr as *mut u8).add(staged) as *mut c_void,
                                        (src_dev as *const u8).add(dev_off) as *const c_void,
                                        take,
                                        st,
                                    ),
                                    tag,
                                )?;
                            }
                            staged += take;
                            dev_off += take;
                            rem -= take;
                        }
                    } else {
                        if off + bytes > dst.len() {
                            return Err(format!("prefix d2h OOB: {} + {} > {}", off, bytes, dst.len()));
                        }
                        unsafe {
                            ck(v100_sm70_memcpy_d2h(dst[off..].as_mut_ptr() as *mut c_void, src_dev, bytes, st), tag)?;
                        }
                        off += bytes;
                    }
                }
                if let Some(pb) = pb_opt {
                    if staged > 0 {
                        unsafe {
                            ck(v100_sm70_stream_sync(st), "pf_cap_stage_sync")?;
                            let src_s = std::slice::from_raw_parts(pb.ptr as *const u8, staged);
                            dst[flush_off..flush_off + staged].copy_from_slice(src_s);
                        }
                    }
                }
                Ok(())
            };
            let mut gdp_items: Vec<(*const c_void, usize, &str)> = Vec::with_capacity(n_gdp * 4);
            for l in &self.layers {
                if let LayerDev::GdpOnly(g) | LayerDev::GdpMoe(g, _) = l {
                    unsafe {
                        gdp_items.push(((g.q_conv_st.ptr as *const u8).add(slot * qb) as *const c_void, qb, "pf_cap_qc"));
                        gdp_items.push(((g.k_conv_st.ptr as *const u8).add(slot * kb) as *const c_void, kb, "pf_cap_kc"));
                        gdp_items.push(((g.v_conv_st.ptr as *const u8).add(slot * vb) as *const c_void, vb, "pf_cap_vc"));
                        gdp_items.push(((g.gdp_state.ptr as *const u8).add(slot * sb) as *const c_void, sb, "pf_cap_gs"));
                    }
                }
            }
            run_d2h_list(&mut gdp_buf, &gdp_items)?;
            if save_dsa {
                let n_dsa = self.layers.iter().filter(|l| matches!(l, LayerDev::DsaMoe(_, _))).count();
                let k_b = prefix_len * 256 * 2;
                let v_b = prefix_len * 256 * 2;
                let f_b = prefix_len * (DSA_IDX_DIM / 2);
                let s_b = prefix_len * (DSA_IDX_DIM / 32);
                let mtp_n = prefix_len.saturating_sub(1);
                let mtp_extra = if include_mtp && self.mtp.is_some() {
                    mtp_n * (256 * 2 + 256 * 2 + (DSA_IDX_DIM / 2) + (DSA_IDX_DIM / 32)) + 3072 * 2
                } else {
                    0
                };
                dsa_buf.resize(n_dsa * (k_b + v_b + f_b + s_b) + mtp_extra, 0u8);
                let mut dsa_items: Vec<(*const c_void, usize, &str)> = Vec::with_capacity(n_dsa * 4 + 5);
                for l in &self.layers {
                    if let LayerDev::DsaMoe(d, _) = l {
                        unsafe {
                            let sl_kv = slot * self.max_seq * 256 * 2;
                            let sl_fp = slot * self.max_seq * (DSA_IDX_DIM / 2);
                            let sl_sc = slot * self.max_seq * (DSA_IDX_DIM / 32);
                            dsa_items.push(((d.core.k_cache.ptr as *const u8).add(sl_kv) as *const c_void, k_b, "pf_cap_dk"));
                            dsa_items.push(((d.core.v_cache.ptr as *const u8).add(sl_kv) as *const c_void, v_b, "pf_cap_dv"));
                            dsa_items.push(((d.core.ik_fp4.ptr as *const u8).add(sl_fp) as *const c_void, f_b, "pf_cap_df"));
                            dsa_items.push(((d.core.ik_sc.ptr as *const u8).add(sl_sc) as *const c_void, s_b, "pf_cap_ds"));
                        }
                    }
                }
                if include_mtp {
                    if let Some(ref mtp) = self.mtp {
                        let mk_b = mtp_n * 256 * 2;
                        let mv_b = mtp_n * 256 * 2;
                        let mf_b = mtp_n * (DSA_IDX_DIM / 2);
                        let ms_b = mtp_n * (DSA_IDX_DIM / 32);
                        if mtp_n > 0 {
                            dsa_items.push((mtp.attn.k_cache.ptr as *const c_void, mk_b, "pf_cap_mk"));
                            dsa_items.push((mtp.attn.v_cache.ptr as *const c_void, mv_b, "pf_cap_mv"));
                            dsa_items.push((mtp.attn.ik_fp4.ptr as *const c_void, mf_b, "pf_cap_mf"));
                            dsa_items.push((mtp.attn.ik_sc.ptr as *const c_void, ms_b, "pf_cap_ms"));
                        }
                        dsa_items.push((self.sc.mtp_prev_h.ptr as *const c_void, 3072 * 2, "pf_cap_mph"));
                    }
                }
                run_d2h_list(&mut dsa_buf, &dsa_items)?;
            }
            if pb_opt.is_none() {
                unsafe { ck(v100_sm70_stream_sync(st), "pf_cap_sync")?; }
            }
            guard.armed = false;
            Ok((gdp_buf, dsa_buf))
        }

        fn restore_prefix_rank_state(&self, slot: usize, entry: &NemoPrefixEntry, restore_mtp: bool) -> Result<(), String> {
            struct SyncGuard { dev: i32, st: *mut c_void, armed: bool }
            impl Drop for SyncGuard {
                fn drop(&mut self) {
                    if self.armed {
                        unsafe {
                            let _ = v100_sm70_set_device(self.dev);
                            let _ = v100_sm70_stream_sync(self.st);
                        }
                    }
                }
            }
            let st = self.stream.raw;
            let mut guard = SyncGuard { dev: self.dev_id, st, armed: true };
            unsafe { ck(v100_sm70_set_device(self.dev_id), "pf_rst_set_dev")?; }
            let pb_opt = self.prefix_stage.as_ref();
            let mut staged = 0usize;
            let mut push_h2d = |src: &[u8], off: &mut usize, dst_dev: *mut c_void, bytes: usize, tag: &str| -> Result<(), String> {
                if bytes == 0 { return Ok(()); }
                if let Some(pb) = pb_opt {
                    let mut rem = bytes;
                    let mut dev_off = 0usize;
                    while rem > 0 {
                        if staged == pb.bytes {
                            unsafe { ck(v100_sm70_stream_sync(st), "pf_rst_stage_sync")?; }
                            staged = 0;
                        }
                        let take = rem.min(pb.bytes - staged);
                        unsafe {
                            let dst_s = std::slice::from_raw_parts_mut((pb.ptr as *mut u8).add(staged), take);
                            dst_s.copy_from_slice(&src[*off..*off + take]);
                            ck(
                                v100_sm70_memcpy_h2d(
                                    (dst_dev as *mut u8).add(dev_off) as *mut c_void,
                                    (pb.ptr as *const u8).add(staged) as *const c_void,
                                    take,
                                    st,
                                ),
                                tag,
                            )?;
                        }
                        staged += take;
                        dev_off += take;
                        *off += take;
                        rem -= take;
                    }
                } else {
                    unsafe {
                        ck(v100_sm70_memcpy_h2d(dst_dev, src.as_ptr().add(*off) as *const c_void, bytes, st), tag)?;
                    }
                    *off += bytes;
                }
                Ok(())
            };
            let qb = 768 * 3 * 2;
            let kb = 2304 * 3 * 2;
            let vb = 1152 * 3 * 2;
            let sb = 6 * 64 * 128 * 4;
            let gdp_buf = &entry.gdp_ranks[self.rank];
            let mut goff = 0usize;
            for l in &self.layers {
                if let LayerDev::GdpOnly(g) | LayerDev::GdpMoe(g, _) = l {
                    if goff + qb + kb + vb + sb > gdp_buf.len() {
                        return Err("prefix cache gdp snapshot truncated".to_string());
                    }
                    unsafe {
                        push_h2d(gdp_buf, &mut goff, (g.q_conv_st.ptr as *mut u8).add(slot * qb) as *mut c_void, qb, "pf_rst_qc")?;
                        push_h2d(gdp_buf, &mut goff, (g.k_conv_st.ptr as *mut u8).add(slot * kb) as *mut c_void, kb, "pf_rst_kc")?;
                        push_h2d(gdp_buf, &mut goff, (g.v_conv_st.ptr as *mut u8).add(slot * vb) as *mut c_void, vb, "pf_rst_vc")?;
                        push_h2d(gdp_buf, &mut goff, (g.gdp_state.ptr as *mut u8).add(slot * sb) as *mut c_void, sb, "pf_rst_gs")?;
                    }
                }
            }
            let prefix_len = entry.tokens.len();
            let dsa_buf = &entry.dsa_shared;
            let k_b = prefix_len * 256 * 2;
            let v_b = prefix_len * 256 * 2;
            let f_b = prefix_len * (DSA_IDX_DIM / 2);
            let s_b = prefix_len * (DSA_IDX_DIM / 32);
            let mut doff = 0usize;
            for l in &self.layers {
                if let LayerDev::DsaMoe(d, _) = l {
                    if doff + k_b + v_b + f_b + s_b > dsa_buf.len() {
                        return Err("prefix cache dsa snapshot truncated".to_string());
                    }
                    unsafe {
                        let sl_kv = slot * self.max_seq * 256 * 2;
                        let sl_fp = slot * self.max_seq * (DSA_IDX_DIM / 2);
                        let sl_sc = slot * self.max_seq * (DSA_IDX_DIM / 32);
                        push_h2d(dsa_buf, &mut doff, (d.core.k_cache.ptr as *mut u8).add(sl_kv) as *mut c_void, k_b, "pf_rst_dk")?;
                        push_h2d(dsa_buf, &mut doff, (d.core.v_cache.ptr as *mut u8).add(sl_kv) as *mut c_void, v_b, "pf_rst_dv")?;
                        push_h2d(dsa_buf, &mut doff, (d.core.ik_fp4.ptr as *mut u8).add(sl_fp) as *mut c_void, f_b, "pf_rst_df")?;
                        push_h2d(dsa_buf, &mut doff, (d.core.ik_sc.ptr as *mut u8).add(sl_sc) as *mut c_void, s_b, "pf_rst_ds")?;
                    }
                }
            }
            if restore_mtp && entry.has_mtp {
                if let Some(ref mtp) = self.mtp {
                    let mtp_n = prefix_len.saturating_sub(1);
                    let mk_b = mtp_n * 256 * 2;
                    let mv_b = mtp_n * 256 * 2;
                    let mf_b = mtp_n * (DSA_IDX_DIM / 2);
                    let ms_b = mtp_n * (DSA_IDX_DIM / 32);
                    if doff + mk_b + mv_b + mf_b + ms_b + 3072 * 2 > dsa_buf.len() {
                        return Err("prefix cache mtp snapshot truncated".to_string());
                    }
                    if mtp_n > 0 {
                        push_h2d(dsa_buf, &mut doff, mtp.attn.k_cache.ptr, mk_b, "pf_rst_mk")?;
                        push_h2d(dsa_buf, &mut doff, mtp.attn.v_cache.ptr, mv_b, "pf_rst_mv")?;
                        push_h2d(dsa_buf, &mut doff, mtp.attn.ik_fp4.ptr, mf_b, "pf_rst_mf")?;
                        push_h2d(dsa_buf, &mut doff, mtp.attn.ik_sc.ptr, ms_b, "pf_rst_ms")?;
                    }
                    push_h2d(dsa_buf, &mut doff, self.sc.mtp_prev_h.ptr, 3072 * 2, "pf_rst_mph")?;
                }
            }
            unsafe { ck(v100_sm70_stream_sync(st), "pf_rst_sync")?; }
            guard.armed = false;
            Ok(())
        }

        fn upload_ll8b_peer_ptrs(&self, bus: &SharedPeerBus) -> Result<(), String> {
            let ptrs = *bus.ll8b_inboxes.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                ck(v100_sm70_set_device(self.dev_id), "ll8b_ptrs_set_dev")?;
                ck(
                    v100_sm70_memcpy_h2d(
                        self.sc.d_ll8b_peer_ptrs.ptr,
                        ptrs.as_ptr() as *const c_void,
                        ptrs.len() * std::mem::size_of::<u64>(),
                        self.stream.raw,
                    ),
                    "ll8b_ptrs_h2d",
                )?;
                ck(v100_sm70_stream_sync(self.stream.raw), "ll8b_ptrs_sync")
            }
        }

        fn check_ll8b_timeout_val(&self, cnt: u32) -> Result<(), String> {
            if cnt != 0 {
                return Err(format!("rank {} LL8B P2P AllReduce 타임아웃 발생 (count={})", self.rank, cnt));
            }
            Ok(())
        }

        fn check_ll8b_timeouts(&self) -> Result<(), String> {
            let mut cnt = 0u32;
            unsafe {
                ck(v100_sm70_set_device(self.dev_id), "ll8b_to_set_dev")?;
                ck(
                    v100_sm70_memcpy_d2h(
                        &mut cnt as *mut u32 as *mut c_void,
                        self.sc.d_ll8b_timeouts.ptr,
                        4,
                        self.stream.raw,
                    ),
                    "ll8b_to_d2h",
                )?;
                ck(v100_sm70_stream_sync(self.stream.raw), "ll8b_to_sync")?;
            }
            self.check_ll8b_timeout_val(cnt)
        }

        fn reset_ll8b_state(&self) -> Result<(), String> {
            unsafe { ck(v100_sm70_set_device(self.dev_id), "ll8b_rst_dev")?; }
            let st = self.stream.raw;
            self.sc.d_ll8b_inbox.zero(st)?;
            self.sc.d_ll8b_timeouts.zero(st)?;
            self.sc.d_p2p_bar.zero(st)?;
            self.sc.d_p2p_timeout.zero(st)?;
            unsafe { ck(v100_sm70_stream_sync(st), "ll8b_rst_sync")?; }
            self.ll8b_seq.set(1u32);
            self.p2p_bar_seq.set(1u32);
            Ok(())
        }

        /// Phase 3: 32개 GDP 층 상태를 단일 배치 커널 1방(128 D2D memcpy -> 1 kernel)으로 O(1) 복원한다.
        fn restore_gdp_verify_step(&self, step_idx: usize) -> Result<(), String> {
            if step_idx >= MAX_MTP_VERIFY {
                return Err(format!("GDP 히스토리 복원 인덱스 초과: {}", step_idx));
            }
            let st = self.stream.raw;
            if let Some(ref pbuf) = self.gdp_restore_ptrs {
                if self.gdp_restore_n_layers > 0 {
                    unsafe {
                        ck(v100_sm70_ml5_gdp_restore_batch_f32(
                            pbuf.ptr as *const u64,
                            self.gdp_restore_n_layers as i32,
                            step_idx as i32,
                            st,
                        ), "restore_gdp_batch")?;
                    }
                    return Ok(());
                }
            }
            for l in &self.layers {
                if let LayerDev::GdpOnly(g) | LayerDev::GdpMoe(g, _) = l {
                    let qh = g.q_conv_hist.as_ref().ok_or_else(|| "q_conv_hist 미할당".to_string())?;
                    let kh = g.k_conv_hist.as_ref().ok_or_else(|| "k_conv_hist 미할당".to_string())?;
                    let vh = g.v_conv_hist.as_ref().ok_or_else(|| "v_conv_hist 미할당".to_string())?;
                    let sh = g.gdp_state_hist.as_ref().ok_or_else(|| "gdp_state_hist 미할당".to_string())?;
                    let qb = 768 * 3 * 2;
                    let kb = 2304 * 3 * 2;
                    let vb = 1152 * 3 * 2;
                    let sb = 6 * 64 * 128 * 4;
                    unsafe {
                        ck(v100_sm70_ml5_memcpy_d2d(g.q_conv_st.ptr, (qh.ptr as *const u8).add(step_idx * qb) as *const c_void, qb, st), "restore_qconv")?;
                        ck(v100_sm70_ml5_memcpy_d2d(g.k_conv_st.ptr, (kh.ptr as *const u8).add(step_idx * kb) as *const c_void, kb, st), "restore_kconv")?;
                        ck(v100_sm70_ml5_memcpy_d2d(g.v_conv_st.ptr, (vh.ptr as *const u8).add(step_idx * vb) as *const c_void, vb, st), "restore_vconv")?;
                        ck(v100_sm70_ml5_memcpy_d2d(g.gdp_state.ptr, (sh.ptr as *const u8).add(step_idx * sb) as *const c_void, sb, st), "restore_gdp_st")?;
                    }
                }
            }
            Ok(())
        }
    }

    #[derive(Clone)]
    enum BatchAction {
        Shutdown,
        AdmitPrefill { slot: usize, job: Arc<GenJob>, want_mtp: bool },
        PrefillInit { slot: usize, job: Arc<GenJob>, want_mtp: bool },
        PrefillChunkStep {
            slot: usize,
            job: Arc<GenJob>,
            pos: usize,
            chunk_len: usize,
            want_logits: bool,
            want_mtp: bool,
            save_ckpt: bool,
            seed_rng: u64,
        },
        SingleMtpStep { slot: usize, cur_tok: i32, pos: usize, rem: usize, sampling: SamplingParams, min_p: f32, seed_rng: u64 },
        SingleM1Step { slot: usize, cur_tok: i32, pos: usize, sampling: SamplingParams, min_p: f32, seed_rng: u64 },
        BatchedDecode {
            slot_ids: Vec<i32>,
            positions: Vec<i32>,
            tok_ids: Vec<i32>,
            samplings: Vec<SamplingParams>,
            min_ps: Vec<f32>,
            rngs: Vec<u64>,
        },
    }

    struct SharedPeerBus {
        sync: CancellableSyncBus,
        devs: [i32; 4],
        p2p_all_ok: bool,
        pinned_ar: Option<PinnedArHost>,
        ptrs: Mutex<[[usize; 4]; 4]>,
        p2p_send_ptrs: Mutex<[[usize; 4]; 2]>,
        p2p_bars: Mutex<[u64; 4]>,
        cands: Mutex<Vec<Vec<(i32, f32)>>>,
        slot_cands: Mutex<Vec<Vec<Vec<(i32, f32)>>>>,
        full_shards: Mutex<Vec<Vec<f32>>>,
        next_token: Mutex<i32>,
        stop_state: Mutex<(i32, usize)>,
        verify_tokens: Mutex<Vec<i32>>,
        mtp_verify_res: Mutex<(usize, i32)>,
        batch_action: Mutex<BatchAction>,
        batch_tokens: Mutex<Vec<i32>>,
        batch_rngs: Mutex<Vec<u64>>,
        ll8b_inboxes: Mutex<[u64; 4]>,
        graph_ok_mask: Mutex<u32>,
        quiesced: (Mutex<usize>, Condvar),
        prefix_cache: Mutex<NemoPrefixCache>,
        prefix_restore: Mutex<Option<Arc<NemoPrefixEntry>>>,
        prefix_save_flag: Mutex<bool>,
        prefix_save_gdp: Mutex<[Vec<u8>; 4]>,
        prefix_save_dsa: Mutex<Vec<u8>>,
        active_slots: AtomicUsize,
        queued_requests: AtomicUsize,
        pending_prefill_tokens: AtomicUsize,
        used_kv_blocks: AtomicUsize,
        switchboard: crate::runtime::switchboard::RuntimeSwitchBoard,
        total_requests: AtomicU64,
        mtp_accepted: AtomicU64,
        mtp_proposed: AtomicU64,
        mtp_steps: AtomicU64,
    }

    impl SharedPeerBus {
        fn new(devs: [i32; 4], p2p_all_ok: bool) -> Self {
            let pinned_ar = if !p2p_all_ok {
                match PinnedArHost::new(MAX_PREFILL_CHUNK * 3840) {
                    Ok(p) => Some(p),
                    Err(e) => {
                        eprintln!("[WARN][NemoChonk] PinnedArHost alloc failed ({}), falling back to peer memcpy", e);
                        None
                    }
                }
            } else {
                None
            };
            Self {
                sync: CancellableSyncBus::new(4),
                devs,
                p2p_all_ok,
                pinned_ar,
                ptrs: Mutex::new([[0usize; 4]; 4]),
                p2p_send_ptrs: Mutex::new([[0usize; 4]; 2]),
                p2p_bars: Mutex::new([0u64; 4]),
                cands: Mutex::new(vec![Vec::new(); 4]),
                slot_cands: Mutex::new(vec![Vec::new(); 4]),
                full_shards: Mutex::new(vec![Vec::new(); 4]),
                next_token: Mutex::new(NEMOCHONK_EOS_ID),
                stop_state: Mutex::new((0, 0)),
                verify_tokens: Mutex::new(Vec::new()),
                mtp_verify_res: Mutex::new((0, NEMOCHONK_EOS_ID)),
                batch_action: Mutex::new(BatchAction::Shutdown),
                batch_tokens: Mutex::new(Vec::new()),
                batch_rngs: Mutex::new(Vec::new()),
                ll8b_inboxes: Mutex::new([0u64; 4]),
                graph_ok_mask: Mutex::new(0u32),
                quiesced: (Mutex::new(0), Condvar::new()),
                prefix_cache: Mutex::new(NemoPrefixCache::new(nemochonk_prefix_cache_bytes_from_env())),
                prefix_restore: Mutex::new(None),
                prefix_save_flag: Mutex::new(false),
                prefix_save_gdp: Mutex::new([Vec::new(), Vec::new(), Vec::new(), Vec::new()]),
                prefix_save_dsa: Mutex::new(Vec::new()),
                active_slots: AtomicUsize::new(0),
                queued_requests: AtomicUsize::new(0),
                pending_prefill_tokens: AtomicUsize::new(0),
                used_kv_blocks: AtomicUsize::new(0),
                switchboard: {
                    let mut sw = crate::runtime::switchboard::RuntimeSwitchBoard::mistral5_default();
                    sw.mixed_prefill_decode = false; // NemoChonk runs chunked prefill rather than fused mixed pass
                    sw.apply_env_overrides();
                    let mut warns = sw.resolve(crate::runtime::switchboard::HardwareArchGuard {
                        sm_arch: 70, tp_size: 4, p2p_ok: p2p_all_ok, is_uma: false,
                    });
                    if sw.prefill_chunk_tokens > MAX_PREFILL_CHUNK {
                        warns.push(format!("NemoChonk prefill_chunk_tokens={} clamped to MAX_PREFILL_CHUNK={}", sw.prefill_chunk_tokens, MAX_PREFILL_CHUNK));
                        sw.prefill_chunk_tokens = MAX_PREFILL_CHUNK;
                    }
                    sw.mixed_prefill_decode = false;
                    eprintln!("[NemoChonk v1.6] {}", sw.format_summary());
                    for w in &warns { eprintln!("[NemoChonk v1.6 WARN] {}", w); }
                    sw
                },
                total_requests: AtomicU64::new(0),
                mtp_accepted: AtomicU64::new(0),
                mtp_proposed: AtomicU64::new(0),
                mtp_steps: AtomicU64::new(0),
            }
        }

        /// [P1-2] 4랭크 전원 CUDA 스트림 정지·P2P 이탈 확인 후에만 DevBuf 해제를 허용한다.
        fn mark_and_wait_quiesced(&self) {
            let (lk, cv) = &self.quiesced;
            let mut g = lk.lock().unwrap_or_else(|e| e.into_inner());
            *g += 1;
            if *g >= 4 {
                cv.notify_all();
            } else {
                while *g < 4 {
                    g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
                }
            }
        }

        fn sync_allreduce_f16(&self, rank: usize, slot: usize, my_buf: *mut c_void, peer_tmp: *mut c_void, n_elems: usize, st: *mut c_void) -> Result<(), String> {
            let bytes = n_elems * 2;
            if !self.p2p_all_ok {
                if let Some(ref pa) = self.pinned_ar {
                    if n_elems <= pa.max_elems {
                        let r_d2h = unsafe {
                            ck(v100_sm70_memcpy_d2h(pa.in_bufs[rank].ptr, my_buf as *const c_void, bytes, st), "par_d2h")
                                .and_then(|_| ck(v100_sm70_stream_sync(st), "par_d2h_sync"))
                        };
                        if let Err(e) = r_d2h {
                            self.sync.fail_engine(format!("rank {} {}", rank, e));
                            return Err(e);
                        }
                        self.sync.step_barrier()?;
                        let chunk = (n_elems + 3) / 4;
                        let s0 = (rank * chunk).min(n_elems);
                        let s1 = ((rank + 1) * chunk).min(n_elems);
                        if s0 < s1 {
                            let srcs: [&[u16]; 4] = [
                                pa.in_bufs[0].as_u16_slice(n_elems),
                                pa.in_bufs[1].as_u16_slice(n_elems),
                                pa.in_bufs[2].as_u16_slice(n_elems),
                                pa.in_bufs[3].as_u16_slice(n_elems),
                            ];
                            let dst_chunk = unsafe { pa.sum_buf.as_u16_mut_range(s0, s1 - s0) };
                            crate::muse_glimmer_tp4::sum_f16_slices_into_chunk(&srcs, dst_chunk, s0);
                        }
                        self.sync.step_barrier()?;
                        let r_h2d = unsafe {
                            ck(v100_sm70_memcpy_h2d(my_buf, pa.sum_buf.ptr as *const c_void, bytes, st), "par_h2d")
                        };
                        if let Err(e) = r_h2d {
                            self.sync.fail_engine(format!("rank {} {}", rank, e));
                            return Err(e);
                        }
                        return Ok(());
                    }
                }
            }
            if let Err(e) = unsafe { ck(v100_sm70_stream_sync(st), "ar_pre_sync") } {
                self.sync.fail_engine(format!("rank {} {}", rank, e));
                return Err(e);
            }
            { self.ptrs.lock().unwrap_or_else(|e| e.into_inner())[slot][rank] = my_buf as usize; }
            self.sync.step_barrier()?;
            let bytes = n_elems * 2;
            if self.p2p_all_ok {
                let snap = { self.ptrs.lock().unwrap_or_else(|e| e.into_inner())[slot] };
                let r1 = unsafe {
                    ck(v100_sm70_ml5_p2p_allreduce4_f16(
                        snap[0] as *const c_void,
                        snap[1] as *const c_void,
                        snap[2] as *const c_void,
                        snap[3] as *const c_void,
                        peer_tmp,
                        n_elems as i64,
                        st,
                    ), "p2p_ar4")
                };
                if let Err(e) = r1 {
                    self.sync.fail_engine(format!("rank {} {}", rank, e));
                    return Err(e);
                }
                if let Err(e) = unsafe { ck(v100_sm70_stream_sync(st), "p2p_ar4_sync") } {
                    self.sync.fail_engine(format!("rank {} {}", rank, e));
                    return Err(e);
                }
                // 배리어 2: 모든 랭크가 원격 my_buf 읽기를 완료한 뒤에만 자기 my_buf 덮어쓰기 허용
                self.sync.step_barrier()?;
                let r2 = unsafe { ck(v100_sm70_ml5_memcpy_d2d(my_buf, peer_tmp, bytes, st), "p2p_ar4_d2d") };
                if let Err(e) = r2 {
                    self.sync.fail_engine(format!("rank {} {}", rank, e));
                    return Err(e);
                }
                return Ok(());
            }
            if rank == 0 {
                let snap = { self.ptrs.lock().unwrap_or_else(|e| e.into_inner())[slot] };
                for peer in 1..4 {
                    let r1 = unsafe { ck(v100_sm70_ds41_memcpy_peer_async(peer_tmp, self.devs[0], snap[peer] as *const c_void, self.devs[peer], bytes, st), "ar_gather") };
                    if let Err(e) = r1 {
                        self.sync.fail_engine(format!("rank 0 {}", e));
                        return Err(e);
                    }
                    let acc_out = unsafe { (peer_tmp as *mut u8).add(bytes) as *mut c_void };
                    let r2 = unsafe { ck(v100_sm70_ds41_add_f16(my_buf, peer_tmp, acc_out, n_elems as i64, st), "ar_add") };
                    if let Err(e) = r2 {
                        self.sync.fail_engine(format!("rank 0 {}", e));
                        return Err(e);
                    }
                    let r3 = unsafe { ck(v100_sm70_ml5_memcpy_d2d(my_buf, acc_out, bytes, st), "ar_add_copy") };
                    if let Err(e) = r3 {
                        self.sync.fail_engine(format!("rank 0 {}", e));
                        return Err(e);
                    }
                }
                if let Err(e) = unsafe { ck(v100_sm70_stream_sync(st), "ar_r0_sync") } {
                    self.sync.fail_engine(format!("rank 0 {}", e));
                    return Err(e);
                }
            }
            self.sync.step_barrier()?;
            if rank != 0 {
                let r0_ptr = { self.ptrs.lock().unwrap_or_else(|e| e.into_inner())[slot][0] } as *const c_void;
                let r1 = unsafe { ck(v100_sm70_ds41_memcpy_peer_async(my_buf, self.devs[rank], r0_ptr, self.devs[0], bytes, st), "ar_bcast") };
                if let Err(e) = r1 {
                    self.sync.fail_engine(format!("rank {} {}", rank, e));
                    return Err(e);
                }
                if let Err(e) = unsafe { ck(v100_sm70_stream_sync(st), "ar_bcast_sync") } {
                    self.sync.fail_engine(format!("rank {} {}", rank, e));
                    return Err(e);
                }
            }
            self.sync.step_barrier()?;
            Ok(())
        }
    }

    struct WorkerPanicGuard {
        bus: Arc<SharedPeerBus>,
        rank: usize,
        clean_exit: bool,
    }
    impl Drop for WorkerPanicGuard {
        fn drop(&mut self) {
            if !self.clean_exit {
                self.bus.sync.fail_engine(format!("rank {} 워커 비정상 종료/패닉", self.rank));
            }
        }
    }

    /// [P1-2] `RankModel` 뒤에 바인딩되어 LIFO Drop 순서로 `DevBuf` 해제 전에
    /// (1) 비정상 종료 시 실패 전파, (2) 자기 CUDA 스트림 동기화, (3) 4랭크 전원 이탈 합류를 보장한다.
    struct WorkerQuiesceGuard {
        bus: Arc<SharedPeerBus>,
        rank: usize,
        dev_id: i32,
        stream_raw: *mut c_void,
        clean_exit: bool,
    }
    impl Drop for WorkerQuiesceGuard {
        fn drop(&mut self) {
            if !self.clean_exit {
                self.bus.sync.fail_engine(format!("rank {} 워커 비정상 종료/패닉", self.rank));
            }
            unsafe {
                let _ = v100_sm70_set_device(self.dev_id);
                let _ = v100_sm70_stream_sync(self.stream_raw);
            }
            self.bus.mark_and_wait_quiesced();
        }
    }

    enum ArMode<'a> {
        HostSync,
        Ll8b {
            seq_off: &'a mut u32,
            d_base_seq: *const u32,
        },
        P2pGpu {
            base_seq: u32,
            seq_off: &'a mut u32,
            d_base_seq: *const u32,
            send_ptrs: [[usize; 4]; 2],
        },
    }

    #[inline]
    fn backbone_ar_count(layers: &[LayerDev]) -> u32 {
        layers.iter().map(|l| match l {
            LayerDev::Dense(_) | LayerDev::GdpOnly(_) => 1u32,
            LayerDev::GdpMoe(_, _) | LayerDev::DsaMoe(_, _) => 2u32,
        }).sum()
    }

    #[inline]
    fn p2p_send_buf(ar: &ArMode<'_>, sc: &RankScratch, default_buf: *mut c_void) -> *mut c_void {
        match ar {
            ArMode::P2pGpu { base_seq, seq_off, .. } => {
                let bank = (base_seq.wrapping_add(**seq_off) & 1) as usize;
                sc.p2p_send[bank].ptr
            }
            _ => default_buf,
        }
    }

    /// 1-Barrier Ping-Pong 2-Buffer P2P GPU AllReduce (zero D2D copy).
    fn do_allreduce_f16(
        bus: &SharedPeerBus,
        sc: &RankScratch,
        rank: usize,
        slot: usize,
        buf: *mut c_void,
        n_elems: usize,
        st: *mut c_void,
        ar: &mut ArMode<'_>,
    ) -> Result<*const c_void, String> {
        match ar {
            ArMode::HostSync => {
                bus.sync_allreduce_f16(rank, slot, buf, sc.peer_tmp.ptr, n_elems, st)?;
                Ok(buf as *const c_void)
            }
            ArMode::P2pGpu { base_seq, seq_off, d_base_seq, send_ptrs } => {
                let off0 = **seq_off;
                **seq_off = off0.checked_add(1).ok_or_else(|| "P2pGpu seq_off 오버플로".to_string())?;
                let bank = (base_seq.wrapping_add(off0) & 1) as usize;
                let bytes = n_elems * 2;
                if bytes > sc.p2p_send[bank].bytes || bytes > sc.peer_tmp.bytes {
                    return Err(format!("P2pGpu 버퍼 초과: bytes={} send={} tmp={}", bytes, sc.p2p_send[bank].bytes, sc.peer_tmp.bytes));
                }
                let snap = send_ptrs[bank];
                unsafe {
                    ck(v100_sm70_mg_p2p_sys_barrier(
                        sc.d_p2p_bar.ptr as *mut u32,
                        sc.d_p2p_bar_ptrs.ptr as *const *mut u32,
                        sc.d_p2p_timeout.ptr as *mut u32,
                        *d_base_seq,
                        off0,
                        rank as i32,
                        4,
                        st,
                    ), "p2p_bar_pre")?;
                    ck(v100_sm70_ml5_p2p_allreduce4_f16(
                        snap[0] as *const c_void,
                        snap[1] as *const c_void,
                        snap[2] as *const c_void,
                        snap[3] as *const c_void,
                        sc.peer_tmp.ptr,
                        n_elems as i64,
                        st,
                    ), "p2p_gpu_ar4")?;
                }
                Ok(sc.peer_tmp.ptr as *const c_void)
            }
            ArMode::Ll8b { seq_off, d_base_seq } => {
                if n_elems > LL8B_MAX_ELEMS || (n_elems & 7) != 0 {
                    return Err(format!("LL8B AllReduce 크기 범위 초과: n_elems={}", n_elems));
                }
                let off = **seq_off;
                **seq_off = off.checked_add(1).ok_or_else(|| "LL8B seq_off 오버플로".to_string())?;
                unsafe {
                    ck(
                        v100_sm70_ds41_nvlink_ll8b_ptx_allreduce_v2_dynseq_f16(
                            buf,
                            sc.d_ll8b_inbox.ptr as *mut u64,
                            sc.d_ll8b_peer_ptrs.ptr as *const *mut u64,
                            sc.d_ll8b_timeouts.ptr as *mut u32,
                            *d_base_seq,
                            off,
                            n_elems as i32,
                            LL8B_MAX_H2_STRIDE as i32,
                            rank as i32,
                            4,
                            st,
                        ),
                        "ll8b_ar",
                    )?;
                }
                Ok(buf as *const c_void)
            }
        }
    }

    fn do_ll8b_argmax4(
        rm: &RankModel,
        local_ids: *const i32,
        local_vals: *const f32,
        out_global_ids: *mut i32,
        n_rows: i32,
        st: *mut c_void,
        ar: &mut ArMode<'_>,
    ) -> Result<(), String> {
        match ar {
            ArMode::Ll8b { seq_off, d_base_seq } => {
                let off = **seq_off;
                **seq_off = off.checked_add(1).ok_or_else(|| "LL8B argmax seq_off 오버플로".to_string())?;
                let sc = &rm.sc;
                unsafe {
                    ck(
                        v100_sm70_ml5_ll8b_argmax4_f32(
                            local_ids,
                            local_vals,
                            out_global_ids,
                            sc.d_ll8b_inbox.ptr as *mut u64,
                            sc.d_ll8b_peer_ptrs.ptr as *const *mut u64,
                            sc.d_ll8b_timeouts.ptr as *mut u32,
                            *d_base_seq,
                            off,
                            n_rows,
                            rm.vocab_start as i32,
                            NEMOCHONK_EOS_ID,
                            LL8B_MAX_H2_STRIDE as i32,
                            rm.rank as i32,
                            4,
                            st,
                        ),
                        "ll8b_argmax4",
                    )
                }
            }
            ArMode::HostSync | ArMode::P2pGpu { .. } => Err("do_ll8b_argmax4는 Ll8b 모드 전용입니다".to_string()),
        }
    }

    /// 4랭크 락스텝으로 다음 LL8B 시퀀스 시작 번호를 확보하고 `sc.d_ll8b_base_seq`에 기록한다.
    /// 랩어라운드 임계 도달 시에만 전 랭크 배리어 후 인박스를 0 초기화하고 1로 리셋한다.
    fn prepare_ll8b_base_seq(rm: &RankModel, bus: &SharedPeerBus, ar_count: u32) -> Result<u32, String> {
        let st = rm.stream.raw;
        let mut base = rm.ll8b_seq.get();
        if base == 0 || base > u32::MAX - ar_count.saturating_add(1024) {
            bus.sync.step_barrier()?;
            unsafe {
                ck(v100_sm70_set_device(rm.dev_id), "ll8b_wrap_dev")?;
                ck(v100_sm70_stream_sync(st), "ll8b_wrap_pre_sync")?;
            }
            rm.sc.d_ll8b_inbox.zero(st)?;
            unsafe { ck(v100_sm70_stream_sync(st), "ll8b_wrap_post_sync")?; }
            bus.sync.step_barrier()?;
            base = 1u32;
        }
        rm.ll8b_seq.set(base + ar_count);
        unsafe {
            ck(
                v100_sm70_memcpy_h2d(
                    rm.sc.d_ll8b_base_seq.ptr,
                    &base as *const u32 as *const c_void,
                    4,
                    st,
                ),
                "ll8b_seq_h2d",
            )?;
        }
        Ok(base)
    }

    fn prepare_p2p_base_seq(rm: &RankModel, bus: &SharedPeerBus, bar_count: u32) -> Result<u32, String> {
        let st = rm.stream.raw;
        let mut base = rm.p2p_bar_seq.get();
        if base == 0 || base > u32::MAX - bar_count.saturating_add(1024) {
            bus.sync.step_barrier()?;
            unsafe {
                ck(v100_sm70_set_device(rm.dev_id), "p2p_wrap_dev")?;
                ck(v100_sm70_stream_sync(st), "p2p_wrap_pre_sync")?;
            }
            rm.sc.d_p2p_bar.zero(st)?;
            unsafe { ck(v100_sm70_stream_sync(st), "p2p_wrap_post_sync")?; }
            bus.sync.step_barrier()?;
            base = 1u32;
        }
        rm.p2p_bar_seq.set(base + bar_count);
        unsafe {
            ck(v100_sm70_memcpy_h2d(rm.sc.d_p2p_base_seq.ptr, &base as *const u32 as *const c_void, 4, st), "p2p_seq_h2d")?;
        }
        Ok(base)
    }

    /// 4랭크 합의로 그래프 슬롯을 1회 캡처·인스턴스화하고 캐시 핸들 `(exec, ar_count)`를 반환한다.
    fn ensure_graph_slot<F>(
        slot_idx: usize,
        rm: &RankModel,
        bus: &SharedPeerBus,
        capture_fn: F,
    ) -> Result<Option<(*mut c_void, u32)>, String>
    where
        F: FnOnce(&mut u32) -> Result<(), String>,
    {
        {
            let g = rm.graphs.borrow();
            let sl = g.slots[slot_idx];
            if !sl.exec.is_null() {
                return Ok(Some((sl.exec, sl.ar_count)));
            }
            if sl.failed {
                return Ok(None);
            }
        }
        if rm.rank == 0 {
            *bus.graph_ok_mask.lock().unwrap_or_else(|e| e.into_inner()) = 0u32;
        }
        bus.sync.step_barrier()?;
        let st = rm.stream.raw;
        unsafe {
            ck(v100_sm70_set_device(rm.dev_id), "graph_cap_set_dev")?;
            ck(v100_sm70_stream_sync(st), "graph_cap_pre_sync")?;
        }
        struct GraphExecGuard {
            dev_id: i32,
            exec: *mut c_void,
        }
        impl Drop for GraphExecGuard {
            fn drop(&mut self) {
                if !self.exec.is_null() {
                    unsafe {
                        let _ = v100_sm70_set_device(self.dev_id);
                        let _ = v100_sm70_q4_graph_destroy(self.exec);
                    }
                }
            }
        }
        let mut exec_guard = GraphExecGuard { dev_id: rm.dev_id, exec: std::ptr::null_mut() };
        let mut ar_count: u32 = 0;
        let mut ok_local = false;
        let mut cap_err_detail: Option<String> = None;
        let begin_rc = unsafe { v100_sm70_q4_graph_begin_capture(st) };
        if begin_rc == 0 {
            let body_res = capture_fn(&mut ar_count);
            let mut raw_exec: *mut c_void = std::ptr::null_mut();
            let end_rc = unsafe { v100_sm70_q4_graph_end_instantiate(st, &mut raw_exec) };
            exec_guard.exec = raw_exec;
            if body_res.is_ok() && end_rc == 0 && !exec_guard.exec.is_null() && ar_count > 0 {
                ok_local = true;
            } else {
                cap_err_detail = Some(format!("body={:?}, end_rc={}, ar_count={}", body_res.err(), end_rc, ar_count));
                if !exec_guard.exec.is_null() {
                    unsafe { let _ = v100_sm70_q4_graph_destroy(exec_guard.exec); }
                    exec_guard.exec = std::ptr::null_mut();
                }
            }
        } else {
            cap_err_detail = Some(format!("begin_rc={}", begin_rc));
        }
        if ok_local {
            *bus.graph_ok_mask.lock().unwrap_or_else(|e| e.into_inner()) |= 1u32 << rm.rank;
        }
        bus.sync.step_barrier()?;
        let mask = *bus.graph_ok_mask.lock().unwrap_or_else(|e| e.into_inner());
        // 2차 배리어: 4랭크 전원 cudaGraphInstantiate 완료 후 동시 첫 런치 보장 (LL8B 타임아웃 방지)
        bus.sync.step_barrier()?;
        if mask == 0xFu32 && !exec_guard.exec.is_null() {
            let exec = exec_guard.exec;
            exec_guard.exec = std::ptr::null_mut();
            let mut g = rm.graphs.borrow_mut();
            g.slots[slot_idx] = GraphSlot { exec, ar_count, failed: false };
            if rm.rank == 0 {
                eprintln!("[NemoChonk Graph] slot={} 캡처 완료 (ar_count={})", slot_idx, ar_count);
            }
            Ok(Some((exec, ar_count)))
        } else {
            drop(exec_guard);
            // 치명적 디바이스 오류(illegal address 등)가 남아 있으면 eager 폴백 대신 즉시 에러 승격
            unsafe {
                ck(v100_sm70_set_device(rm.dev_id), "graph_fb_set_dev")?;
                ck(v100_sm70_stream_sync(st), "graph_fb_health_sync")?;
            }
            rm.graphs.borrow_mut().slots[slot_idx].failed = true;
            if rm.rank == 0 || cap_err_detail.is_some() {
                eprintln!(
                    "[NemoChonk Graph] rank={} slot={} 캡처 실패(mask=0x{:x}, detail={:?}), eager 폴백",
                    rm.rank, slot_idx, mask, cap_err_detail
                );
            }
            Ok(None)
        }
    }

    fn run_gdp_block(
        g: &GdpAttnDev,
        sc: &RankScratch,
        bus: &SharedPeerBus,
        rank: usize,
        slot: usize,
        m: i32,
        eps: f32,
        save_hist: bool,
        st: *mut c_void,
        ar: &mut ArMode<'_>,
    ) -> Result<*const c_void, String> {
        let q_st_ptr = unsafe { (g.q_conv_st.ptr as *mut u8).add(slot * 768 * 3 * 2) as *mut c_void };
        let k_st_ptr = unsafe { (g.k_conv_st.ptr as *mut u8).add(slot * 2304 * 3 * 2) as *mut c_void };
        let v_st_ptr = unsafe { (g.v_conv_st.ptr as *mut u8).add(slot * 1152 * 3 * 2) as *mut c_void };
        let g_st_ptr = unsafe { (g.gdp_state.ptr as *mut u8).add(slot * 6 * 64 * 128 * 4) as *mut f32 };
        if save_hist && (m <= 0 || (m as usize) > MAX_MTP_VERIFY) {
            return Err(format!("GDP 히스토리 검증 배치 범위 초과: m={}", m));
        }
        let q_scale = 1.0f32 / (128.0f32).sqrt();
        unsafe {
            // Phase 3: 6개 투영 [m, 4632] + 단일 융합 Conv3(+Split) + 48-블록 1-워프 GDP Rank-3
            g.w_all.forward_f16(sc.x_att.ptr, sc.gdp_proj.ptr, m, st, "gdp_wall")?;
            let (b_out, d_out, g_out, b_ptr, d_ptr, gate_ptr): (*mut c_void, *mut c_void, *mut c_void, *const c_void, *const c_void, *const c_void) = if m == 1 {
                let base = sc.gdp_proj.ptr as *const u8;
                (
                    std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                    base.add(4224 * 2) as *const c_void,
                    base.add(4242 * 2) as *const c_void,
                    base.add(4248 * 2) as *const c_void,
                )
            } else {
                (
                    sc.beta_raw.ptr, sc.decay_raw.ptr, sc.gate_raw.ptr,
                    sc.beta_raw.ptr, sc.decay_raw.ptr, sc.gate_raw.ptr,
                )
            };
            if save_hist {
                let qh = g.q_conv_hist.as_ref().ok_or_else(|| "q_conv_hist 미할당".to_string())?;
                let kh = g.k_conv_hist.as_ref().ok_or_else(|| "k_conv_hist 미할당".to_string())?;
                let vh = g.v_conv_hist.as_ref().ok_or_else(|| "v_conv_hist 미할당".to_string())?;
                let sh = g.gdp_state_hist.as_ref().ok_or_else(|| "gdp_state_hist 미할당".to_string())?;
                ck(v100_sm70_ml5_gdp_conv3_silu_hist_f16(
                    sc.gdp_proj.ptr,
                    g.q_conv_w.ptr, q_st_ptr, sc.q_conv.ptr, qh.ptr,
                    g.k_conv_w.ptr, k_st_ptr, sc.k_conv.ptr, kh.ptr,
                    g.v_conv_w.ptr, v_st_ptr, sc.v_conv.ptr, vh.ptr,
                    b_out, d_out, g_out, m, 6, st,
                ), "gdp_conv3_h")?;
                ck(v100_sm70_ml5_gdp_rank3_hist_f16(
                    sc.q_conv.ptr, sc.k_conv.ptr, sc.v_conv.ptr,
                    b_ptr, d_ptr, g.a_log.ptr, g.dt_bias.ptr,
                    g_st_ptr, sc.gdp_o.ptr, sh.as_f32_mut(),
                    m, 6, q_scale, 1e-6f32, st,
                ), "gdp_rank3_h")?;
            } else {
                ck(v100_sm70_ml5_gdp_conv3_silu_f16(
                    sc.gdp_proj.ptr,
                    g.q_conv_w.ptr, q_st_ptr, sc.q_conv.ptr,
                    g.k_conv_w.ptr, k_st_ptr, sc.k_conv.ptr,
                    g.v_conv_w.ptr, v_st_ptr, sc.v_conv.ptr,
                    b_out, d_out, g_out, m, 6, st,
                ), "gdp_conv3")?;
                ck(v100_sm70_ml5_gdp_rank3_f16(
                    sc.q_conv.ptr, sc.k_conv.ptr, sc.v_conv.ptr,
                    b_ptr, d_ptr, g.a_log.ptr, g.dt_bias.ptr,
                    g_st_ptr, sc.gdp_o.ptr, m, 6, q_scale, 1e-6f32, st,
                ), "gdp_rank3")?;
            }
            let wo_dst = p2p_send_buf(ar, sc, sc.u_att.ptr);
            ck(v100_sm70_ml5_gdp_rmsnorm_gated64_f16(sc.gdp_o.ptr, gate_ptr, g.o_norm.ptr, sc.gdp_og.ptr, m, 6, eps, st), "gdp_onorm")?;
            g.wo.forward_f16(sc.gdp_og.ptr, wo_dst, m, st, "gdp_wo")?;
        }
        let wo_dst = p2p_send_buf(ar, sc, sc.u_att.ptr);
        do_allreduce_f16(bus, sc, rank, 0, wo_dst, (m as usize) * 3072, st, ar)
    }

    fn run_dsa_core(
        d: &DsaCoreDev,
        sc: &RankScratch,
        bus: &SharedPeerBus,
        rank: usize,
        slot: usize,
        m: i32,
        pos_start: i32,
        d_pos_opt: Option<*const i32>,
        max_seq: i32,
        st: *mut c_void,
        ar: &mut ArMode<'_>,
    ) -> Result<*const c_void, String> {
        if m <= 0 || max_seq <= 0 || (d_pos_opt.is_none() && pos_start < 0) {
            return Err(format!("DSA 잘못된 인자: m={} pos_start={} max_seq={}", m, pos_start, max_seq));
        }
        let m_u = m as usize;
        let max_u = max_seq as usize;
        let sm_scale = 1.0f32 / (256.0f32).sqrt();
        let want_idx = max_u > DSA_TOPK;
        let idx_d = if want_idx { DSA_IDX_DIM as i32 } else { 0 };
        let n_proj = 1024 + 256 + 256 + idx_d;
        unsafe {
            let k_cache_slot = (d.k_cache.ptr as *mut u8).add(slot * max_u * 256 * 2) as *mut c_void;
            let v_cache_slot = (d.v_cache.ptr as *mut u8).add(slot * max_u * 256 * 2) as *mut c_void;
            let ik_fp4_slot = d.ik_fp4.as_u8_mut().add(slot * max_u * (DSA_IDX_DIM / 2));
            let ik_sc_slot = d.ik_sc.as_u8_mut().add(slot * max_u * (DSA_IDX_DIM / 32));
            d.w_qkv_idx.forward_f16_rows(sc.x_att.ptr, sc.dsa_qkv.ptr, m, 0, n_proj, std::ptr::null_mut(), 0, st, "dsa_qkv_idx")?;
            let (q_ptr, k_ptr, v_ptr, idx_k_ptr): (*const c_void, *const c_void, *const c_void, *const c_void) = if m == 1 {
                let base = sc.dsa_qkv.ptr as *const u8;
                (
                    base as *const c_void,
                    base.add(1024 * 2) as *const c_void,
                    base.add(1280 * 2) as *const c_void,
                    base.add(1536 * 2) as *const c_void,
                )
            } else {
                let idx_out = if want_idx { sc.idx_k_raw.ptr } else { std::ptr::null_mut() };
                ck(v100_sm70_ml5_dsa_split_qkv_f16(
                    sc.dsa_qkv.ptr, sc.dsa_q.ptr, sc.dsa_k.ptr, sc.dsa_v.ptr, idx_out,
                    m, 1024, 256, 256, idx_d, st,
                ), "dsa_split_qkv")?;
                (sc.dsa_q.ptr, sc.dsa_k.ptr, sc.dsa_v.ptr, sc.idx_k_raw.ptr)
            };

            if let Some(d_pos) = d_pos_opt {
                // CUDA Graph 캡처 경로: total_kv <= DSA_TOPK(2048) 밀집 NoPE MQA + dynpos 인덱서 키 패킹
                if want_idx {
                    ck(v100_sm70_ml5_layernorm_f16(idx_k_ptr, d.idx_k_ln_w.ptr, d.idx_k_ln_b.ptr, sc.idx_k.ptr, m, DSA_IDX_DIM as i32, 1e-6f32, st), "dsa_idx_knorm")?;
                    ck(v100_sm70_ds41_fp4_pack_e8m0_dynpos_f16(
                        sc.idx_k.ptr, ik_fp4_slot, ik_sc_slot,
                        d_pos, m, DSA_IDX_DIM as i32, max_seq, st,
                    ), "dsa_idx_pack_dp")?;
                }
                ck(v100_sm70_ml5_mqa_nope_dynpos_f16(
                    q_ptr, k_ptr, v_ptr,
                    k_cache_slot, v_cache_slot, sc.dsa_o.ptr,
                    m, d_pos, max_seq, 4, 256, sm_scale, st,
                ), "dsa_mqa_dense_dp")?;
            } else {
                let pos_u = pos_start as usize;
                let total_kv = pos_u
                    .checked_add(m_u)
                    .ok_or_else(|| "DSA pos_start + m 오버플로".to_string())?;
                if total_kv > max_u {
                    return Err(format!("DSA 시퀀스 한도 초과: pos_start={} + m={} > max_seq={}", pos_u, m_u, max_u));
                }
                if want_idx {
                    ck(v100_sm70_ml5_layernorm_f16(idx_k_ptr, d.idx_k_ln_w.ptr, d.idx_k_ln_b.ptr, sc.idx_k.ptr, m, DSA_IDX_DIM as i32, 1e-6f32, st), "dsa_idx_knorm")?;
                    let dst_fp4 = ik_fp4_slot.add(pos_u * (DSA_IDX_DIM / 2));
                    let dst_sc = ik_sc_slot.add(pos_u * (DSA_IDX_DIM / 32));
                    ck(v100_sm70_ds41_fp4_pack_e8m0_f16(sc.idx_k.ptr, dst_fp4, dst_sc, m, DSA_IDX_DIM as i32, st), "dsa_idx_pack")?;
                }
                if total_kv <= DSA_TOPK {
                    ck(v100_sm70_ml5_mqa_nope_f16(
                        q_ptr, k_ptr, v_ptr,
                        k_cache_slot, v_cache_slot, sc.dsa_o.ptr,
                        m, pos_start, max_seq, 4, 256, sm_scale, st,
                    ), "dsa_mqa_dense")?;
                } else {
                    ck(v100_sm70_ml5_layernorm_f16(sc.x_att.ptr, d.idx_q_in_w.ptr, d.idx_q_in_b.ptr, sc.idx_qin.ptr, m, 3072, 1e-6f32, st), "dsa_idx_qin")?;
                    d.idx_wq_b.forward_f16(sc.idx_qin.ptr, sc.idx_q.ptr, m, st, "dsa_idx_wqb")?;
                    ck(v100_sm70_ds41_f16_gemv_f32out(sc.x_att.ptr, d.idx_weights_proj.ptr, sc.idx_w.as_f32_mut(), m, DSA_IDX_HEADS as i32, 3072, DSA_IDX_W_SCALE, st), "dsa_idx_wproj")?;

                    if m_u > MAX_PREFILL_CHUNK {
                        return Err(format!("DSA m={} > MAX_PREFILL_CHUNK={}", m_u, MAX_PREFILL_CHUNK));
                    }
                    if nemochonk_dsa_cpu_topk_from_env() {
                        let batch_cap = sc.idx_score_batch.max(1);
                        let mut host_scores = sc.idx_host_scores.borrow_mut();
                        let mut host_sel = sc.idx_host_sel.borrow_mut();
                        let need_sel = m_u * DSA_TOPK;
                        if host_sel.len() < need_sel {
                            host_sel.resize(need_sel, -1);
                        }
                        let mut sub_off = 0usize;
                        while sub_off < m_u {
                            let sub_m = (m_u - sub_off).min(batch_cap);
                            let sub_kv = (pos_u + sub_off + sub_m).min(max_u);
                            let n_sc = sub_m * sub_kv;
                            if host_scores.len() < n_sc {
                                host_scores.resize(n_sc, 0.0);
                            }
                            let iq_ptr = (sc.idx_q.ptr as *const u8).add(sub_off * DSA_IDX_HEADS * DSA_IDX_DIM * 2) as *const c_void;
                            let iw_ptr = sc.idx_w.as_f32().add(sub_off * DSA_IDX_HEADS);
                            if sub_m >= 2 {
                                ck(v100_sm70_ml5_dsa_indexer_score_prefill_tile_f16(
                                    iq_ptr, iw_ptr, ik_fp4_slot as *const u8, ik_sc_slot as *const u8,
                                    sc.idx_scores.as_f32_mut(), sub_m as i32,
                                    DSA_IDX_HEADS as i32, DSA_IDX_DIM as i32, 0, sub_kv as i32, st,
                                ), "dsa_idx_score_tile")?;
                            } else {
                                ck(v100_sm70_ds41_csa2_indexer_score_f16(
                                    iq_ptr, iw_ptr, ik_fp4_slot as *const u8, ik_sc_slot as *const u8,
                                    sc.idx_scores.as_f32_mut(), sub_m as i32,
                                    DSA_IDX_HEADS as i32, DSA_IDX_DIM as i32, 0, sub_kv as i32, st,
                                ), "dsa_idx_score")?;
                            }
                            ck(v100_sm70_memcpy_d2h(host_scores.as_mut_ptr() as *mut c_void, sc.idx_scores.ptr, n_sc * 4, st), "dsa_idx_d2h")?;
                            ck(v100_sm70_stream_sync(st), "dsa_idx_sync")?;
                            select_dsa_topk_causal(
                                &host_scores[..n_sc],
                                sub_kv,
                                pos_u + sub_off,
                                sub_m,
                                max_u,
                                DSA_TOPK,
                                &mut host_sel[sub_off * DSA_TOPK..(sub_off + sub_m) * DSA_TOPK],
                            );
                            sub_off += sub_m;
                        }
                        ck(v100_sm70_memcpy_h2d(sc.idx_sel.ptr, host_sel.as_ptr() as *const c_void, need_sel * 4, st), "dsa_sel_h2d")?;
                    } else {
                        let max_sub_kv = (pos_u + m_u).min(max_u).max(1);
                        let dyn_cap = (sc.idx_scores_elems / max_sub_kv).clamp(1, m_u);
                        let mut sub_off = 0usize;
                        while sub_off < m_u {
                            let sub_m = (m_u - sub_off).min(dyn_cap);
                            let sub_kv = (pos_u + sub_off + sub_m).min(max_u);
                            let iq_ptr = (sc.idx_q.ptr as *const u8).add(sub_off * DSA_IDX_HEADS * DSA_IDX_DIM * 2) as *const c_void;
                            let iw_ptr = sc.idx_w.as_f32().add(sub_off * DSA_IDX_HEADS);
                            let sel_ptr = sc.idx_sel.as_i32_mut().add(sub_off * DSA_TOPK);
                            if sub_m >= 2 {
                                ck(v100_sm70_ml5_dsa_indexer_score_prefill_tile_f16(
                                    iq_ptr, iw_ptr, ik_fp4_slot as *const u8, ik_sc_slot as *const u8,
                                    sc.idx_scores.as_f32_mut(), sub_m as i32,
                                    DSA_IDX_HEADS as i32, DSA_IDX_DIM as i32, 0, sub_kv as i32, st,
                                ), "dsa_idx_score_tile")?;
                            } else {
                                ck(v100_sm70_ds41_csa2_indexer_score_f16(
                                    iq_ptr, iw_ptr, ik_fp4_slot as *const u8, ik_sc_slot as *const u8,
                                    sc.idx_scores.as_f32_mut(), sub_m as i32,
                                    DSA_IDX_HEADS as i32, DSA_IDX_DIM as i32, 0, sub_kv as i32, st,
                                ), "dsa_idx_score")?;
                            }
                            ck(v100_sm70_ml5_dsa_topk_causal_f32(
                                sc.idx_scores.as_f32(), sel_ptr,
                                sub_m as i32, sub_kv as i32, (pos_u + sub_off) as i32,
                                max_seq, DSA_TOPK as i32, st,
                            ), "dsa_idx_topk_gpu")?;
                            sub_off += sub_m;
                        }
                    }
                    ck(v100_sm70_ml5_mqa_nope_sparse_ws_f16(
                        q_ptr, k_ptr, v_ptr,
                        k_cache_slot, v_cache_slot, sc.idx_sel.as_i32(), sc.dsa_o.ptr,
                        m, pos_start, max_seq, DSA_TOPK as i32, 4, 256, sm_scale,
                        sc.idx_scores.as_f32_mut(), sc.idx_scores_elems * 4, st,
                    ), "dsa_mqa_sparse")?;
                }
            }
            let wo_dst = p2p_send_buf(ar, sc, sc.u_att.ptr);
            d.wo.forward_f16(sc.dsa_o.ptr, wo_dst, m, st, "dsa_wo")?;
        }
        let wo_dst = p2p_send_buf(ar, sc, sc.u_att.ptr);
        do_allreduce_f16(bus, sc, rank, 0, wo_dst, m_u * 3072, st, ar)
    }

    fn run_latent_moe_core_impl(
        mc: &LatentMoeCoreDev,
        sc: &RankScratch,
        bus: &SharedPeerBus,
        rank: usize,
        m: i32,
        cfg: &NemoChonkConfig,
        emit_sum: bool,
        st: *mut c_void,
        ar: &mut ArMode<'_>,
    ) -> Result<*const c_void, String> {
        let e_start = (rank * 128) as i32;
        let m_u = m as usize;
        let coalesce = m_u <= MAX_PREFILL_CHUNK && (
            (matches!(ar, ArMode::Ll8b { .. }) && m_u <= MAX_MTP_VERIFY)
            || matches!(ar, ArMode::P2pGpu { .. })
            || (matches!(ar, ArMode::HostSync) && bus.pinned_ar.is_some())
        );
        if coalesce {
            // Coalesced AllReduce: Routed [0..m*768] + Shared [m*768..m*3840] (saves 28 AR barriers/step)
            let pack_send = p2p_send_buf(ar, sc, sc.moe_ar_pack.ptr);
            let routed_dst = pack_send;
            let shared_dst = unsafe { (pack_send as *mut u8).add(m_u * 768 * 2) as *mut c_void };
            unsafe {
                if m <= 4 {
                    ck(v100_sm70_ml5_moe_gate_down_gemv_f16(
                        sc.x_sc.ptr, mc.w_gate_down.ptr, sc.router_logits.as_f32_mut(), sc.h_lat.ptr,
                        m, 512, 768, 3072, st,
                    ), "moe_gate_down")?;
                    ck(v100_sm70_ml5_sigmoid_bias_topk_f32(
                        sc.router_logits.as_f32(), mc.router_bias.as_f32(),
                        sc.topk_ids.as_i32_mut(), sc.topk_wts.as_f32_mut(),
                        m, 512, 10, cfg.routed_scale, st,
                    ), "moe_topk")?;
                } else {
                    let down_w = (mc.w_gate_down.ptr as *const u8).add(512 * 3072 * 2) as *const c_void;
                    ml5_linear_f32out(sc.x_sc.ptr, mc.w_gate_down.ptr, sc.router_logits.as_f32_mut(), m, 512, 3072, st, "moe_gate")?;
                    ck(v100_sm70_ml5_sigmoid_bias_topk_f32(
                        sc.router_logits.as_f32(), mc.router_bias.as_f32(),
                        sc.topk_ids.as_i32_mut(), sc.topk_wts.as_f32_mut(),
                        m, 512, 10, cfg.routed_scale, st,
                    ), "moe_topk")?;
                    ml5_linear_f16(sc.x_sc.ptr, down_w, sc.h_lat.ptr, m, 768, 3072, st, "moe_down")?;
                }
                ck(v100_sm70_ml5_mxfp4_latent_moe_ws_f16(
                    sc.h_lat.ptr, mc.exp_w1.as_u8(), mc.exp_sc1.as_u8(), mc.exp_w2.as_u8(), mc.exp_sc2.as_u8(),
                    sc.topk_ids.as_i32_mut(), sc.topk_wts.as_f32(), sc.moe_mid.ptr, routed_dst,
                    m, 10, e_start, 128, 768, 4096, cfg.clamped_relu2_scale,
                    sc.moe_ws.ptr, sc.moe_ws.bytes, st,
                ), "moe_mxfp4")?;
                if let Some(w_ptr) = mc.shared_w1.fp16_ptr().filter(|_| m <= 4) {
                    ck(v100_sm70_ml5_f16_gemv_crelu2_f16(
                        sc.x_ffn.ptr, w_ptr, sc.dense_act.ptr, m, 1024, 3072, cfg.clamped_relu2_scale, st,
                    ), "sh_w1_act")?;
                } else {
                    mc.shared_w1.forward_f16(sc.x_ffn.ptr, sc.dense_h.ptr, m, st, "sh_w1")?;
                    ck(v100_sm70_ml5_clamped_relu2_f16(sc.dense_h.ptr, sc.dense_act.ptr, (m as i64) * 1024, cfg.clamped_relu2_scale, st), "sh_act")?;
                }
                mc.shared_w2.forward_f16(sc.dense_act.ptr, shared_dst, m, st, "sh_w2")?;
            }
            let pack_red = do_allreduce_f16(bus, sc, rank, 2, pack_send, m_u * 3840, st, ar)?;
            let routed_red = pack_red;
            let shared_red = unsafe { (pack_red as *const u8).add(m_u * 768 * 2) as *const c_void };
            unsafe {
                ck(v100_sm70_ds41_rmsnorm_f16(routed_red, mc.routed_norm.ptr, sc.moe_lat_norm.ptr, m, 768, cfg.norm_eps, st), "moe_rnorm")?;
                mc.up_proj.forward_f16(sc.moe_lat_norm.ptr, sc.routed_out.ptr, m, st, "moe_up")?;
            }
            if emit_sum {
                unsafe {
                    ck(v100_sm70_ds41_add_f16(sc.routed_out.ptr, shared_red, sc.u_ffn.ptr, (m as i64) * 3072, st), "moe_add_sh")?;
                }
            }
            return Ok(shared_red);
        }
        unsafe {
            if m <= 4 {
                ck(v100_sm70_ml5_moe_gate_down_gemv_f16(
                    sc.x_sc.ptr, mc.w_gate_down.ptr, sc.router_logits.as_f32_mut(), sc.h_lat.ptr,
                    m, 512, 768, 3072, st,
                ), "moe_gate_down")?;
                ck(v100_sm70_ml5_sigmoid_bias_topk_f32(
                    sc.router_logits.as_f32(), mc.router_bias.as_f32(),
                    sc.topk_ids.as_i32_mut(), sc.topk_wts.as_f32_mut(),
                    m, 512, 10, cfg.routed_scale, st,
                ), "moe_topk")?;
            } else {
                let down_w = (mc.w_gate_down.ptr as *const u8).add(512 * 3072 * 2) as *const c_void;
                ml5_linear_f32out(sc.x_sc.ptr, mc.w_gate_down.ptr, sc.router_logits.as_f32_mut(), m, 512, 3072, st, "moe_gate")?;
                ck(v100_sm70_ml5_sigmoid_bias_topk_f32(
                    sc.router_logits.as_f32(), mc.router_bias.as_f32(),
                    sc.topk_ids.as_i32_mut(), sc.topk_wts.as_f32_mut(),
                    m, 512, 10, cfg.routed_scale, st,
                ), "moe_topk")?;
                ml5_linear_f16(sc.x_sc.ptr, down_w, sc.h_lat.ptr, m, 768, 3072, st, "moe_down")?;
            }
            let lat_send = p2p_send_buf(ar, sc, sc.moe_lat_out.ptr);
            ck(v100_sm70_ml5_mxfp4_latent_moe_ws_f16(
                sc.h_lat.ptr, mc.exp_w1.as_u8(), mc.exp_sc1.as_u8(), mc.exp_w2.as_u8(), mc.exp_sc2.as_u8(),
                sc.topk_ids.as_i32_mut(), sc.topk_wts.as_f32(), sc.moe_mid.ptr, lat_send,
                m, 10, e_start, 128, 768, 4096, cfg.clamped_relu2_scale,
                sc.moe_ws.ptr, sc.moe_ws.bytes, st,
            ), "moe_mxfp4")?;
        }
        let lat_send = p2p_send_buf(ar, sc, sc.moe_lat_out.ptr);
        let lat_red = do_allreduce_f16(bus, sc, rank, 1, lat_send, m_u * 768, st, ar)?;
        let sh_send = p2p_send_buf(ar, sc, sc.shared_out.ptr);
        unsafe {
            ck(v100_sm70_ds41_rmsnorm_f16(lat_red, mc.routed_norm.ptr, sc.moe_lat_norm.ptr, m, 768, cfg.norm_eps, st), "moe_rnorm")?;
            mc.up_proj.forward_f16(sc.moe_lat_norm.ptr, sc.routed_out.ptr, m, st, "moe_up")?;
            if let Some(w_ptr) = mc.shared_w1.fp16_ptr().filter(|_| m <= 4) {
                ck(v100_sm70_ml5_f16_gemv_crelu2_f16(
                    sc.x_ffn.ptr, w_ptr, sc.dense_act.ptr, m, 1024, 3072, cfg.clamped_relu2_scale, st,
                ), "sh_w1_act")?;
            } else {
                mc.shared_w1.forward_f16(sc.x_ffn.ptr, sc.dense_h.ptr, m, st, "sh_w1")?;
                ck(v100_sm70_ml5_clamped_relu2_f16(sc.dense_h.ptr, sc.dense_act.ptr, (m as i64) * 1024, cfg.clamped_relu2_scale, st), "sh_act")?;
            }
            mc.shared_w2.forward_f16(sc.dense_act.ptr, sh_send, m, st, "sh_w2")?;
        }
        let sh_red = do_allreduce_f16(bus, sc, rank, 3, sh_send, m_u * 3072, st, ar)?;
        if emit_sum {
            unsafe {
                ck(v100_sm70_ds41_add_f16(sc.routed_out.ptr, sh_red, sc.u_ffn.ptr, (m as i64) * 3072, st), "moe_add_sh")?;
            }
        }
        Ok(sh_red)
    }

    fn run_latent_moe_core(
        mc: &LatentMoeCoreDev,
        sc: &RankScratch,
        bus: &SharedPeerBus,
        rank: usize,
        m: i32,
        cfg: &NemoChonkConfig,
        st: *mut c_void,
        ar: &mut ArMode<'_>,
    ) -> Result<(), String> {
        let _ = run_latent_moe_core_impl(mc, sc, bus, rank, m, cfg, true, st, ar)?;
        Ok(())
    }

    fn run_latent_moe_block(
        lm: &LatentMoeDev,
        sc: &RankScratch,
        bus: &SharedPeerBus,
        rank: usize,
        m: i32,
        cfg: &NemoChonkConfig,
        st: *mut c_void,
        ar: &mut ArMode<'_>,
    ) -> Result<(), String> {
        let shared_ptr = run_latent_moe_core_impl(&lm.core, sc, bus, rank, m, cfg, false, st, ar)?;
        unsafe {
            ck(v100_sm70_ml5_wide_add2_write_f16(
                sc.x_state_f32.as_f32_mut(), sc.routed_out.ptr, shared_ptr,
                lm.ffn_conn.write_logit.as_f32(), lm.ffn_conn.ret_logit.as_f32(),
                cfg.max_forget, m, 3072, st,
            ), "moe_add2_write")?;
        }
        Ok(())
    }

    /// Phase 3: MTP KV 캐시(k_cache/v_cache + 선택적 ik_fp4/sc)만 0-AllReduce로 정합 갱신한다.
    /// 프리필 및 검증 수락 재동기화 시 불필요한 Attention Q/MQA/Wo·MoE·3×AllReduce를 완전히 제거한다.
    fn run_mtp_kv_update_only(
        mtp: &MtpDev,
        sc: &RankScratch,
        cfg: &NemoChonkConfig,
        emb_dev: *const c_void,
        h_prev_dev: *const c_void,
        m: i32,
        pos_start: i32,
        max_seq: i32,
        st: *mut c_void,
    ) -> Result<(), String> {
        if m <= 0 {
            return Ok(());
        }
        if pos_start < 0 || max_seq <= 0 || (pos_start as usize) + (m as usize) > (max_seq as usize) {
            return Err(format!("MTP KV 갱신 범위 초과: pos_start={} m={} max_seq={}", pos_start, m, max_seq));
        }
        let want_idx = (max_seq as usize) > DSA_TOPK;
        let idx_d = if want_idx { DSA_IDX_DIM as i32 } else { 0 };
        let n_kv = 256 + 256 + idx_d;
        unsafe {
            ck(v100_sm70_ml5_mtp_concat_rmsnorm_f16(
                emb_dev, h_prev_dev, mtp.norm_e.ptr, mtp.norm_h.ptr, sc.mtp_cat.ptr, m, 3072, cfg.norm_eps, st,
            ), "mtp_kv_cat")?;
            ml5_linear_f16(sc.mtp_cat.ptr, mtp.linear_w.ptr, sc.mtp_res.ptr, m, 3072, 6144, st, "mtp_kv_lin")?;
            ck(v100_sm70_ds41_rmsnorm_f16(sc.mtp_res.ptr, mtp.att_norm.ptr, sc.x_att.ptr, m, 3072, cfg.norm_eps, st), "mtp_kv_norm")?;
            mtp.attn.w_qkv_idx.forward_f16_rows(sc.x_att.ptr, sc.dsa_qkv.ptr, m, 1024, n_kv, std::ptr::null_mut(), 0, st, "mtp_kv_proj")?;
            let idx_out = if want_idx { sc.idx_k_raw.ptr } else { std::ptr::null_mut() };
            ck(v100_sm70_ml5_mqa_kv_append_strided_f16(
                sc.dsa_qkv.ptr, mtp.attn.k_cache.ptr, mtp.attn.v_cache.ptr, idx_out,
                m, pos_start, max_seq, 256, idx_d, st,
            ), "mtp_kv_app")?;
            if want_idx {
                ck(v100_sm70_ml5_layernorm_f16(
                    sc.idx_k_raw.ptr, mtp.attn.idx_k_ln_w.ptr, mtp.attn.idx_k_ln_b.ptr,
                    sc.idx_k.ptr, m, DSA_IDX_DIM as i32, 1e-6f32, st,
                ), "mtp_kv_idx_ln")?;
                let pos_u = pos_start as usize;
                let dst_fp4 = mtp.attn.ik_fp4.as_u8_mut().add(pos_u * (DSA_IDX_DIM / 2));
                let dst_sc = mtp.attn.ik_sc.as_u8_mut().add(pos_u * (DSA_IDX_DIM / 32));
                ck(v100_sm70_ds41_fp4_pack_e8m0_f16(sc.idx_k.ptr, dst_fp4, dst_sc, m, DSA_IDX_DIM as i32, st), "mtp_kv_idx_pk")?;
            }
        }
        Ok(())
    }

    /// Phase 2 내장 단일 공유 블록 MTP 포워드 (단일 잔차, `sc.mtp_out[0..m]`에 `mtp_norm` 출력 기록, 타깃 `sc.h_final` 불변 보존).
    fn run_mtp_forward(
        mtp: &MtpDev,
        sc: &RankScratch,
        bus: &SharedPeerBus,
        rank: usize,
        cfg: &NemoChonkConfig,
        emb_dev: *const c_void,
        h_prev_dev: *const c_void,
        m: i32,
        pos_start: i32,
        d_pos_opt: Option<*const i32>,
        max_seq: i32,
        st: *mut c_void,
        ar: &mut ArMode<'_>,
    ) -> Result<(), String> {
        if m <= 0 {
            return Ok(());
        }
        unsafe {
            ck(v100_sm70_ml5_mtp_concat_rmsnorm_f16(
                emb_dev, h_prev_dev, mtp.norm_e.ptr, mtp.norm_h.ptr, sc.mtp_cat.ptr, m, 3072, cfg.norm_eps, st,
            ), "mtp_cat_norm")?;
            ml5_linear_f16(sc.mtp_cat.ptr, mtp.linear_w.ptr, sc.mtp_res.ptr, m, 3072, 6144, st, "mtp_linear")?;
            ck(v100_sm70_ds41_rmsnorm_f16(sc.mtp_res.ptr, mtp.sc_norm.ptr, sc.x_sc.ptr, m, 3072, cfg.norm_eps, st), "mtp_sc_norm")?;
            ck(v100_sm70_ds41_rmsnorm_f16(sc.mtp_res.ptr, mtp.att_norm.ptr, sc.x_att.ptr, m, 3072, cfg.norm_eps, st), "mtp_att_norm")?;
        }
        let att_red = run_dsa_core(&mtp.attn, sc, bus, rank, 0, m, pos_start, d_pos_opt, max_seq, st, ar)?;
        unsafe {
            ck(v100_sm70_ds41_add_f16(sc.mtp_res.ptr, att_red, sc.mtp_res_tmp.ptr, (m as i64) * 3072, st), "mtp_res_att")?;
            ck(v100_sm70_ds41_rmsnorm_f16(sc.mtp_res_tmp.ptr, mtp.ffn_norm.ptr, sc.x_ffn.ptr, m, 3072, cfg.norm_eps, st), "mtp_ffn_norm")?;
        }
        run_latent_moe_core(&mtp.moe, sc, bus, rank, m, cfg, st, ar)?;
        unsafe {
            ck(v100_sm70_ds41_add_f16(sc.mtp_res_tmp.ptr, sc.u_ffn.ptr, sc.mtp_res.ptr, (m as i64) * 3072, st), "mtp_res_ffn")?;
            ck(v100_sm70_ds41_rmsnorm_f16(sc.mtp_res.ptr, mtp.out_norm.ptr, sc.mtp_out.ptr, m, 3072, cfg.norm_eps, st), "mtp_out_norm")?;
        }
        Ok(())
    }

    fn collect_greedy_batch_winners(
        rm: &RankModel,
        bus: &SharedPeerBus,
        m_v: usize,
    ) -> Result<Vec<i32>, String> {
        let st = rm.stream.raw;
        let sc = &rm.sc;
        let mut local_pairs = Vec::with_capacity(m_v);
        let mut to_cnt = 0u32;
        let chk_to = rm.graph_enabled && bus.p2p_all_ok;
        unsafe {
            let mut ids = [0i32; MAX_MTP_VERIFY];
            let mut vals = [f32::NEG_INFINITY; MAX_MTP_VERIFY];
            ck(v100_sm70_memcpy_d2h(ids.as_mut_ptr() as *mut c_void, sc.top64_ids.ptr, m_v * 4, st), "batch_d2h_ids")?;
            ck(v100_sm70_memcpy_d2h(vals.as_mut_ptr() as *mut c_void, sc.top64_vals.ptr, m_v * 4, st), "batch_d2h_vals")?;
            if chk_to {
                ck(v100_sm70_memcpy_d2h(&mut to_cnt as *mut u32 as *mut c_void, sc.d_ll8b_timeouts.ptr, 4, st), "batch_d2h_to")?;
            }
            ck(v100_sm70_stream_sync(st), "batch_sync")?;
            for i in 0..m_v {
                local_pairs.push((ids[i] + rm.vocab_start as i32, vals[i]));
            }
        }
        if chk_to {
            rm.check_ll8b_timeout_val(to_cnt)?;
        }
        { bus.cands.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = local_pairs; }
        bus.sync.step_barrier()?;
        if rm.rank == 0 {
            let all_r = bus.cands.lock().unwrap_or_else(|e| e.into_inner());
            let mut winners = Vec::with_capacity(m_v);
            for i in 0..m_v {
                let mut best = (NEMOCHONK_EOS_ID, f32::NEG_INFINITY);
                let mut has = false;
                for r in 0..4usize {
                    if let Some(&(id, v)) = all_r[r].get(i) {
                        if !v.is_nan() && (!has || v > best.1 || (v == best.1 && id < best.0)) {
                            best = (id, v);
                            has = true;
                        }
                    }
                }
                winners.push(best.0);
            }
            *bus.verify_tokens.lock().unwrap_or_else(|e| e.into_inner()) = winners;
        }
        bus.sync.step_barrier()?;
        Ok(bus.verify_tokens.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// 공유 LM Head(`output_w`)로 `m_v (1..=MAX_MTP_VERIFY)`개 히든의 글로벌 greedy argmax를 1회 배치 GEMV + 1회 4랭크 병합으로 산출한다.
    fn sample_greedy_batch_from_h(
        rm: &RankModel,
        bus: &SharedPeerBus,
        h_dev: *const c_void,
        m_v: usize,
    ) -> Result<Vec<i32>, String> {
        if m_v == 0 || m_v > MAX_MTP_VERIFY {
            return Err(format!("greedy 배치 범위 초과: m_v={}", m_v));
        }
        let st = rm.stream.raw;
        let sc = &rm.sc;
        unsafe {
            rm.output_w.forward_f32(h_dev, sc.logits_f32.as_f32_mut(), m_v as i32, 1.0f32, 0.0f32, st, "batch_lm_head")?;
            for i in 0..m_v {
                let row_logits = sc.logits_f32.as_f32().add(i * rm.vocab_local);
                ck(v100_sm70_ml5_argmax_f32(row_logits, rm.vocab_local as i32, sc.top64_ids.as_i32_mut().add(i), sc.top64_vals.as_f32_mut().add(i), st), "batch_argmax")?;
            }
        }
        collect_greedy_batch_winners(rm, bus, m_v)
    }

    fn upload_host_emb_f16(rm: &RankModel, h_emb: &[u16], ids: &[i32], dst: *mut c_void, st: *mut c_void) -> Result<(), String> {
        let need = ids.len() * 3072;
        let mut tmp = rm.emb_h2d_tmp.borrow_mut();
        if tmp.len() < need {
            tmp.resize(need, 0);
        }
        for (i, &tid) in ids.iter().enumerate() {
            let dst_row = &mut tmp[i * 3072..(i + 1) * 3072];
            if tid >= 0 && (tid as usize) < rm.vocab_size {
                let row = tid as usize;
                dst_row.copy_from_slice(&h_emb[row * 3072..(row + 1) * 3072]);
            } else {
                dst_row.fill(0);
            }
        }
        unsafe {
            ck(v100_sm70_memcpy_h2d(dst, tmp.as_ptr() as *const c_void, need * 2, st), "host_emb_h2d")?;
            ck(v100_sm70_stream_sync(st), "host_emb_h2d_sync")?;
        }
        Ok(())
    }

    /// 순수 GPU 커널만 enqueue하는 44층 백본 포워드 (CUDA Graph 캡처·Eager 공용, `sc.emb_f16` 사전 적재 전제).
    #[allow(clippy::too_many_arguments)]
    fn run_backbone_layers_gpu(
        rm: &RankModel,
        cfg: &NemoChonkConfig,
        bus: &SharedPeerBus,
        slot: usize,
        m: usize,
        pos_start: usize,
        d_pos_opt: Option<*const i32>,
        save_hist: bool,
        ar: &mut ArMode<'_>,
    ) -> Result<(), String> {
        run_backbone_layers_gpu_vis(rm, cfg, bus, slot, m, pos_start, d_pos_opt, save_hist, None, ar)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_backbone_layers_gpu_vis(
        rm: &RankModel,
        cfg: &NemoChonkConfig,
        bus: &SharedPeerBus,
        slot: usize,
        m: usize,
        pos_start: usize,
        d_pos_opt: Option<*const i32>,
        save_hist: bool,
        vis_inject: Option<(&[i32], &[u16])>,
        ar: &mut ArMode<'_>,
    ) -> Result<(), String> {
        let st = rm.stream.raw;
        let mi = m as i32;
        let sc = &rm.sc;
        unsafe {
            if let Some(ref te) = rm.tok_emb {
                ck(v100_sm70_ml5_embed_lookup_f16(sc.d_tok_ids.as_i32(), te.ptr, sc.emb_f16.ptr, mi, 3072, rm.vocab_size as i32, st), "emb_lookup")?;
            }
            if let Some((vis_rows, vis_f16)) = vis_inject {
                if !vis_rows.is_empty() {
                    let n_vis = vis_rows.len();
                    if vis_f16.len() < n_vis * 3072 {
                        return Err(format!("NC vision embed slice too short: {} < {}", vis_f16.len(), n_vis * 3072));
                    }
                    ck(v100_sm70_memcpy_h2d(sc.d_vis_rows.ptr, vis_rows.as_ptr() as *const c_void, n_vis * 4, st), "nc_vis_rows")?;
                    ck(v100_sm70_memcpy_h2d(sc.d_vis_emb.ptr, vis_f16.as_ptr() as *const c_void, n_vis * 3072 * 2, st), "nc_vis_emb")?;
                    ck(v100_sm70_vis_scatter_rows_f16(sc.emb_f16.ptr, sc.d_vis_emb.ptr, sc.d_vis_rows.as_i32(), n_vis as i32, 3072, st), "nc_vis_scatter")?;
                    ck(v100_sm70_stream_sync(st), "nc_vis_scatter_sync")?;
                }
            }
            ck(v100_sm70_ml5_wide_init_f16_to_f32(sc.emb_f16.ptr, sc.x_state_f32.as_f32_mut(), mi, 3072, st), "wide_init")?;
        }
        for layer in &rm.layers {
            match layer {
                LayerDev::Dense(d) => {
                    unsafe {
                        ck(v100_sm70_ml5_wide_read_rmsnorm_f16(sc.x_state_f32.as_f32(), d.ffn_conn.read_logit.as_f32(), d.ffn_norm.ptr, sc.x_ffn.ptr, mi, 3072, cfg.norm_eps, st), "dense_read")?;
                        if let Some(w_ptr) = d.w1.fp16_ptr().filter(|_| mi <= 4) {
                            ck(v100_sm70_ml5_f16_gemv_crelu2_f16(sc.x_ffn.ptr, w_ptr, sc.dense_act.ptr, mi, 3072, 3072, cfg.clamped_relu2_scale, st), "dense_w1_act")?;
                        } else {
                            d.w1.forward_f16(sc.x_ffn.ptr, sc.dense_h.ptr, mi, st, "dense_w1")?;
                            ck(v100_sm70_ml5_clamped_relu2_f16(sc.dense_h.ptr, sc.dense_act.ptr, (m as i64) * 3072, cfg.clamped_relu2_scale, st), "dense_act")?;
                        }
                        let ar_buf = p2p_send_buf(ar, sc, sc.u_att.ptr);
                        d.w2.forward_f16(sc.dense_act.ptr, ar_buf, mi, st, "dense_w2")?;
                    }
                    let ar_buf = p2p_send_buf(ar, sc, sc.u_att.ptr);
                    let dense_red = do_allreduce_f16(bus, sc, rm.rank, 0, ar_buf, m * 3072, st, ar)?;
                    unsafe {
                        ck(v100_sm70_ml5_wide_write_f16(sc.x_state_f32.as_f32_mut(), dense_red, d.ffn_conn.write_logit.as_f32(), d.ffn_conn.ret_logit.as_f32(), cfg.max_forget, mi, 3072, st), "dense_write")?;
                    }
                }
                LayerDev::GdpOnly(g) => {
                    unsafe { ck(v100_sm70_ml5_wide_read_rmsnorm_f16(sc.x_state_f32.as_f32(), g.att_conn.read_logit.as_f32(), g.att_norm.ptr, sc.x_att.ptr, mi, 3072, cfg.norm_eps, st), "gdp_read")?; }
                    let att_red = run_gdp_block(g, sc, bus, rm.rank, slot, mi, cfg.norm_eps, save_hist, st, ar)?;
                    unsafe { ck(v100_sm70_ml5_wide_write_f16(sc.x_state_f32.as_f32_mut(), att_red, g.att_conn.write_logit.as_f32(), g.att_conn.ret_logit.as_f32(), cfg.max_forget, mi, 3072, st), "gdp_write")?; }
                }
                LayerDev::GdpMoe(g, lm) => {
                    unsafe {
                        ck(v100_sm70_ml5_wide_read2_rmsnorm_f16(
                            sc.x_state_f32.as_f32(),
                            g.att_conn.read_logit.as_f32(), g.att_norm.ptr, sc.x_att.ptr,
                            lm.sc_read_logit.as_f32(), lm.sc_norm.ptr, sc.x_sc.ptr,
                            mi, 3072, cfg.norm_eps, st,
                        ), "gm_read2")?;
                    }
                    let att_red = run_gdp_block(g, sc, bus, rm.rank, slot, mi, cfg.norm_eps, save_hist, st, ar)?;
                    unsafe {
                        ck(v100_sm70_ml5_wide_write_read_rmsnorm_f16(
                            sc.x_state_f32.as_f32_mut(), att_red,
                            g.att_conn.write_logit.as_f32(), g.att_conn.ret_logit.as_f32(), cfg.max_forget,
                            lm.ffn_conn.read_logit.as_f32(), lm.ffn_norm.ptr, sc.x_ffn.ptr,
                            mi, 3072, cfg.norm_eps, st,
                        ), "gm_wr_rd")?;
                    }
                    run_latent_moe_block(lm, sc, bus, rm.rank, mi, cfg, st, ar)?;
                }
                LayerDev::DsaMoe(d, lm) => {
                    unsafe {
                        ck(v100_sm70_ml5_wide_read2_rmsnorm_f16(
                            sc.x_state_f32.as_f32(),
                            d.att_conn.read_logit.as_f32(), d.att_norm.ptr, sc.x_att.ptr,
                            lm.sc_read_logit.as_f32(), lm.sc_norm.ptr, sc.x_sc.ptr,
                            mi, 3072, cfg.norm_eps, st,
                        ), "dm_read2")?;
                    }
                    let att_red = run_dsa_core(&d.core, sc, bus, rm.rank, slot, mi, pos_start as i32, d_pos_opt, rm.max_seq as i32, st, ar)?;
                    unsafe {
                        ck(v100_sm70_ml5_wide_write_read_rmsnorm_f16(
                            sc.x_state_f32.as_f32_mut(), att_red,
                            d.att_conn.write_logit.as_f32(), d.att_conn.ret_logit.as_f32(), cfg.max_forget,
                            lm.ffn_conn.read_logit.as_f32(), lm.ffn_norm.ptr, sc.x_ffn.ptr,
                            mi, 3072, cfg.norm_eps, st,
                        ), "dm_wr_rd")?;
                    }
                    run_latent_moe_block(lm, sc, bus, rm.rank, mi, cfg, st, ar)?;
                }
            }
        }
        Ok(())
    }

    fn run_backbone_layers(
        rm: &RankModel,
        cfg: &NemoChonkConfig,
        bus: &SharedPeerBus,
        slot: usize,
        tok_ids: &[i32],
        m: usize,
        pos_start: usize,
        save_hist: bool,
    ) -> Result<(), String> {
        run_backbone_layers_vis(rm, cfg, bus, slot, tok_ids, m, pos_start, save_hist, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_backbone_layers_vis(
        rm: &RankModel,
        cfg: &NemoChonkConfig,
        bus: &SharedPeerBus,
        slot: usize,
        tok_ids: &[i32],
        m: usize,
        pos_start: usize,
        save_hist: bool,
        vis_inject: Option<(&[i32], &[u16])>,
    ) -> Result<(), String> {
        let st = rm.stream.raw;
        let sc = &rm.sc;
        unsafe {
            ck(v100_sm70_set_device(rm.dev_id), "fwd_set_dev")?;
            ck(v100_sm70_memcpy_h2d(sc.d_tok_ids.ptr, tok_ids.as_ptr() as *const c_void, m * 4, st), "tok_h2d")?;
        }
        if let Some(ref h_emb) = rm.tok_emb_host {
            upload_host_emb_f16(rm, h_emb, &tok_ids[..m], sc.emb_f16.ptr, st)?;
        }
        if m <= MAX_MTP_VERIFY && rm.graph_enabled && bus.p2p_all_ok {
            let ar_cnt = backbone_ar_count(&rm.layers);
            let _ = prepare_ll8b_base_seq(rm, bus, ar_cnt)?;
            let mut seq_off = 0u32;
            let mut ar = ArMode::Ll8b { seq_off: &mut seq_off, d_base_seq: sc.d_ll8b_base_seq.ptr as *const u32 };
            run_backbone_layers_gpu_vis(rm, cfg, bus, slot, m, pos_start, None, save_hist, vis_inject, &mut ar)
        } else if bus.p2p_all_ok {
            let ar_cnt = backbone_ar_count(&rm.layers);
            let p2p_base = prepare_p2p_base_seq(rm, bus, ar_cnt)?;
            let mut seq_off = 0u32;
            let send_ptrs = *bus.p2p_send_ptrs.lock().unwrap_or_else(|e| e.into_inner());
            let mut ar = ArMode::P2pGpu { base_seq: p2p_base, seq_off: &mut seq_off, d_base_seq: sc.d_p2p_base_seq.ptr as *const u32, send_ptrs };
            run_backbone_layers_gpu_vis(rm, cfg, bus, slot, m, pos_start, None, save_hist, vis_inject, &mut ar)
        } else {
            let mut ar = ArMode::HostSync;
            run_backbone_layers_gpu_vis(rm, cfg, bus, slot, m, pos_start, None, save_hist, vis_inject, &mut ar)
        }
    }

    /// Phase 2 MTP 병렬 검증: `[cur_tok, d_0..]` (`m_v <= 4`)을 CUDA Graph(m_v==4 & <=2048) 또는 LL8B/eager로 검증.
    fn forward_verify_batch(
        rm: &RankModel,
        cfg: &NemoChonkConfig,
        bus: &SharedPeerBus,
        tok_ids: &[i32],
        m_v: usize,
        pos_start: usize,
    ) -> Result<Vec<i32>, String> {
        let st = rm.stream.raw;
        let sc = &rm.sc;
        if m_v == MAX_MTP_VERIFY && pos_start + m_v <= DSA_TOPK && rm.graph_enabled && bus.p2p_all_ok {
            let gopt = ensure_graph_slot(2, rm, bus, |ar_cnt| {
                let mut seq_off = 0u32;
                let mut ar = ArMode::Ll8b { seq_off: &mut seq_off, d_base_seq: sc.d_ll8b_base_seq.ptr as *const u32 };
                run_backbone_layers_gpu(rm, cfg, bus, 0, MAX_MTP_VERIFY, 0, Some(sc.d_pos.as_i32()), true, &mut ar)?;
                unsafe {
                    ck(v100_sm70_ml5_wide_read_rmsnorm_f16(
                        sc.x_state_f32.as_f32(), rm.readout_logit.as_f32(), rm.final_norm.ptr,
                        sc.h_final.ptr, MAX_MTP_VERIFY as i32, 3072, cfg.norm_eps, st,
                    ), "g_verify_final_read")?;
                    if rm.mtp_pre_norm {
                        ck(v100_sm70_ml5_wide_read_rmsnorm_f16(
                            sc.x_state_f32.as_f32(), rm.readout_logit.as_f32(), std::ptr::null(),
                            sc.mtp_raw_h.ptr, MAX_MTP_VERIFY as i32, 3072, cfg.norm_eps, st,
                        ), "g_verify_raw_read")?;
                    }
                    rm.output_w.forward_f32(sc.h_final.ptr, sc.logits_f32.as_f32_mut(), MAX_MTP_VERIFY as i32, 1.0f32, 0.0f32, st, "g_verify_lm_head")?;
                    for i in 0..MAX_MTP_VERIFY {
                        let row_logits = sc.logits_f32.as_f32().add(i * rm.vocab_local);
                        ck(v100_sm70_ml5_argmax_f32(row_logits, rm.vocab_local as i32, sc.top64_ids.as_i32_mut().add(i), sc.top64_vals.as_f32_mut().add(i), st), "g_verify_argmax")?;
                    }
                }
                *ar_cnt = seq_off;
                Ok(())
            })?;
            if let Some((exec, ar_cnt)) = gopt {
                let pos_i32 = pos_start as i32;
                unsafe {
                    ck(v100_sm70_set_device(rm.dev_id), "gv_set_dev")?;
                    ck(v100_sm70_memcpy_h2d(sc.d_tok_ids.ptr, tok_ids.as_ptr() as *const c_void, MAX_MTP_VERIFY * 4, st), "gv_tok_h2d")?;
                    ck(v100_sm70_memcpy_h2d(sc.d_pos.ptr, &pos_i32 as *const i32 as *const c_void, 4, st), "gv_pos_h2d")?;
                }
                if let Some(ref h_emb) = rm.tok_emb_host {
                    upload_host_emb_f16(rm, h_emb, &tok_ids[..MAX_MTP_VERIFY], sc.emb_f16.ptr, st)?;
                }
                let _ = prepare_ll8b_base_seq(rm, bus, ar_cnt)?;
                unsafe { ck(v100_sm70_q4_graph_launch(exec, st), "gv_launch")?; }
                return collect_greedy_batch_winners(rm, bus, MAX_MTP_VERIFY);
            }
        }
        run_backbone_layers(rm, cfg, bus, 0, tok_ids, m_v, pos_start, true)?;
        unsafe {
            ck(v100_sm70_ml5_wide_read_rmsnorm_f16(
                sc.x_state_f32.as_f32(), rm.readout_logit.as_f32(), rm.final_norm.ptr,
                sc.h_final.ptr, m_v as i32, 3072, cfg.norm_eps, st,
            ), "verify_final_read")?;
            if rm.mtp_pre_norm {
                ck(v100_sm70_ml5_wide_read_rmsnorm_f16(
                    sc.x_state_f32.as_f32(), rm.readout_logit.as_f32(), std::ptr::null(),
                    sc.mtp_raw_h.ptr, m_v as i32, 3072, cfg.norm_eps, st,
                ), "verify_raw_read")?;
            }
        }
        sample_greedy_batch_from_h(rm, bus, sc.h_final.ptr, m_v)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk(
        rm: &RankModel,
        cfg: &NemoChonkConfig,
        bus: &SharedPeerBus,
        slot: usize,
        tok_ids: &[i32],
        m: usize,
        pos_start: usize,
        want_logits: bool,
        out_all_h: bool,
        sampling: &SamplingParams,
        min_p: f32,
        rng_state: &mut u64,
    ) -> Result<Option<i32>, String> {
        forward_chunk_vis(rm, cfg, bus, slot, tok_ids, m, pos_start, want_logits, out_all_h, None, sampling, min_p, rng_state)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_vis(
        rm: &RankModel,
        cfg: &NemoChonkConfig,
        bus: &SharedPeerBus,
        slot: usize,
        tok_ids: &[i32],
        m: usize,
        pos_start: usize,
        want_logits: bool,
        out_all_h: bool,
        vis_inject: Option<(&[i32], &[u16])>,
        sampling: &SamplingParams,
        min_p: f32,
        rng_state: &mut u64,
    ) -> Result<Option<i32>, String> {
        let st = rm.stream.raw;
        let sc = &rm.sc;
        let greedy = sampling.temperature <= 0.0;
        let use_full_vocab = !greedy && (sampling.top_k == 0 || sampling.top_k > 64);
        let can_m1_graph = vis_inject.is_none() && slot == 0 && m == 1 && want_logits && !out_all_h && pos_start + 1 <= DSA_TOPK && rm.graph_enabled && bus.p2p_all_ok;

        if can_m1_graph && greedy {
            let gopt = ensure_graph_slot(0, rm, bus, |ar_cnt| {
                let mut seq_off = 0u32;
                let mut ar = ArMode::Ll8b { seq_off: &mut seq_off, d_base_seq: sc.d_ll8b_base_seq.ptr as *const u32 };
                run_backbone_layers_gpu(rm, cfg, bus, 0, 1, 0, Some(sc.d_pos.as_i32()), false, &mut ar)?;
                unsafe {
                    ck(v100_sm70_ml5_wide_read_rmsnorm_f16(sc.x_state_f32.as_f32(), rm.readout_logit.as_f32(), rm.final_norm.ptr, sc.h_final.ptr, 1, 3072, cfg.norm_eps, st), "gm1_final")?;
                    rm.output_w.forward_f32(sc.h_final.ptr, sc.logits_f32.as_f32_mut(), 1, 1.0f32, 0.0f32, st, "gm1_lm")?;
                    ck(v100_sm70_ml5_argmax_f32(sc.logits_f32.as_f32(), rm.vocab_local as i32, sc.top64_ids.as_i32_mut(), sc.top64_vals.as_f32_mut(), st), "gm1_argmax")?;
                }
                do_ll8b_argmax4(rm, sc.top64_ids.as_i32(), sc.top64_vals.as_f32(), sc.d_verify_toks.as_i32_mut(), 1, st, &mut ar)?;
                *ar_cnt = seq_off;
                Ok(())
            })?;
            if let Some((exec, ar_cnt)) = gopt {
                let pos_i32 = pos_start as i32;
                let mut winner = NEMOCHONK_EOS_ID;
                let mut to_cnt = 0u32;
                unsafe {
                    ck(v100_sm70_set_device(rm.dev_id), "gm1_set_dev")?;
                    ck(v100_sm70_memcpy_h2d(sc.d_tok_ids.ptr, tok_ids.as_ptr() as *const c_void, 4, st), "gm1_tok_h2d")?;
                    ck(v100_sm70_memcpy_h2d(sc.d_pos.ptr, &pos_i32 as *const i32 as *const c_void, 4, st), "gm1_pos_h2d")?;
                }
                if let Some(ref h_emb) = rm.tok_emb_host {
                    upload_host_emb_f16(rm, h_emb, &tok_ids[..1], sc.emb_f16.ptr, st)?;
                }
                let _ = prepare_ll8b_base_seq(rm, bus, ar_cnt)?;
                unsafe {
                    ck(v100_sm70_q4_graph_launch(exec, st), "gm1_launch")?;
                    ck(v100_sm70_memcpy_d2h(&mut winner as *mut i32 as *mut c_void, sc.d_verify_toks.ptr, 4, st), "gm1_tok_d2h")?;
                    ck(v100_sm70_memcpy_d2h(&mut to_cnt as *mut u32 as *mut c_void, sc.d_ll8b_timeouts.ptr, 4, st), "gm1_to_d2h")?;
                    ck(v100_sm70_stream_sync(st), "gm1_sync")?;
                }
                rm.check_ll8b_timeout_val(to_cnt)?;
                return Ok(Some(winner));
            }
        }

        if can_m1_graph && !greedy && (!use_full_vocab || (min_p > 0.0 && min_p.is_finite() && sampling.temperature > 0.0 && sampling.temperature.is_finite())) {
            let k_req = rm.vocab_local.min(64);
            let gopt = ensure_graph_slot(1, rm, bus, |ar_cnt| {
                let mut seq_off = 0u32;
                let mut ar = ArMode::Ll8b { seq_off: &mut seq_off, d_base_seq: sc.d_ll8b_base_seq.ptr as *const u32 };
                run_backbone_layers_gpu(rm, cfg, bus, 0, 1, 0, Some(sc.d_pos.as_i32()), false, &mut ar)?;
                unsafe {
                    ck(v100_sm70_ml5_wide_read_rmsnorm_f16(sc.x_state_f32.as_f32(), rm.readout_logit.as_f32(), rm.final_norm.ptr, sc.h_final.ptr, 1, 3072, cfg.norm_eps, st), "gs1_final")?;
                    rm.output_w.forward_f32(sc.h_final.ptr, sc.logits_f32.as_f32_mut(), 1, 1.0f32, 0.0f32, st, "gs1_lm")?;
                    ck(v100_sm70_ml5_topk64_f32(sc.logits_f32.as_f32(), rm.vocab_local as i32, k_req as i32, sc.top64_ids.as_i32_mut(), sc.top64_vals.as_f32_mut(), st), "gs1_topk64")?;
                }
                *ar_cnt = seq_off;
                Ok(())
            })?;
            if let Some((exec, ar_cnt)) = gopt {
                let pos_i32 = pos_start as i32;
                let mut ids = [0i32; 64];
                let mut vals = [f32::NEG_INFINITY; 64];
                let mut to_cnt = 0u32;
                unsafe {
                    ck(v100_sm70_set_device(rm.dev_id), "gs1_set_dev")?;
                    ck(v100_sm70_memcpy_h2d(sc.d_tok_ids.ptr, tok_ids.as_ptr() as *const c_void, 4, st), "gs1_tok_h2d")?;
                    ck(v100_sm70_memcpy_h2d(sc.d_pos.ptr, &pos_i32 as *const i32 as *const c_void, 4, st), "gs1_pos_h2d")?;
                }
                if let Some(ref h_emb) = rm.tok_emb_host {
                    upload_host_emb_f16(rm, h_emb, &tok_ids[..1], sc.emb_f16.ptr, st)?;
                }
                let _ = prepare_ll8b_base_seq(rm, bus, ar_cnt)?;
                unsafe {
                    ck(v100_sm70_q4_graph_launch(exec, st), "gs1_launch")?;
                    ck(v100_sm70_memcpy_d2h(ids.as_mut_ptr() as *mut c_void, sc.top64_ids.ptr, k_req * 4, st), "gs1_d2h_ids")?;
                    ck(v100_sm70_memcpy_d2h(vals.as_mut_ptr() as *mut c_void, sc.top64_vals.ptr, k_req * 4, st), "gs1_d2h_vals")?;
                    ck(v100_sm70_memcpy_d2h(&mut to_cnt as *mut u32 as *mut c_void, sc.d_ll8b_timeouts.ptr, 4, st), "gs1_d2h_to")?;
                    ck(v100_sm70_stream_sync(st), "gs1_sync")?;
                }
                rm.check_ll8b_timeout_val(to_cnt)?;
                let mut local_top64 = Vec::with_capacity(k_req);
                for i in 0..k_req {
                    let gid = if ids[i] >= 0 { ids[i] + rm.vocab_start as i32 } else { -1 };
                    local_top64.push((gid, vals[i]));
                }
                { bus.cands.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = local_top64; }
                bus.sync.step_barrier()?;
                if use_full_vocab {
                    let covered_min_logit = {
                        let shards = bus.cands.lock().unwrap_or_else(|e| e.into_inner());
                        let cov = nemochonk_min_p_top64_covers(&shards, rm.vocab_local, sampling.temperature, min_p);
                        if let Some(min_logit) = cov {
                            if rm.rank == 0 {
                                let chosen = sample_from_top64_with_min_p(&shards, sampling, min_logit, rng_state);
                                *bus.next_token.lock().unwrap_or_else(|e| e.into_inner()) = chosen;
                            }
                        }
                        cov
                    };
                    if covered_min_logit.is_some() {
                        bus.sync.step_barrier()?;
                        return Ok(Some(*bus.next_token.lock().unwrap_or_else(|e| e.into_inner())));
                    }
                    // 극평탄 폴백: 이미 그래프가 sc.logits_f32에 계산한 전 어휘 로짓을 그대로 D2H
                    let mut shard = {
                        let mut g = bus.full_shards.lock().unwrap_or_else(|e| e.into_inner());
                        std::mem::take(&mut g[rm.rank])
                    };
                    if shard.len() != rm.vocab_local {
                        shard.resize(rm.vocab_local, 0.0f32);
                    }
                    unsafe {
                        ck(v100_sm70_memcpy_d2h(shard.as_mut_ptr() as *mut c_void, sc.logits_f32.ptr, rm.vocab_local * 4, st), "gs1_d2h_full")?;
                        ck(v100_sm70_stream_sync(st), "gs1_sync_full")?;
                    }
                    { bus.full_shards.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = shard; }
                    bus.sync.step_barrier()?;
                    if rm.rank == 0 {
                        let shards = bus.full_shards.lock().unwrap_or_else(|e| e.into_inner());
                        let mut full = Vec::with_capacity(rm.vocab_local * 4);
                        for sh in shards.iter() {
                            full.extend_from_slice(sh);
                        }
                        let chosen = sample_from_full_logits(&full, sampling, min_p, rng_state);
                        *bus.next_token.lock().unwrap_or_else(|e| e.into_inner()) = chosen;
                    }
                    bus.sync.step_barrier()?;
                    return Ok(Some(*bus.next_token.lock().unwrap_or_else(|e| e.into_inner())));
                } else {
                    if rm.rank == 0 {
                        let mut all = Vec::with_capacity(256);
                        for v in bus.cands.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                            for &(id, val) in v {
                                if id >= 0 { all.push((id, val)); }
                            }
                        }
                        all.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        if sampling.top_k > 0 && all.len() > sampling.top_k {
                            all.truncate(sampling.top_k);
                        }
                        let filt = apply_min_p_filter(&all, sampling.temperature, min_p);
                        let chosen = sample_from_candidates(&filt, sampling, rng_state);
                        *bus.next_token.lock().unwrap_or_else(|e| e.into_inner()) = chosen;
                    }
                    bus.sync.step_barrier()?;
                    return Ok(Some(*bus.next_token.lock().unwrap_or_else(|e| e.into_inner())));
                }
            }
        }

        run_backbone_layers_vis(rm, cfg, bus, slot, tok_ids, m, pos_start, false, vis_inject)?;
        if out_all_h {
            unsafe {
                ck(v100_sm70_ml5_wide_read_rmsnorm_f16(
                    sc.x_state_f32.as_f32(), rm.readout_logit.as_f32(), rm.final_norm.ptr,
                    sc.h_final.ptr, m as i32, 3072, cfg.norm_eps, st,
                ), "pf_all_h_read")?;
                if rm.mtp_pre_norm {
                    ck(v100_sm70_ml5_wide_read_rmsnorm_f16(
                        sc.x_state_f32.as_f32(), rm.readout_logit.as_f32(), std::ptr::null(),
                        sc.mtp_raw_h.ptr, m as i32, 3072, cfg.norm_eps, st,
                    ), "pf_all_raw_read")?;
                }
            }
        }
        let eager_used_ll8b = m <= MAX_MTP_VERIFY && rm.graph_enabled && bus.p2p_all_ok;
        let eager_used_p2p = !eager_used_ll8b && bus.p2p_all_ok;
        if !want_logits {
            let mut to_cnt = 0u32;
            let mut p2p_to = 0u32;
            unsafe {
                if eager_used_ll8b {
                    ck(v100_sm70_memcpy_d2h(&mut to_cnt as *mut u32 as *mut c_void, sc.d_ll8b_timeouts.ptr, 4, st), "chunk_d2h_to")?;
                } else if eager_used_p2p {
                    ck(v100_sm70_memcpy_d2h(&mut p2p_to as *mut u32 as *mut c_void, sc.d_p2p_timeout.ptr, 4, st), "chunk_d2h_p2p_to")?;
                }
                ck(v100_sm70_stream_sync(st), "chunk_sync")?;
            }
            if eager_used_ll8b { rm.check_ll8b_timeout_val(to_cnt)?; }
            if eager_used_p2p && p2p_to != 0 {
                let msg = format!("rank {} P2pGpu 배리어 타임아웃 (chunk, count={})", rm.rank, p2p_to);
                bus.sync.fail_engine(msg.clone());
                return Err(msg);
            }
            return Ok(None);
        }
        let last_h_ptr = if out_all_h {
            unsafe { (sc.h_final.ptr as *const u8).add((m - 1) * 3072 * 2) as *const c_void }
        } else {
            let last_state_ptr = unsafe { sc.x_state_f32.as_f32().add((m - 1) * 3 * 3072) };
            unsafe {
                ck(v100_sm70_ml5_wide_read_rmsnorm_f16(last_state_ptr, rm.readout_logit.as_f32(), rm.final_norm.ptr, sc.h_final.ptr, 1, 3072, cfg.norm_eps, st), "final_read")?;
            }
            sc.h_final.ptr as *const c_void
        };
        unsafe {
            rm.output_w.forward_f32(last_h_ptr, sc.logits_f32.as_f32_mut(), 1, 1.0f32, 0.0f32, st, "lm_head")?;
        }

        if use_full_vocab {
            // 수학적 100% 무손실 min_p Top-64 고속 경로: 4랭크 각 512B D2H로 전 어휘 1 MiB D2H·262K 스캔 99.9%+ 생략
            if min_p > 0.0 && min_p.is_finite() && sampling.temperature > 0.0 && sampling.temperature.is_finite() {
                let k_req = rm.vocab_local.min(64);
                let mut local_top64 = Vec::with_capacity(k_req);
                unsafe {
                    ck(v100_sm70_ml5_topk64_f32(sc.logits_f32.as_f32(), rm.vocab_local as i32, k_req as i32, sc.top64_ids.as_i32_mut(), sc.top64_vals.as_f32_mut(), st), "topk64_minp")?;
                    let mut ids = [0i32; 64];
                    let mut vals = [f32::NEG_INFINITY; 64];
                    let mut to_cnt = 0u32;
                    ck(v100_sm70_memcpy_d2h(ids.as_mut_ptr() as *mut c_void, sc.top64_ids.ptr, k_req * 4, st), "d2h_minp_ids")?;
                    ck(v100_sm70_memcpy_d2h(vals.as_mut_ptr() as *mut c_void, sc.top64_vals.ptr, k_req * 4, st), "d2h_minp_vals")?;
                    let mut p2p_to = 0u32;
                    if eager_used_ll8b {
                        ck(v100_sm70_memcpy_d2h(&mut to_cnt as *mut u32 as *mut c_void, sc.d_ll8b_timeouts.ptr, 4, st), "d2h_minp_to")?;
                    } else if eager_used_p2p {
                        ck(v100_sm70_memcpy_d2h(&mut p2p_to as *mut u32 as *mut c_void, sc.d_p2p_timeout.ptr, 4, st), "d2h_minp_p2p_to")?;
                    }
                    ck(v100_sm70_stream_sync(st), "sync_minp_topk64")?;
                    if eager_used_ll8b { rm.check_ll8b_timeout_val(to_cnt)?; }
                    if eager_used_p2p && p2p_to != 0 {
                        let msg = format!("rank {} P2pGpu 배리어 타임아웃 (minp, count={})", rm.rank, p2p_to);
                        bus.sync.fail_engine(msg.clone());
                        return Err(msg);
                    }
                    for i in 0..k_req {
                        let gid = if ids[i] >= 0 { ids[i] + rm.vocab_start as i32 } else { -1 };
                        local_top64.push((gid, vals[i]));
                    }
                }
                { bus.cands.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = local_top64; }
                bus.sync.step_barrier()?;
                let covered_min_logit = {
                    let shards = bus.cands.lock().unwrap_or_else(|e| e.into_inner());
                    let cov = nemochonk_min_p_top64_covers(&shards, rm.vocab_local, sampling.temperature, min_p);
                    if let Some(min_logit) = cov {
                        if rm.rank == 0 {
                            let chosen = sample_from_top64_with_min_p(&shards, sampling, min_logit, rng_state);
                            *bus.next_token.lock().unwrap_or_else(|e| e.into_inner()) = chosen;
                        }
                    }
                    cov
                };
                if covered_min_logit.is_some() {
                    bus.sync.step_barrier()?;
                    return Ok(Some(*bus.next_token.lock().unwrap_or_else(|e| e.into_inner())));
                }
            }
            // 극평탄 분포 또는 min_p<=0: 전 어휘 D2H 무손실 폴백 (기존 힙 버퍼 재사용)
            let mut shard = {
                let mut g = bus.full_shards.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut g[rm.rank])
            };
            if shard.len() != rm.vocab_local {
                shard.resize(rm.vocab_local, 0.0f32);
            }
            let mut to_cnt = 0u32;
            unsafe {
                ck(v100_sm70_memcpy_d2h(shard.as_mut_ptr() as *mut c_void, sc.logits_f32.ptr, rm.vocab_local * 4, st), "d2h_full_logits")?;
                let mut p2p_to = 0u32;
                if eager_used_ll8b {
                    ck(v100_sm70_memcpy_d2h(&mut to_cnt as *mut u32 as *mut c_void, sc.d_ll8b_timeouts.ptr, 4, st), "d2h_full_to")?;
                } else if eager_used_p2p {
                    ck(v100_sm70_memcpy_d2h(&mut p2p_to as *mut u32 as *mut c_void, sc.d_p2p_timeout.ptr, 4, st), "d2h_full_p2p_to")?;
                }
                ck(v100_sm70_stream_sync(st), "sync_full_logits")?;
                if eager_used_p2p && p2p_to != 0 {
                    let msg = format!("rank {} P2pGpu 배리어 타임아웃 (full, count={})", rm.rank, p2p_to);
                    bus.sync.fail_engine(msg.clone());
                    return Err(msg);
                }
            }
            if eager_used_ll8b { rm.check_ll8b_timeout_val(to_cnt)?; }
            { bus.full_shards.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = shard; }
            bus.sync.step_barrier()?;
            if rm.rank == 0 {
                let shards = bus.full_shards.lock().unwrap_or_else(|e| e.into_inner());
                let mut full = Vec::with_capacity(rm.vocab_local * 4);
                for sh in shards.iter() {
                    full.extend_from_slice(sh);
                }
                let chosen = sample_from_full_logits(&full, sampling, min_p, rng_state);
                *bus.next_token.lock().unwrap_or_else(|e| e.into_inner()) = chosen;
            }
            bus.sync.step_barrier()?;
            return Ok(Some(*bus.next_token.lock().unwrap_or_else(|e| e.into_inner())));
        }

        let mut local_cands = Vec::with_capacity(64);
        let mut to_cnt = 0u32;
        unsafe {
            if greedy {
                ck(v100_sm70_ml5_argmax_f32(sc.logits_f32.as_f32(), rm.vocab_local as i32, sc.top64_ids.as_i32_mut(), sc.top64_vals.as_f32_mut(), st), "argmax")?;
                let mut id0 = 0i32;
                let mut v0 = f32::NEG_INFINITY;
                ck(v100_sm70_memcpy_d2h(&mut id0 as *mut i32 as *mut c_void, sc.top64_ids.ptr, 4, st), "d2h_id")?;
                ck(v100_sm70_memcpy_d2h(&mut v0 as *mut f32 as *mut c_void, sc.top64_vals.ptr, 4, st), "d2h_val")?;
                if eager_used_ll8b {
                    ck(v100_sm70_memcpy_d2h(&mut to_cnt as *mut u32 as *mut c_void, sc.d_ll8b_timeouts.ptr, 4, st), "d2h_arg_to")?;
                }
                ck(v100_sm70_stream_sync(st), "sync_argmax")?;
                local_cands.push((id0 + rm.vocab_start as i32, v0));
            } else {
                let k_req = sampling.top_k.clamp(1, 64);
                ck(v100_sm70_ml5_topk64_f32(sc.logits_f32.as_f32(), rm.vocab_local as i32, k_req as i32, sc.top64_ids.as_i32_mut(), sc.top64_vals.as_f32_mut(), st), "topk64")?;
                let mut ids = vec![0i32; k_req];
                let mut vals = vec![f32::NEG_INFINITY; k_req];
                ck(v100_sm70_memcpy_d2h(ids.as_mut_ptr() as *mut c_void, sc.top64_ids.ptr, k_req * 4, st), "d2h_ids")?;
                ck(v100_sm70_memcpy_d2h(vals.as_mut_ptr() as *mut c_void, sc.top64_vals.ptr, k_req * 4, st), "d2h_vals")?;
                if eager_used_ll8b {
                    ck(v100_sm70_memcpy_d2h(&mut to_cnt as *mut u32 as *mut c_void, sc.d_ll8b_timeouts.ptr, 4, st), "d2h_tk_to")?;
                }
                ck(v100_sm70_stream_sync(st), "sync_topk64")?;
                for i in 0..k_req {
                    if ids[i] >= 0 { local_cands.push((ids[i] + rm.vocab_start as i32, vals[i])); }
                }
            }
        }
        if eager_used_ll8b {
            rm.check_ll8b_timeout_val(to_cnt)?;
        } else if eager_used_p2p {
            if let Err(e) = rm.check_p2p_timeout() {
                bus.sync.fail_engine(e.clone());
                return Err(e);
            }
        }
        { bus.cands.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = local_cands; }
        bus.sync.step_barrier()?;
        if rm.rank == 0 {
            let mut all = Vec::with_capacity(256);
            for v in bus.cands.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                all.extend_from_slice(v);
            }
            all.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let chosen = if greedy {
                all.first().map(|x| x.0).unwrap_or(NEMOCHONK_EOS_ID)
            } else {
                if sampling.top_k > 0 && all.len() > sampling.top_k {
                    all.truncate(sampling.top_k);
                }
                let filt = apply_min_p_filter(&all, sampling.temperature, min_p);
                sample_from_candidates(&filt, sampling, rng_state)
            };
            *bus.next_token.lock().unwrap_or_else(|e| e.into_inner()) = chosen;
        }
        bus.sync.step_barrier()?;
        Ok(Some(*bus.next_token.lock().unwrap_or_else(|e| e.into_inner())))
    }

    fn run_gdp_block_batch(
        g: &GdpAttnDev,
        sc: &RankScratch,
        bus: &SharedPeerBus,
        rank: usize,
        b: i32,
        max_slots: i32,
        eps: f32,
        st: *mut c_void,
        ar: &mut ArMode<'_>,
    ) -> Result<*const c_void, String> {
        let q_scale = 1.0f32 / (128.0f32).sqrt();
        unsafe {
            g.w_all.forward_f16(sc.x_att.ptr, sc.gdp_proj.ptr, b, st, "gdp_b_wall")?;
            ck(v100_sm70_ml5_gdp_conv3_silu_batch_f16(
                sc.gdp_proj.ptr,
                g.q_conv_w.ptr, g.q_conv_st.ptr, sc.q_conv.ptr,
                g.k_conv_w.ptr, g.k_conv_st.ptr, sc.k_conv.ptr,
                g.v_conv_w.ptr, g.v_conv_st.ptr, sc.v_conv.ptr,
                sc.beta_raw.ptr, sc.decay_raw.ptr, sc.gate_raw.ptr,
                sc.d_batch_slots.as_i32(), b, 6, max_slots, st,
            ), "gdp_b_conv3")?;
            ck(v100_sm70_ml5_gdp_rank3_batch_f16(
                sc.q_conv.ptr, sc.k_conv.ptr, sc.v_conv.ptr,
                sc.beta_raw.ptr, sc.decay_raw.ptr, g.a_log.ptr, g.dt_bias.ptr,
                g.gdp_state.as_f32_mut(), sc.gdp_o.ptr,
                sc.d_batch_slots.as_i32(), b, 6, max_slots, q_scale, 1e-6f32, st,
            ), "gdp_b_rank3")?;
            let wo_dst = p2p_send_buf(ar, sc, sc.u_att.ptr);
            ck(v100_sm70_ml5_gdp_rmsnorm_gated64_f16(sc.gdp_o.ptr, sc.gate_raw.ptr, g.o_norm.ptr, sc.gdp_og.ptr, b, 6, eps, st), "gdp_b_onorm")?;
            g.wo.forward_f16(sc.gdp_og.ptr, wo_dst, b, st, "gdp_b_wo")?;
        }
        let wo_dst = p2p_send_buf(ar, sc, sc.u_att.ptr);
        do_allreduce_f16(bus, sc, rank, 0, wo_dst, (b as usize) * 3072, st, ar)
    }

    fn run_dsa_core_batch(
        d: &DsaCoreDev,
        sc: &RankScratch,
        bus: &SharedPeerBus,
        rank: usize,
        slot_ids: &[i32],
        positions: &[i32],
        max_seq: usize,
        max_slots: usize,
        st: *mut c_void,
        ar: &mut ArMode<'_>,
    ) -> Result<*const c_void, String> {
        let b_u = slot_ids.len();
        let b = b_u as i32;
        let sm_scale = 1.0f32 / (256.0f32).sqrt();
        let want_idx = max_seq > DSA_TOPK;
        let idx_d = if want_idx { DSA_IDX_DIM as i32 } else { 0 };
        let n_proj = 1024 + 256 + 256 + idx_d;
        if b_u > MAX_BATCH {
            return Err(format!("DSA batch b={} > MAX_BATCH={}", b_u, MAX_BATCH));
        }
        let any_sparse = positions.iter().any(|&p| p >= 0 && (p as usize) + 1 > DSA_TOPK);
        unsafe {
            d.w_qkv_idx.forward_f16_rows(sc.x_att.ptr, sc.dsa_qkv.ptr, b, 0, n_proj, std::ptr::null_mut(), 0, st, "dsa_b_qkv")?;
            let idx_out = if want_idx { sc.idx_k_raw.ptr } else { std::ptr::null_mut() };
            ck(v100_sm70_ml5_dsa_split_qkv_f16(
                sc.dsa_qkv.ptr, sc.dsa_q.ptr, sc.dsa_k.ptr, sc.dsa_v.ptr, idx_out,
                b, 1024, 256, 256, idx_d, st,
            ), "dsa_b_split")?;
            if want_idx {
                ck(v100_sm70_ml5_layernorm_f16(sc.idx_k_raw.ptr, d.idx_k_ln_w.ptr, d.idx_k_ln_b.ptr, sc.idx_k.ptr, b, DSA_IDX_DIM as i32, 1e-6f32, st), "dsa_b_knorm")?;
                ck(v100_sm70_ml5_fp4_pack_e8m0_batch_f16(
                    sc.idx_k.ptr, d.ik_fp4.as_u8_mut(), d.ik_sc.as_u8_mut(),
                    sc.d_batch_slots.as_i32(), sc.d_batch_pos.as_i32(),
                    b, DSA_IDX_DIM as i32, max_seq as i32, max_slots as i32, st,
                ), "dsa_b_fppack")?;
            }
            let skip_gt = if any_sparse { DSA_TOPK as i32 } else { 0 };
            ck(v100_sm70_ml5_mqa_nope_batch_f16(
                sc.dsa_q.ptr, sc.dsa_k.ptr, sc.dsa_v.ptr,
                d.k_cache.ptr, d.v_cache.ptr, sc.dsa_o.ptr,
                sc.d_batch_slots.as_i32(), sc.d_batch_pos.as_i32(),
                b, max_seq as i32, max_slots as i32, 4, 256, sm_scale, skip_gt, st,
            ), "dsa_b_mqa")?;
            if any_sparse {
                ck(v100_sm70_ml5_layernorm_f16(sc.x_att.ptr, d.idx_q_in_w.ptr, d.idx_q_in_b.ptr, sc.idx_qin.ptr, b, 3072, 1e-6f32, st), "dsa_bs_qin")?;
                d.idx_wq_b.forward_f16(sc.idx_qin.ptr, sc.idx_q.ptr, b, st, "dsa_bs_wqb")?;
                ck(v100_sm70_ds41_f16_gemv_f32out(sc.x_att.ptr, d.idx_weights_proj.ptr, sc.idx_w.as_f32_mut(), b, DSA_IDX_HEADS as i32, 3072, DSA_IDX_W_SCALE, st), "dsa_bs_wproj")?;
                if nemochonk_dsa_cpu_topk_from_env() {
                    let mut host_scores = sc.idx_host_scores.borrow_mut();
                    let mut host_sel = sc.idx_host_sel.borrow_mut();
                    if host_sel.len() < DSA_TOPK { host_sel.resize(DSA_TOPK, -1); }
                    for i in 0..b_u {
                        if positions[i] < 0 || (positions[i] as usize) >= max_seq { continue; }
                        let pos_u = positions[i] as usize;
                        let total_kv = pos_u + 1;
                        if total_kv <= DSA_TOPK { continue; }
                        let sl = slot_ids[i] as usize;
                        if host_scores.len() < total_kv { host_scores.resize(total_kv, 0.0); }
                        let iq_ptr = (sc.idx_q.ptr as *const u8).add(i * DSA_IDX_HEADS * DSA_IDX_DIM * 2) as *const c_void;
                        let iw_ptr = sc.idx_w.as_f32().add(i * DSA_IDX_HEADS);
                        let ik_fp4_slot = d.ik_fp4.as_u8().add(sl * max_seq * (DSA_IDX_DIM / 2));
                        let ik_sc_slot = d.ik_sc.as_u8().add(sl * max_seq * (DSA_IDX_DIM / 32));
                        ck(v100_sm70_ds41_csa2_indexer_score_f16(
                            iq_ptr, iw_ptr, ik_fp4_slot, ik_sc_slot,
                            sc.idx_scores.as_f32_mut(), 1,
                            DSA_IDX_HEADS as i32, DSA_IDX_DIM as i32, 0, total_kv as i32, st,
                        ), "dsa_bs_score")?;
                        ck(v100_sm70_memcpy_d2h(host_scores.as_mut_ptr() as *mut c_void, sc.idx_scores.ptr, total_kv * 4, st), "dsa_bs_d2h")?;
                        ck(v100_sm70_stream_sync(st), "dsa_bs_sync")?;
                        select_dsa_topk_causal(&host_scores[..total_kv], total_kv, pos_u, 1, max_seq, DSA_TOPK, &mut host_sel[..DSA_TOPK]);
                        ck(v100_sm70_memcpy_h2d(sc.idx_sel.ptr, host_sel.as_ptr() as *const c_void, DSA_TOPK * 4, st), "dsa_bs_h2d")?;
                        let q_i = (sc.dsa_q.ptr as *const u8).add(i * 1024 * 2) as *const c_void;
                        let k_i = (sc.dsa_k.ptr as *const u8).add(i * 256 * 2) as *const c_void;
                        let v_i = (sc.dsa_v.ptr as *const u8).add(i * 256 * 2) as *const c_void;
                        let o_i = (sc.dsa_o.ptr as *mut u8).add(i * 1024 * 2) as *mut c_void;
                        let kc_s = (d.k_cache.ptr as *mut u8).add(sl * max_seq * 256 * 2) as *mut c_void;
                        let vc_s = (d.v_cache.ptr as *mut u8).add(sl * max_seq * 256 * 2) as *mut c_void;
                        ck(v100_sm70_ml5_mqa_nope_sparse_f16(
                            q_i, k_i, v_i, kc_s, vc_s, sc.idx_sel.as_i32(), o_i,
                            1, pos_u as i32, max_seq as i32, DSA_TOPK as i32, 4, 256, sm_scale, st,
                        ), "dsa_bs_mqa")?;
                    }
                } else {
                    let mut max_kv = 0usize;
                    for &p in positions {
                        if p >= 0 {
                            let kv = (p as usize).saturating_add(1).min(max_seq);
                            if kv > max_kv { max_kv = kv; }
                        }
                    }
                    let k_stride = max_kv.max(1);
                    let sub_cap = (sc.idx_scores_elems / k_stride).clamp(1, b_u);
                    let mut off = 0usize;
                    while off < b_u {
                        let sub_b = (b_u - off).min(sub_cap);
                        let iq_ptr = (sc.idx_q.ptr as *const u8).add(off * DSA_IDX_HEADS * DSA_IDX_DIM * 2) as *const c_void;
                        let iw_ptr = sc.idx_w.as_f32().add(off * DSA_IDX_HEADS);
                        let sl_ptr = sc.d_batch_slots.as_i32().add(off);
                        let pos_ptr = sc.d_batch_pos.as_i32().add(off);
                        let sel_ptr = sc.idx_sel.as_i32_mut().add(off * DSA_TOPK);
                        ck(v100_sm70_ml5_dsa_indexer_score_batch_f16(
                            iq_ptr, iw_ptr, d.ik_fp4.as_u8(), d.ik_sc.as_u8(),
                            sc.idx_scores.as_f32_mut(), sl_ptr, pos_ptr,
                            sub_b as i32, DSA_IDX_HEADS as i32, DSA_IDX_DIM as i32,
                            max_seq as i32, max_slots as i32, k_stride as i32, DSA_TOPK as i32, st,
                        ), "dsa_bs_score_batch")?;
                        ck(v100_sm70_ml5_dsa_topk_causal_batch_f32(
                            sc.idx_scores.as_f32(), sel_ptr, pos_ptr,
                            sub_b as i32, k_stride as i32, max_seq as i32, DSA_TOPK as i32, 1, st,
                        ), "dsa_bs_topk_batch")?;
                        off += sub_b;
                    }
                    ck(v100_sm70_ml5_mqa_nope_sparse_batch_f16(
                        sc.dsa_q.ptr, d.k_cache.ptr, d.v_cache.ptr,
                        sc.idx_sel.as_i32(), sc.dsa_o.ptr,
                        sc.d_batch_slots.as_i32(), sc.d_batch_pos.as_i32(),
                        b, max_seq as i32, max_slots as i32, DSA_TOPK as i32,
                        4, 256, sm_scale, DSA_TOPK as i32,
                        sc.idx_scores.as_f32_mut(), sc.idx_scores_elems * 4, st,
                    ), "dsa_bs_mqa_batch")?;
                }
            }
            let wo_dst = p2p_send_buf(ar, sc, sc.u_att.ptr);
            d.wo.forward_f16(sc.dsa_o.ptr, wo_dst, b, st, "dsa_b_wo")?;
        }
        let wo_dst = p2p_send_buf(ar, sc, sc.u_att.ptr);
        do_allreduce_f16(bus, sc, rank, 0, wo_dst, b_u * 3072, st, ar)
    }

    /// Lossless batched sampling or greedy selection from sc.logits_f32 [b, vocab_local].
    fn sample_batch_from_logits(
        rm: &RankModel,
        bus: &SharedPeerBus,
        b: usize,
        samplings: &[SamplingParams],
        min_ps: &[f32],
        rngs: &mut [u64],
    ) -> Result<Vec<i32>, String> {
        let st = rm.stream.raw;
        let sc = &rm.sc;
        let all_greedy = samplings.iter().all(|s| s.temperature <= 0.0);
        if all_greedy {
            let mut ids = vec![0i32; b];
            let mut vals = vec![f32::NEG_INFINITY; b];
            unsafe {
                ck(v100_sm70_mg_argmax_batch_f32(sc.logits_f32.as_f32(), b as i32, rm.vocab_local as i32, sc.top64_ids.as_i32_mut(), sc.top64_vals.as_f32_mut(), st), "b_argmax")?;
                ck(v100_sm70_memcpy_d2h(ids.as_mut_ptr() as *mut c_void, sc.top64_ids.ptr, b * 4, st), "b_arg_id")?;
                ck(v100_sm70_memcpy_d2h(vals.as_mut_ptr() as *mut c_void, sc.top64_vals.ptr, b * 4, st), "b_arg_val")?;
                ck(v100_sm70_stream_sync(st), "b_arg_sync")?;
            }
            let mut pairs = Vec::with_capacity(b);
            for i in 0..b {
                pairs.push((ids[i] + rm.vocab_start as i32, vals[i]));
            }
            { bus.cands.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = pairs; }
            bus.sync.step_barrier()?;
            if rm.rank == 0 {
                let all_r = bus.cands.lock().unwrap_or_else(|e| e.into_inner());
                let mut winners = Vec::with_capacity(b);
                for i in 0..b {
                    let mut best = (NEMOCHONK_EOS_ID, f32::NEG_INFINITY);
                    let mut has = false;
                    for r in 0..4usize {
                        if let Some(&(id, v)) = all_r[r].get(i) {
                            if !v.is_nan() && (!has || v > best.1 || (v == best.1 && id < best.0)) {
                                best = (id, v);
                                has = true;
                            }
                        }
                    }
                    winners.push(best.0);
                }
                *bus.batch_tokens.lock().unwrap_or_else(|e| e.into_inner()) = winners;
            }
            bus.sync.step_barrier()?;
            return Ok(bus.batch_tokens.lock().unwrap_or_else(|e| e.into_inner()).clone());
        }
        // Mixed / sampling batch: GPU top64 per row, lossless full-vocab fallback only for flat full-vocab rows
        let k_req = rm.vocab_local.min(64);
        let mut ids_all = vec![0i32; b * k_req];
        let mut vals_all = vec![f32::NEG_INFINITY; b * k_req];
        unsafe {
            for i in 0..b {
                let row_l = sc.logits_f32.as_f32().add(i * rm.vocab_local);
                let row_i = sc.top64_ids.as_i32_mut().add(i * k_req);
                let row_v = sc.top64_vals.as_f32_mut().add(i * k_req);
                if samplings[i].temperature <= 0.0 {
                    ck(v100_sm70_ml5_argmax_f32(row_l, rm.vocab_local as i32, row_i, row_v, st), "bm_arg")?;
                } else {
                    ck(v100_sm70_ml5_topk64_f32(row_l, rm.vocab_local as i32, k_req as i32, row_i, row_v, st), "bm_tk64")?;
                }
            }
            ck(v100_sm70_memcpy_d2h(ids_all.as_mut_ptr() as *mut c_void, sc.top64_ids.ptr, b * k_req * 4, st), "bm_d2h_i")?;
            ck(v100_sm70_memcpy_d2h(vals_all.as_mut_ptr() as *mut c_void, sc.top64_vals.ptr, b * k_req * 4, st), "bm_d2h_v")?;
            ck(v100_sm70_stream_sync(st), "bm_sync")?;
        }
        let mut per_row: Vec<Vec<(i32, f32)>> = Vec::with_capacity(b);
        for i in 0..b {
            if samplings[i].temperature <= 0.0 {
                let id0 = ids_all[i * k_req];
                let v0 = vals_all[i * k_req];
                per_row.push(vec![(if id0 >= 0 { id0 + rm.vocab_start as i32 } else { -1 }, v0)]);
            } else {
                let mut v = Vec::with_capacity(k_req);
                for j in 0..k_req {
                    let id = ids_all[i * k_req + j];
                    let val = vals_all[i * k_req + j];
                    v.push((if id >= 0 { id + rm.vocab_start as i32 } else { -1 }, val));
                }
                per_row.push(v);
            }
        }
        { bus.slot_cands.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = per_row; }
        bus.sync.step_barrier()?;
        let mut need_full_rows: Vec<usize> = Vec::new();
        {
            let all_r = bus.slot_cands.lock().unwrap_or_else(|e| e.into_inner());
            for i in 0..b {
                let sp = &samplings[i];
                let mp = min_ps[i];
                let use_full = sp.temperature > 0.0 && (sp.top_k == 0 || sp.top_k > 64);
                if use_full {
                    let shards_i: Vec<Vec<(i32, f32)>> = (0..4).map(|r| all_r[r][i].clone()).collect();
                    let covered = mp > 0.0 && mp.is_finite() && sp.temperature.is_finite()
                        && nemochonk_min_p_top64_covers(&shards_i, rm.vocab_local, sp.temperature, mp).is_some();
                    if !covered {
                        need_full_rows.push(i);
                    }
                }
            }
        }
        let mut winners = if rm.rank == 0 { vec![NEMOCHONK_EOS_ID; b] } else { Vec::new() };
        if rm.rank == 0 {
            let all_r = bus.slot_cands.lock().unwrap_or_else(|e| e.into_inner());
            for i in 0..b {
                if need_full_rows.contains(&i) { continue; }
                let sp = &samplings[i];
                let mp = min_ps[i];
                if sp.temperature <= 0.0 {
                    let mut best = (NEMOCHONK_EOS_ID, f32::NEG_INFINITY);
                    let mut has = false;
                    for r in 0..4usize {
                        if let Some(&(id, v)) = all_r[r][i].first() {
                            if id >= 0 && !v.is_nan() && (!has || v > best.1 || (v == best.1 && id < best.0)) {
                                best = (id, v);
                                has = true;
                            }
                        }
                    }
                    winners[i] = best.0;
                } else if sp.top_k == 0 || sp.top_k > 64 {
                    let shards_i: Vec<Vec<(i32, f32)>> = (0..4).map(|r| all_r[r][i].clone()).collect();
                    let min_logit = nemochonk_min_p_top64_covers(&shards_i, rm.vocab_local, sp.temperature, mp).unwrap();
                    winners[i] = sample_from_top64_with_min_p(&shards_i, sp, min_logit, &mut rngs[i]);
                } else {
                    let mut all = Vec::with_capacity(256);
                    for r in 0..4usize {
                        for &(id, val) in &all_r[r][i] {
                            if id >= 0 { all.push((id, val)); }
                        }
                    }
                    all.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    if sp.top_k > 0 && all.len() > sp.top_k { all.truncate(sp.top_k); }
                    let filt = apply_min_p_filter(&all, sp.temperature, mp);
                    winners[i] = sample_from_candidates(&filt, sp, &mut rngs[i]);
                }
            }
        }
        for &row_idx in &need_full_rows {
            let mut shard = {
                let mut g = bus.full_shards.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut g[rm.rank])
            };
            if shard.len() != rm.vocab_local { shard.resize(rm.vocab_local, 0.0f32); }
            unsafe {
                let row_ptr = sc.logits_f32.as_f32().add(row_idx * rm.vocab_local) as *const c_void;
                ck(v100_sm70_memcpy_d2h(shard.as_mut_ptr() as *mut c_void, row_ptr, rm.vocab_local * 4, st), "bm_full_d2h")?;
                ck(v100_sm70_stream_sync(st), "bm_full_sync")?;
            }
            { bus.full_shards.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = shard; }
            bus.sync.step_barrier()?;
            if rm.rank == 0 {
                let shards = bus.full_shards.lock().unwrap_or_else(|e| e.into_inner());
                let mut full = Vec::with_capacity(rm.vocab_local * 4);
                for sh in shards.iter() { full.extend_from_slice(sh); }
                winners[row_idx] = sample_from_full_logits(&full, &samplings[row_idx], min_ps[row_idx], &mut rngs[row_idx]);
            }
            bus.sync.step_barrier()?;
        }
        if rm.rank == 0 {
            *bus.batch_tokens.lock().unwrap_or_else(|e| e.into_inner()) = winners;
            *bus.batch_rngs.lock().unwrap_or_else(|e| e.into_inner()) = rngs.to_vec();
        }
        bus.sync.step_barrier()?;
        let out_rngs = bus.batch_rngs.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if out_rngs.len() == rngs.len() { rngs.copy_from_slice(&out_rngs); }
        Ok(bus.batch_tokens.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Lossless T>0 MTP-3 target verification for M = 1 + n_d (deterministic draft -> exact target marginal).
    fn forward_verify_sampling_mtp(
        rm: &RankModel,
        cfg: &NemoChonkConfig,
        bus: &SharedPeerBus,
        tok_ids: &[i32],
        drafts: &[i32],
        pos_start: usize,
        sampling: &SamplingParams,
        min_p: f32,
        rng: &mut u64,
    ) -> Result<(usize, i32), String> {
        let m_v = tok_ids.len();
        let st = rm.stream.raw;
        let sc = &rm.sc;
        run_backbone_layers(rm, cfg, bus, 0, tok_ids, m_v, pos_start, true)?;
        unsafe {
            ck(v100_sm70_ml5_wide_read_rmsnorm_f16(
                sc.x_state_f32.as_f32(), rm.readout_logit.as_f32(), rm.final_norm.ptr,
                sc.h_final.ptr, m_v as i32, 3072, cfg.norm_eps, st,
            ), "ver_s_final")?;
            if rm.mtp_pre_norm {
                ck(v100_sm70_ml5_wide_read_rmsnorm_f16(
                    sc.x_state_f32.as_f32(), rm.readout_logit.as_f32(), std::ptr::null(),
                    sc.mtp_raw_h.ptr, m_v as i32, 3072, cfg.norm_eps, st,
                ), "ver_s_raw")?;
            }
            rm.output_w.forward_f32(sc.h_final.ptr, sc.logits_f32.as_f32_mut(), m_v as i32, 1.0f32, 0.0f32, st, "ver_s_lm")?;
        }
        let k_req = rm.vocab_local.min(64);
        let mut ids_all = vec![0i32; m_v * k_req];
        let mut vals_all = vec![f32::NEG_INFINITY; m_v * k_req];
        unsafe {
            for i in 0..m_v {
                let row_l = sc.logits_f32.as_f32().add(i * rm.vocab_local);
                let row_i = sc.top64_ids.as_i32_mut().add(i * k_req);
                let row_v = sc.top64_vals.as_f32_mut().add(i * k_req);
                ck(v100_sm70_ml5_topk64_f32(row_l, rm.vocab_local as i32, k_req as i32, row_i, row_v, st), "ver_s_tk64")?;
            }
            ck(v100_sm70_memcpy_d2h(ids_all.as_mut_ptr() as *mut c_void, sc.top64_ids.ptr, m_v * k_req * 4, st), "ver_s_d2h_i")?;
            ck(v100_sm70_memcpy_d2h(vals_all.as_mut_ptr() as *mut c_void, sc.top64_vals.ptr, m_v * k_req * 4, st), "ver_s_d2h_v")?;
            let used_ll8b = m_v <= MAX_MTP_VERIFY && rm.graph_enabled && bus.p2p_all_ok;
            let used_p2p = !used_ll8b && bus.p2p_all_ok;
            let mut to_cnt = 0u32;
            let mut p2p_to = 0u32;
            if used_ll8b {
                ck(v100_sm70_memcpy_d2h(&mut to_cnt as *mut u32 as *mut c_void, sc.d_ll8b_timeouts.ptr, 4, st), "ver_s_to")?;
            } else if used_p2p {
                ck(v100_sm70_memcpy_d2h(&mut p2p_to as *mut u32 as *mut c_void, sc.d_p2p_timeout.ptr, 4, st), "ver_s_p2p_to")?;
            }
            ck(v100_sm70_stream_sync(st), "ver_s_sync")?;
            if used_ll8b { rm.check_ll8b_timeout_val(to_cnt)?; }
            if used_p2p && p2p_to != 0 {
                let msg = format!("rank {} P2pGpu 배리어 타임아웃 (ver_s, count={})", rm.rank, p2p_to);
                bus.sync.fail_engine(msg.clone());
                return Err(msg);
            }
        }
        let mut per_row: Vec<Vec<(i32, f32)>> = Vec::with_capacity(m_v);
        for i in 0..m_v {
            let mut v = Vec::with_capacity(k_req);
            for j in 0..k_req {
                let id = ids_all[i * k_req + j];
                v.push((if id >= 0 { id + rm.vocab_start as i32 } else { -1 }, vals_all[i * k_req + j]));
            }
            per_row.push(v);
        }
        { bus.slot_cands.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = per_row; }
        bus.sync.step_barrier()?;
        let use_full = sampling.top_k == 0 || sampling.top_k > 64;
        let mut need_full_rows: Vec<usize> = Vec::new();
        if use_full {
            let all_r = bus.slot_cands.lock().unwrap_or_else(|e| e.into_inner());
            for i in 0..m_v {
                let shards_i: Vec<Vec<(i32, f32)>> = (0..4).map(|r| all_r[r][i].clone()).collect();
                let covered = min_p > 0.0 && min_p.is_finite() && sampling.temperature.is_finite()
                    && nemochonk_min_p_top64_covers(&shards_i, rm.vocab_local, sampling.temperature, min_p).is_some();
                if !covered {
                    need_full_rows.push(i);
                }
            }
        }
        let mut cands_per_pos: Vec<Vec<(i32, f32)>> = if rm.rank == 0 { vec![Vec::new(); m_v] } else { Vec::new() };
        if rm.rank == 0 {
            let all_r = bus.slot_cands.lock().unwrap_or_else(|e| e.into_inner());
            for i in 0..m_v {
                if need_full_rows.contains(&i) { continue; }
                let mut all = Vec::with_capacity(256);
                for r in 0..4usize {
                    for &(id, val) in &all_r[r][i] {
                        if id >= 0 { all.push((id, val)); }
                    }
                }
                cands_per_pos[i] = all;
            }
        }
        for &row_idx in &need_full_rows {
            let mut shard = {
                let mut g = bus.full_shards.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut g[rm.rank])
            };
            if shard.len() != rm.vocab_local { shard.resize(rm.vocab_local, 0.0f32); }
            unsafe {
                let row_ptr = sc.logits_f32.as_f32().add(row_idx * rm.vocab_local) as *const c_void;
                ck(v100_sm70_memcpy_d2h(shard.as_mut_ptr() as *mut c_void, row_ptr, rm.vocab_local * 4, st), "ver_s_fd2h")?;
                ck(v100_sm70_stream_sync(st), "ver_s_fsync")?;
            }
            { bus.full_shards.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = shard; }
            bus.sync.step_barrier()?;
            if rm.rank == 0 {
                let shards = bus.full_shards.lock().unwrap_or_else(|e| e.into_inner());
                let mut all = Vec::with_capacity(rm.vocab_local * 4);
                let mut base = 0i32;
                for sh in shards.iter() {
                    for (j, &val) in sh.iter().enumerate() {
                        if !val.is_nan() {
                            all.push((base + j as i32, val));
                        }
                    }
                    base += sh.len() as i32;
                }
                cands_per_pos[row_idx] = all;
            }
            bus.sync.step_barrier()?;
        }
        if rm.rank == 0 {
            let (n_acc, bonus) = crate::sampling::verify_deterministic_draft_rejection(
                drafts, &cands_per_pos, sampling, min_p, NEMOCHONK_EOS_ID, rng,
            );
            *bus.mtp_verify_res.lock().unwrap_or_else(|e| e.into_inner()) = (n_acc, bonus);
        }
        bus.sync.step_barrier()?;
        Ok(*bus.mtp_verify_res.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn forward_decode_batch(
        rm: &RankModel,
        cfg: &NemoChonkConfig,
        bus: &SharedPeerBus,
        slot_ids: &[i32],
        positions: &[i32],
        tok_ids: &[i32],
        samplings: &[SamplingParams],
        min_ps: &[f32],
        rngs: &mut [u64],
    ) -> Result<Vec<i32>, String> {
        let b = slot_ids.len();
        let bi = b as i32;
        let st = rm.stream.raw;
        let sc = &rm.sc;
        unsafe {
            ck(v100_sm70_set_device(rm.dev_id), "bdec_set_dev")?;
            ck(v100_sm70_memcpy_h2d(sc.d_tok_ids.ptr, tok_ids.as_ptr() as *const c_void, b * 4, st), "bdec_tok_h2d")?;
            ck(v100_sm70_memcpy_h2d(sc.d_batch_slots.ptr, slot_ids.as_ptr() as *const c_void, b * 4, st), "bdec_sl_h2d")?;
            ck(v100_sm70_memcpy_h2d(sc.d_batch_pos.ptr, positions.as_ptr() as *const c_void, b * 4, st), "bdec_pos_h2d")?;
        }
        if let Some(ref h_emb) = rm.tok_emb_host {
            upload_host_emb_f16(rm, h_emb, tok_ids, sc.emb_f16.ptr, st)?;
        }
        let mut seq_off = 0u32;
        let send_ptrs = *bus.p2p_send_ptrs.lock().unwrap_or_else(|e| e.into_inner());
        let use_ll8b = b <= MAX_MTP_VERIFY && rm.graph_enabled && bus.p2p_all_ok;
        let use_p2p_gpu = !use_ll8b && bus.p2p_all_ok;
        let mut p2p_base = 0u32;
        if use_ll8b {
            let ar_cnt = backbone_ar_count(&rm.layers);
            let _ = prepare_ll8b_base_seq(rm, bus, ar_cnt)?;
        } else if use_p2p_gpu {
            let ar_cnt = backbone_ar_count(&rm.layers);
            p2p_base = prepare_p2p_base_seq(rm, bus, ar_cnt)?;
        }
        let mut ar = if use_ll8b {
            ArMode::Ll8b { seq_off: &mut seq_off, d_base_seq: sc.d_ll8b_base_seq.ptr as *const u32 }
        } else if use_p2p_gpu {
            ArMode::P2pGpu { base_seq: p2p_base, seq_off: &mut seq_off, d_base_seq: sc.d_p2p_base_seq.ptr as *const u32, send_ptrs }
        } else {
            ArMode::HostSync
        };
        unsafe {
            if let Some(ref te) = rm.tok_emb {
                ck(v100_sm70_ml5_embed_lookup_f16(sc.d_tok_ids.as_i32(), te.ptr, sc.emb_f16.ptr, bi, 3072, rm.vocab_size as i32, st), "bdec_emb")?;
            }
            ck(v100_sm70_ml5_wide_init_f16_to_f32(sc.emb_f16.ptr, sc.x_state_f32.as_f32_mut(), bi, 3072, st), "bdec_winit")?;
        }
        for layer in &rm.layers {
            match layer {
                LayerDev::Dense(d) => {
                    unsafe {
                        ck(v100_sm70_ml5_wide_read_rmsnorm_f16(sc.x_state_f32.as_f32(), d.ffn_conn.read_logit.as_f32(), d.ffn_norm.ptr, sc.x_ffn.ptr, bi, 3072, cfg.norm_eps, st), "bd_read")?;
                        if let Some(w_ptr) = d.w1.fp16_ptr().filter(|_| bi <= 4) {
                            ck(v100_sm70_ml5_f16_gemv_crelu2_f16(sc.x_ffn.ptr, w_ptr, sc.dense_act.ptr, bi, 3072, 3072, cfg.clamped_relu2_scale, st), "bd_w1a")?;
                        } else {
                            d.w1.forward_f16(sc.x_ffn.ptr, sc.dense_h.ptr, bi, st, "bd_w1")?;
                            ck(v100_sm70_ml5_clamped_relu2_f16(sc.dense_h.ptr, sc.dense_act.ptr, (b as i64) * 3072, cfg.clamped_relu2_scale, st), "bd_act")?;
                        }
                        let ar_buf = p2p_send_buf(&ar, sc, sc.u_att.ptr);
                        d.w2.forward_f16(sc.dense_act.ptr, ar_buf, bi, st, "bd_w2")?;
                    }
                    let ar_buf = p2p_send_buf(&ar, sc, sc.u_att.ptr);
                    let dense_red = do_allreduce_f16(bus, sc, rm.rank, 0, ar_buf, b * 3072, st, &mut ar)?;
                    unsafe {
                        ck(v100_sm70_ml5_wide_write_f16(sc.x_state_f32.as_f32_mut(), dense_red, d.ffn_conn.write_logit.as_f32(), d.ffn_conn.ret_logit.as_f32(), cfg.max_forget, bi, 3072, st), "bd_write")?;
                    }
                }
                LayerDev::GdpOnly(g) => {
                    unsafe { ck(v100_sm70_ml5_wide_read_rmsnorm_f16(sc.x_state_f32.as_f32(), g.att_conn.read_logit.as_f32(), g.att_norm.ptr, sc.x_att.ptr, bi, 3072, cfg.norm_eps, st), "bg_read")?; }
                    let att_red = run_gdp_block_batch(g, sc, bus, rm.rank, bi, rm.max_slots as i32, cfg.norm_eps, st, &mut ar)?;
                    unsafe { ck(v100_sm70_ml5_wide_write_f16(sc.x_state_f32.as_f32_mut(), att_red, g.att_conn.write_logit.as_f32(), g.att_conn.ret_logit.as_f32(), cfg.max_forget, bi, 3072, st), "bg_write")?; }
                }
                LayerDev::GdpMoe(g, lm) => {
                    unsafe {
                        ck(v100_sm70_ml5_wide_read2_rmsnorm_f16(
                            sc.x_state_f32.as_f32(),
                            g.att_conn.read_logit.as_f32(), g.att_norm.ptr, sc.x_att.ptr,
                            lm.sc_read_logit.as_f32(), lm.sc_norm.ptr, sc.x_sc.ptr,
                            bi, 3072, cfg.norm_eps, st,
                        ), "bgm_rd2")?;
                    }
                    let att_red = run_gdp_block_batch(g, sc, bus, rm.rank, bi, rm.max_slots as i32, cfg.norm_eps, st, &mut ar)?;
                    unsafe {
                        ck(v100_sm70_ml5_wide_write_read_rmsnorm_f16(
                            sc.x_state_f32.as_f32_mut(), att_red,
                            g.att_conn.write_logit.as_f32(), g.att_conn.ret_logit.as_f32(), cfg.max_forget,
                            lm.ffn_conn.read_logit.as_f32(), lm.ffn_norm.ptr, sc.x_ffn.ptr,
                            bi, 3072, cfg.norm_eps, st,
                        ), "bgm_wrrd")?;
                    }
                    run_latent_moe_block(lm, sc, bus, rm.rank, bi, cfg, st, &mut ar)?;
                }
                LayerDev::DsaMoe(d, lm) => {
                    unsafe {
                        ck(v100_sm70_ml5_wide_read2_rmsnorm_f16(
                            sc.x_state_f32.as_f32(),
                            d.att_conn.read_logit.as_f32(), d.att_norm.ptr, sc.x_att.ptr,
                            lm.sc_read_logit.as_f32(), lm.sc_norm.ptr, sc.x_sc.ptr,
                            bi, 3072, cfg.norm_eps, st,
                        ), "bdm_rd2")?;
                    }
                    let att_red = run_dsa_core_batch(&d.core, sc, bus, rm.rank, slot_ids, positions, rm.max_seq, rm.max_slots, st, &mut ar)?;
                    unsafe {
                        ck(v100_sm70_ml5_wide_write_read_rmsnorm_f16(
                            sc.x_state_f32.as_f32_mut(), att_red,
                            d.att_conn.write_logit.as_f32(), d.att_conn.ret_logit.as_f32(), cfg.max_forget,
                            lm.ffn_conn.read_logit.as_f32(), lm.ffn_norm.ptr, sc.x_ffn.ptr,
                            bi, 3072, cfg.norm_eps, st,
                        ), "bdm_wrrd")?;
                    }
                    run_latent_moe_block(lm, sc, bus, rm.rank, bi, cfg, st, &mut ar)?;
                }
            }
        }
        unsafe {
            ck(v100_sm70_ml5_wide_read_rmsnorm_f16(
                sc.x_state_f32.as_f32(), rm.readout_logit.as_f32(), rm.final_norm.ptr,
                sc.h_final.ptr, bi, 3072, cfg.norm_eps, st,
            ), "bdec_final")?;
            rm.output_w.forward_f32(sc.h_final.ptr, sc.logits_f32.as_f32_mut(), bi, 1.0f32, 0.0f32, st, "bdec_lm")?;
        }
        let toks = sample_batch_from_logits(rm, bus, b, samplings, min_ps, rngs)?;
        if use_ll8b {
            if let Err(e) = rm.check_ll8b_timeouts() { bus.sync.fail_engine(e.clone()); return Err(e); }
        } else if use_p2p_gpu {
            if let Err(e) = rm.check_p2p_timeout() { bus.sync.fail_engine(e.clone()); return Err(e); }
        }
        Ok(toks)
    }

    pub enum StreamEv {
        Token { id: i32, text: String },
        Done { finish_reason: &'static str, prompt_tokens: usize, completion_tokens: usize, prefill_ms: u64, decode_ms: u64, spec_steps: usize, spec_emitted_tokens: usize },
        Error(String),
    }

    struct GenJob {
        prompt_ids: Vec<i32>,
        vis_embeds: Arc<Vec<u16>>,
        vis_spans: Vec<(usize, u64)>,
        max_new: usize,
        sampling: SamplingParams,
        min_p: f32,
        stop: Vec<String>,
        cancelled: Arc<AtomicBool>,
        tx: std::sync::mpsc::Sender<StreamEv>,
    }

    pub struct NemoTp4Engine {
        job_tx: Option<std::sync::mpsc::SyncSender<GenJob>>,
        bus: Arc<SharedPeerBus>,
        handles: Vec<JoinHandle<()>>,
        pub tok: Arc<TekkenTokenizer>,
        pub vision: Option<Arc<NemoVisionTower>>,
        pub max_seq: usize,
        pub max_slots: usize,
        pub has_mtp: bool,
    }

    impl Drop for NemoTp4Engine {
        fn drop(&mut self) {
            self.job_tx.take();
            self.bus.sync.shutdown();
            for h in self.handles.drain(..) {
                let _ = h.join();
            }
        }
    }

    impl NemoTp4Engine {
        pub fn is_healthy(&self) -> bool {
            !self.bus.sync.is_engine_failed()
        }

        pub fn prefix_metrics(&self) -> NemoPrefixMetrics {
            self.bus.prefix_cache.lock().unwrap_or_else(|e| e.into_inner()).metrics()
        }
        pub fn kv_pressure_stats(&self) -> (usize, usize, usize) {
            let blk = crate::runtime::paged_kv::KV_PAGE_SIZE;
            let tot_blk = (self.max_slots * self.max_seq) / blk;
            let used_blk = self.bus.used_kv_blocks.load(Ordering::Relaxed);
            let free_blk = tot_blk.saturating_sub(used_blk);
            let pend_pf = self.bus.pending_prefill_tokens.load(Ordering::Relaxed);
            (free_blk, tot_blk, pend_pf)
        }

        pub fn batch_stats(&self) -> (usize, usize, u64) {
            (
                self.bus.active_slots.load(Ordering::Relaxed),
                self.bus.queued_requests.load(Ordering::Relaxed),
                self.bus.total_requests.load(Ordering::Relaxed),
            )
        }
        pub fn mtp_stats(&self) -> (u64, u64, u64) {
            (
                self.bus.mtp_accepted.load(Ordering::Relaxed),
                self.bus.mtp_proposed.load(Ordering::Relaxed),
                self.bus.mtp_steps.load(Ordering::Relaxed),
            )
        }

        pub fn start(model_dir: &Path, gpu_ids: [i32; 4], max_seq: usize) -> Result<Self, String> {
            if max_seq == 0 {
                return Err("max_seq는 1 이상이어야 합니다".to_string());
            }
            if max_seq > 1_048_576 {
                return Err(format!("유효하지 않은 max_seq={} (허용 범위: 1..=1048576)", max_seq));
            }
            if max_seq > DSA_TOPK {
                eprintln!("[NemoChonk Phase 1B] max_seq={} > {}: 2048 이하 밀집 MQA, 초과 구간 8층 DSA Indexer Top-{} 희소 MQA 활성화", max_seq, DSA_TOPK, DSA_TOPK);
            }
            let t0 = Instant::now();
            let cfg = Arc::new(NemoChonkConfig::from_model_dir(model_dir)?);
            cfg.validate_95b_phase1a()?;
            let idx = Arc::new(NemoChonkWeightsIndex::open_dir(model_dir)?);
            let tok = Arc::new(TekkenTokenizer::from_tekken_json_file(&model_dir.join("tekken.json"))?);
            // 1회 4스레드 병렬 BF16->FP16 임베딩 로드 후 4개 GPU 상주 (적재 완료 즉시 호스트 버퍼 해제)
            let tok_emb_host: Arc<Vec<u16>> = {
                let vocab = cfg.vocab_size;
                let dim = cfg.dim;
                let per = (vocab + 3) / 4;
                let mut parts: Vec<JoinHandle<Result<Vec<u16>, String>>> = Vec::with_capacity(4);
                for t in 0..4usize {
                    let rs_row = t * per;
                    let rc = (vocab.saturating_sub(rs_row)).min(per);
                    let idx_p = Arc::clone(&idx);
                    parts.push(std::thread::spawn(move || {
                        if rc == 0 { Ok(Vec::new()) } else { idx_p.read_bf16_as_f16_rows("tok_embeddings.weight", rs_row, rc, dim) }
                    }));
                }
                let mut full = Vec::with_capacity(vocab * dim);
                for h in parts {
                    let v = h.join().map_err(|_| "tok_embeddings 병렬 로드 패닉".to_string())??;
                    full.extend_from_slice(&v);
                }
                Arc::new(full)
            };

            let mut p2p_all_ok = true;
            for i in 0..4 {
                for j in 0..4 {
                    if i != j {
                        let rc = unsafe { v100_sm70_mg_p2p_nvlink_ok(gpu_ids[i], gpu_ids[j]) };
                        if rc != 0 {
                            p2p_all_ok = false;
                        }
                    }
                }
            }
            eprintln!(
                "[NemoChonk Phase 2] 4xGPU P2P 1-커널 AllReduce={} | 3-Depth MTP env={} | CUDA Graph+LL8B={}",
                p2p_all_ok, nemochonk_mtp_enabled_from_env(), nemochonk_graph_enabled_from_env()
            );

            let bus = Arc::new(SharedPeerBus::new(gpu_ids, p2p_all_ok));
            let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<GenJob>(MAX_QUEUE_DEPTH);
            let shared_job: Arc<Mutex<Option<Arc<GenJob>>>> = Arc::new(Mutex::new(None));
            let job_rx_r0 = Arc::new(Mutex::new(Some(job_rx)));

            // [P1-01, P1-02] 채널 + Condvar 게이트 기반 데드락-프리 초기화·4랭크 통신모드 합의 및 핸들 회수
            let (init_tx, init_rx) = std::sync::mpsc::channel::<(usize, Result<(bool, usize, bool), String>)>();
            let (ll8b_tx, ll8b_rx) = std::sync::mpsc::channel::<(usize, Result<(), String>)>();
            let start_gate: Arc<(Mutex<Option<(bool, bool, usize)>>, Condvar)> = Arc::new((Mutex::new(None), Condvar::new()));
            let mut handles: Vec<JoinHandle<()>> = Vec::with_capacity(4);

            for rank in 0..4usize {
                let cfg_c = Arc::clone(&cfg);
                let idx_c = Arc::clone(&idx);
                let tok_c = Arc::clone(&tok);
                let emb_c = Arc::clone(&tok_emb_host);
                let bus_c = Arc::clone(&bus);
                let sj = Arc::clone(&shared_job);
                let itx = init_tx.clone();
                let ltx = ll8b_tx.clone();
                let gate = Arc::clone(&start_gate);
                let rx_opt = if rank == 0 { job_rx_r0.lock().unwrap().take() } else { None };
                let dev_id = gpu_ids[rank];

                match std::thread::Builder::new().name(format!("ml5-tp4-r{}", rank)).spawn(move || {
                    let mut guard = WorkerPanicGuard { bus: Arc::clone(&bus_c), rank, clean_exit: false };
                    let mut rm = match RankModel::load(&cfg_c, &idx_c, emb_c, rank, dev_id, max_seq) {
                        Ok(m) => {
                            let _ = itx.send((rank, Ok((m.graph_enabled, m.avail_slots, m.mtp.is_some()))));
                            drop(itx);
                            m
                        }
                        Err(e) => {
                            let _ = itx.send((rank, Err(format!("rank {} 로드 실패: {}", rank, e))));
                            drop(itx);
                            guard.clean_exit = true;
                            return;
                        }
                    };
                    let (proceed, agreed_graph, agreed_slots) = {
                        let (lk, cv) = &*gate;
                        let mut g = lk.lock().unwrap_or_else(|e| e.into_inner());
                        while g.is_none() {
                            g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
                        }
                        g.unwrap_or((false, false, 1))
                    };
                    if !proceed {
                        guard.clean_exit = true;
                        return;
                    }
                    if rm.graph_enabled != agreed_graph {
                        eprintln!("[NemoChonk TP4] rank {} 전역 합의 반영: graph_enabled {} -> {}", rank, rm.graph_enabled, agreed_graph);
                        rm.graph_enabled = agreed_graph;
                    }
                    let mut qguard = WorkerQuiesceGuard {
                        bus: Arc::clone(&bus_c),
                        rank,
                        dev_id: rm.dev_id,
                        stream_raw: rm.stream.raw,
                        clean_exit: false,
                    };

                    let pool_res = rm.allocate_slot_pools(agreed_slots);
                    {
                        bus_c.ll8b_inboxes.lock().unwrap_or_else(|e| e.into_inner())[rank] = rm.sc.d_ll8b_inbox.ptr as u64;
                        bus_c.p2p_bars.lock().unwrap_or_else(|e| e.into_inner())[rank] = rm.sc.d_p2p_bar.ptr as u64;
                        let mut sp = bus_c.p2p_send_ptrs.lock().unwrap_or_else(|e| e.into_inner());
                        sp[0][rank] = rm.sc.p2p_send[0].ptr as usize;
                        sp[1][rank] = rm.sc.p2p_send[1].ptr as usize;
                    }
                    let ll8b_res: Result<(), String> = pool_res
                        .and_then(|_| bus_c.sync.step_barrier())
                        .and_then(|_| rm.upload_ll8b_peer_ptrs(&bus_c))
                        .and_then(|_| rm.upload_p2p_bar_ptrs(&bus_c));
                    if let Err(ref e) = ll8b_res {
                        bus_c.sync.fail_engine(format!("rank {} 초기화 실패: {}", rank, e));
                    }
                    let agree_res = bus_c.sync.step_barrier();
                    let final_ll8b = ll8b_res.and(agree_res);
                    let _ = ltx.send((rank, final_ll8b.clone()));
                    drop(ltx);
                    if final_ll8b.is_err() {
                        qguard.clean_exit = true;
                        guard.clean_exit = true;
                        return;
                    }
                    let _ = sj;
                    run_continuous_worker(&rm, &cfg_c, &tok_c, &bus_c, rx_opt);
                    qguard.clean_exit = true;
                    guard.clean_exit = true;
                }) {
                    Ok(h) => handles.push(h),
                    Err(e) => {
                        // 이미 생성된 워커들을 안전 종료 후 회수
                        let (lk, cv) = &*start_gate;
                        *lk.lock().unwrap_or_else(|e| e.into_inner()) = Some((false, false, 1));
                        cv.notify_all();
                        drop(init_tx);
                        drop(ll8b_tx);
                        for h in handles { let _ = h.join(); }
                        return Err(format!("워커 스레드 생성 실패 (rank {}): {}", rank, e));
                    }
                }
            }
            drop(init_tx);
            drop(ll8b_tx);

            let mut first_err: Option<String> = None;
            let mut rank_graph_flags = [false; 4];
            let mut min_avail_slots = MAX_BATCH;
            let mut has_mtp = true;
            for _ in 0..4usize {
                match init_rx.recv() {
                    Ok((r, Ok((ge, av, mtp_ok)))) => {
                        if r < 4 { rank_graph_flags[r] = ge; }
                        min_avail_slots = min_avail_slots.min(av);
                        has_mtp = has_mtp && mtp_ok;
                    }
                    Ok((_r, Err(e))) => {
                        if first_err.is_none() { first_err = Some(e); }
                    }
                    Err(_) => {
                        if first_err.is_none() {
                            first_err = Some("워커 스레드가 초기화 중 비정상 종료(패닉)했습니다".to_string());
                        }
                        break;
                    }
                }
            }
            if let Some(err) = first_err {
                let (lk, cv) = &*start_gate;
                *lk.lock().unwrap_or_else(|e| e.into_inner()) = Some((false, false, 1));
                cv.notify_all();
                for h in handles { let _ = h.join(); }
                return Err(err);
            }
            let agreed_graph = rank_graph_flags.iter().all(|&b| b);
            if !agreed_graph && rank_graph_flags.iter().any(|&b| b) {
                eprintln!("[NemoChonk TP4] 4랭크 비대칭 폴백 감지 ({:?}) -> 전 랭크 Eager 통신 경로 통일", rank_graph_flags);
            }
            let agreed_slots = match nemochonk_max_slots_from_env() {
                Some(req) => {
                    if req > min_avail_slots {
                        eprintln!("[NemoChonk TP4] LUCY_NEMOCHONK_MAX_SLOTS={} > 가용 VRAM 상한 {} -> {}로 안전 제한", req, min_avail_slots, min_avail_slots);
                    }
                    req.min(min_avail_slots).clamp(1, MAX_BATCH)
                }
                None => min_avail_slots.clamp(1, MAX_BATCH),
            };
            {
                let (lk, cv) = &*start_gate;
                *lk.lock().unwrap_or_else(|e| e.into_inner()) = Some((true, agreed_graph, agreed_slots));
                cv.notify_all();
            }
            // [P2-4] 4랭크 LL8B 인박스 포인터 업로드 및 합의 완료 확인 후에만 start() 성공 반환
            let mut ll8b_err: Option<String> = None;
            for _ in 0..4usize {
                match ll8b_rx.recv() {
                    Ok((_r, Ok(()))) => {}
                    Ok((_r, Err(e))) => {
                        if ll8b_err.is_none() { ll8b_err = Some(e); }
                    }
                    Err(_) => {
                        if ll8b_err.is_none() {
                            ll8b_err = Some("워커 스레드가 LL8B 초기화 중 비정상 종료했습니다".to_string());
                        }
                        break;
                    }
                }
            }
            if let Some(err) = ll8b_err {
                bus.sync.fail_engine(err.clone());
                for h in handles { let _ = h.join(); }
                return Err(err);
            }
            let vision = match NemoVisionTower::load(&idx, gpu_ids[0], nemo_vision_mode_from_env()) {
                Ok(v) => v.map(Arc::new),
                Err(e) => {
                    eprintln!("[NemoChonk-95B] Pixtral 비전 타워 로드 경고(텍스트 전용 폴백): {}", e);
                    None
                }
            };
            let vis_str = match &vision {
                Some(v) => if v.stream_mode { "stream(0MiB)" } else { "vram(3.11GiB)" },
                None => "off",
            };
            eprintln!(
                "[NemoChonk-95B TP4/EP4] 4xGPU {:?} 적재 완료 ({:.1}s | max_seq={} | max_slots={} | vision={} | p2p={} | pinned_ar={} | mtp={})",
                gpu_ids, t0.elapsed().as_secs_f64(), max_seq, agreed_slots, vis_str, p2p_all_ok, bus.pinned_ar.is_some(), has_mtp
            );
            Ok(Self { job_tx: Some(job_tx), bus, handles, tok, vision, max_seq, max_slots: agreed_slots, has_mtp })
        }

        pub fn vision_mode_str(&self) -> &'static str {
            match &self.vision {
                Some(v) => if v.stream_mode { "stream" } else { "vram" },
                None => "off",
            }
        }

        pub fn submit(
            &self,
            prompt_ids: Vec<i32>,
            max_new: usize,
            sampling: SamplingParams,
            min_p: f32,
            stop: Vec<String>,
        ) -> Result<(std::sync::mpsc::Receiver<StreamEv>, Arc<AtomicBool>), String> {
            self.submit_mm(prompt_ids, Arc::new(Vec::new()), Vec::new(), max_new, sampling, min_p, stop)
        }

        #[allow(clippy::too_many_arguments)]
        pub fn submit_mm(
            &self,
            prompt_ids: Vec<i32>,
            vis_embeds: Arc<Vec<u16>>,
            vis_spans: Vec<(usize, u64)>,
            max_new: usize,
            sampling: SamplingParams,
            min_p: f32,
            stop: Vec<String>,
        ) -> Result<(std::sync::mpsc::Receiver<StreamEv>, Arc<AtomicBool>), String> {
            if self.bus.sync.is_engine_failed() {
                return Err(self.bus.sync.fatal_error().unwrap_or_else(|| "엔진이 비정상 상태입니다".to_string()));
            }
            let tx_q = self.job_tx.as_ref().ok_or_else(|| "추론 엔진이 종료 중입니다".to_string())?;
            let (tx, rx) = std::sync::mpsc::channel();
            let cancelled = Arc::new(AtomicBool::new(false));
            tx_q.try_send(GenJob { prompt_ids, vis_embeds, vis_spans, max_new, sampling, min_p, stop, cancelled: Arc::clone(&cancelled), tx })
                .map_err(|e| match e {
                    std::sync::mpsc::TrySendError::Full(_) => format!("추론 대기열이 가득 찼습니다 (최대 {}건)", MAX_QUEUE_DEPTH),
                    std::sync::mpsc::TrySendError::Disconnected(_) => "추론 워커가 종료되었습니다".to_string(),
                })?;
            Ok((rx, cancelled))
        }
    }

    struct ActiveSlot {
        job: Arc<GenJob>,
        total_pf: usize,
        prefill_ms: u64,
        t_dec: Instant,
        pos: usize,
        next_tok: i32,
        max_steps: usize,
        gen_count: usize,
        spec_steps: usize,
        spec_emitted_tokens: usize,
        finish_reason: &'static str,
        pending_bytes: Vec<u8>,
        stop_matcher: NemoStopMatcher,
        rng: u64,
        mtp_valid: bool,
    }

    impl ActiveSlot {
        fn emit_tokens(&mut self, tok: &TekkenTokenizer, toks: &[i32]) -> bool {
            for &tid in toks {
                if tid == NEMOCHONK_EOS_ID || self.job.cancelled.load(Ordering::Acquire) {
                    self.finish_reason = "stop";
                    return true;
                }
                let piece = tok.decode_token_incremental(tid, &mut self.pending_bytes, true);
                let (emit, hit) = self.stop_matcher.push(&piece);
                if !emit.is_empty() || tid == NEMOCHONK_THINK_START_ID || tid == NEMOCHONK_THINK_END_ID {
                    if self.job.tx.send(StreamEv::Token { id: tid, text: emit }).is_err() {
                        self.job.cancelled.store(true, Ordering::Release);
                        self.finish_reason = "stop";
                        return true;
                    }
                }
                self.gen_count += 1;
                if hit {
                    self.finish_reason = "stop";
                    return true;
                }
                if self.gen_count >= self.max_steps {
                    self.finish_reason = "length";
                    return true;
                }
            }
            false
        }

        fn finish_and_send_done(&mut self) {
            if !self.job.cancelled.load(Ordering::Acquire) {
                let tail_utf8 = TekkenTokenizer::flush_incremental_utf8(&mut self.pending_bytes);
                if !tail_utf8.is_empty() {
                    let (emit, _hit) = self.stop_matcher.push(&tail_utf8);
                    if !emit.is_empty() {
                        let _ = self.job.tx.send(StreamEv::Token { id: -1, text: emit });
                    }
                }
                let tail_stop = self.stop_matcher.flush();
                if !tail_stop.is_empty() {
                    let _ = self.job.tx.send(StreamEv::Token { id: -1, text: tail_stop });
                }
                let _ = self.job.tx.send(StreamEv::Done {
                    finish_reason: self.finish_reason,
                    prompt_tokens: self.total_pf,
                    completion_tokens: self.gen_count,
                    prefill_ms: self.prefill_ms,
                    decode_ms: self.t_dec.elapsed().as_millis() as u64,
                    spec_steps: self.spec_steps,
                    spec_emitted_tokens: self.spec_emitted_tokens,
                });
            }
        }
    }

    fn prefill_job_in_slot(
        rm: &RankModel,
        cfg: &NemoChonkConfig,
        bus: &SharedPeerBus,
        slot: usize,
        job: &GenJob,
        use_mtp: bool,
        rng: &mut u64,
    ) -> Result<(bool, i32, u64), String> {
        if job.prompt_ids.is_empty() {
            return Err("프롬프트 토큰이 비어 있습니다".to_string());
        }
        if job.prompt_ids.len() >= rm.max_seq {
            return Err(format!("프롬프트 길이({}) >= max_seq({})", job.prompt_ids.len(), rm.max_seq));
        }
        for &tid in &job.prompt_ids {
            if tid < 0 || (tid as usize) >= cfg.vocab_size {
                return Err(format!("토큰 ID 범위 초과: {} (vocab={})", tid, cfg.vocab_size));
            }
        }
        struct PrefixBusCleanupGuard<'a> { rank: usize, bus: &'a SharedPeerBus }
        impl Drop for PrefixBusCleanupGuard<'_> {
            fn drop(&mut self) {
                if self.rank == 0 {
                    *self.bus.prefix_restore.lock().unwrap_or_else(|e| e.into_inner()) = None;
                    *self.bus.prefix_save_flag.lock().unwrap_or_else(|e| e.into_inner()) = false;
                    *self.bus.prefix_save_dsa.lock().unwrap_or_else(|e| e.into_inner()) = Vec::new();
                }
                self.bus.prefix_save_gdp.lock().unwrap_or_else(|e| e.into_inner())[self.rank] = Vec::new();
            }
        }
        let _pguard = PrefixBusCleanupGuard { rank: rm.rank, bus };
        let t_pf = Instant::now();
        let total_pf = job.prompt_ids.len();
        let eff_mtp = use_mtp && slot == 0 && rm.mtp.is_some() && cfg.mtp_depth > 0;

        if rm.rank == 0 {
            let found = bus.prefix_cache.lock().unwrap_or_else(|e| e.into_inner()).lookup_longest_mm(&job.prompt_ids, &job.vis_spans, eff_mtp);
            *bus.prefix_restore.lock().unwrap_or_else(|e| e.into_inner()) = found;
        }
        bus.sync.step_barrier()?;
        let restore_entry = bus.prefix_restore.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut pos = if let Some(ref entry) = restore_entry {
            rm.restore_prefix_rank_state(slot, entry, eff_mtp)?;
            entry.tokens.len()
        } else {
            rm.reset_slot_state(slot)?;
            0usize
        };
        bus.sync.step_barrier()?;
        if rm.rank == 0 {
            *bus.prefix_restore.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }

        let mut next_tok = NEMOCHONK_EOS_ID;
        while pos < total_pf {
            if rm.rank == 0 {
                let flag = if job.cancelled.load(Ordering::Acquire) { -2 } else { 0 };
                *bus.stop_state.lock().unwrap_or_else(|e| e.into_inner()) = (flag, 0);
            }
            bus.sync.step_barrier()?;
            let cancel_flag = bus.stop_state.lock().unwrap_or_else(|e| e.into_inner()).0 == -2;
            bus.sync.step_barrier()?;
            if cancel_flag {
                return Ok((true, NEMOCHONK_EOS_ID, t_pf.elapsed().as_millis() as u64));
            }
            let eff_pf_chunk = bus.switchboard.prefill_chunk_tokens.clamp(1, MAX_PREFILL_CHUNK);
            let chunk_len = (total_pf - pos).min(eff_pf_chunk);
            let pos_after = pos + chunk_len;
            let want_logits = pos_after == total_pf;
            let chunk_toks = &job.prompt_ids[pos..pos_after];
            let mut vis_rows: Vec<i32> = Vec::new();
            let vis_slice: Option<(&[i32], &[u16])> = if !job.vis_embeds.is_empty() {
                for (li, &tid) in chunk_toks.iter().enumerate() {
                    if tid == NC_IMG_TOKEN_ID {
                        vis_rows.push(li as i32);
                    }
                }
                if vis_rows.is_empty() {
                    None
                } else {
                    let off = job.prompt_ids[..pos].iter().filter(|&&t| t == NC_IMG_TOKEN_ID).count();
                    let s0 = off * 3072;
                    let s1 = (off + vis_rows.len()) * 3072;
                    if s1 <= job.vis_embeds.len() {
                        Some((vis_rows.as_slice(), &job.vis_embeds[s0..s1]))
                    } else {
                        return Err(format!("NC vision embed OOB: {} > {}", s1, job.vis_embeds.len()));
                    }
                }
            } else {
                None
            };
            if let Some(t) = forward_chunk_vis(rm, cfg, bus, slot, chunk_toks, chunk_len, pos, want_logits, eff_mtp, vis_slice, &job.sampling, job.min_p, rng)? {
                next_tok = t;
            }
            if eff_mtp {
                if let Some(ref mtp) = rm.mtp {
                    let st = rm.stream.raw;
                    let sc = &rm.sc;
                    if pos > 0 {
                        run_mtp_kv_update_only(mtp, sc, cfg, sc.emb_f16.ptr, sc.mtp_prev_h.ptr, 1, (pos - 1) as i32, rm.max_seq as i32, st)?;
                    }
                    let mtp_h_base = if rm.mtp_pre_norm { sc.mtp_raw_h.ptr } else { sc.h_final.ptr };
                    if chunk_len > 1 {
                        let n_inner = chunk_len - 1;
                        let emb_plus1 = unsafe { (sc.emb_f16.ptr as *const u8).add(3072 * 2) as *const c_void };
                        run_mtp_kv_update_only(mtp, sc, cfg, emb_plus1, mtp_h_base, n_inner as i32, pos as i32, rm.max_seq as i32, st)?;
                    }
                    unsafe {
                        let src_last = (mtp_h_base as *const u8).add((chunk_len - 1) * 3072 * 2) as *const c_void;
                        ck(v100_sm70_ml5_memcpy_d2d(sc.mtp_prev_h.ptr, src_last, 3072 * 2, st), "mtp_pf_prevh")?;
                    }
                }
            }
            let ckpt_stride = bus.switchboard.prefix_ckpt_stride.max(128);
            let tier_stride = if pos_after <= 4096 { ckpt_stride } else if pos_after <= 16384 { 1024 } else { 4096 };
            let is_periodic = pos_after < total_pf && pos_after >= ckpt_stride && (pos / tier_stride) < (pos_after / tier_stride);
            let is_penultimate = !want_logits && (total_pf - pos_after) <= eff_pf_chunk && pos_after >= 128;
            let want_save = (want_logits && total_pf >= 128) || is_penultimate || is_periodic;
            if want_save {
                if rm.rank == 0 {
                    let est = rm.estimate_prefix_snapshot_bytes(pos_after, eff_mtp);
                    let do_save = bus.prefix_cache.lock().unwrap_or_else(|e| e.into_inner()).should_save_mm(&job.prompt_ids[..pos_after], &job.vis_spans, eff_mtp, est);
                    *bus.prefix_save_flag.lock().unwrap_or_else(|e| e.into_inner()) = do_save;
                }
                bus.sync.step_barrier()?;
                let do_save = *bus.prefix_save_flag.lock().unwrap_or_else(|e| e.into_inner());
                if do_save {
                    let (gdp_b, dsa_b) = rm.capture_prefix_rank_state(slot, pos_after, rm.rank == 0, eff_mtp)?;
                    bus.prefix_save_gdp.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = gdp_b;
                    if rm.rank == 0 {
                        *bus.prefix_save_dsa.lock().unwrap_or_else(|e| e.into_inner()) = dsa_b;
                    }
                    bus.sync.step_barrier()?;
                    if rm.rank == 0 {
                        let gdps = std::mem::replace(
                            &mut *bus.prefix_save_gdp.lock().unwrap_or_else(|e| e.into_inner()),
                            [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
                        );
                        let dsa = std::mem::take(&mut *bus.prefix_save_dsa.lock().unwrap_or_else(|e| e.into_inner()));
                        bus.prefix_cache.lock().unwrap_or_else(|e| e.into_inner()).insert_mm(
                            job.prompt_ids[..pos_after].to_vec(), job.vis_spans.clone(), eff_mtp, gdps, dsa,
                        );
                    }
                    bus.sync.step_barrier()?;
                }
            }
            pos = pos_after;
        }
        Ok((false, next_tok, t_pf.elapsed().as_millis() as u64))
    }

    fn run_single_mtp_step(
        rm: &RankModel,
        cfg: &NemoChonkConfig,
        bus: &SharedPeerBus,
        cur_tok: i32,
        pos: usize,
        rem: usize,
        sampling: &SamplingParams,
        min_p: f32,
        rng: &mut u64,
    ) -> Result<(Vec<i32>, usize, i32), String> {
        let mtp = rm.mtp.as_ref().ok_or_else(|| "MTP 미적재".to_string())?;
        let st = rm.stream.raw;
        let sc = &rm.sc;
        let greedy = sampling.temperature <= 0.0;
        let depth = cfg.mtp_depth.min(MAX_MTP_DEPTH).min(rem - 1).min(rm.max_seq - pos - 1);
        let mut mega_done: Option<(Vec<i32>, usize, usize, i32)> = None;
        if greedy && depth == MAX_MTP_DEPTH && pos >= 1 && pos + MAX_MTP_VERIFY <= DSA_TOPK && rm.graph_enabled && rm.tok_emb.is_some() && bus.p2p_all_ok {
            let gopt = ensure_graph_slot(4, rm, bus, |ar_cnt| {
                let mut seq_off = 0u32;
                let mut ar = ArMode::Ll8b { seq_off: &mut seq_off, d_base_seq: sc.d_ll8b_base_seq.ptr as *const u32 };
                unsafe {
                    ck(v100_sm70_ml5_memcpy_d2d(sc.mtp_step_h.ptr, sc.mtp_prev_h.ptr, 3072 * 2, st), "gmega_init_h")?;
                }
                for d in 0..MAX_MTP_DEPTH {
                    unsafe {
                        let d_in = sc.d_tok_ids.as_i32().add(d);
                        let d_out = sc.d_tok_ids.as_i32_mut().add(d + 1);
                        let d_pos_d = sc.d_pos_mtp.as_i32().add(d);
                        ck(v100_sm70_ml5_embed_lookup_f16(d_in, rm.tok_emb.as_ref().expect("graph requires gpu tok_emb").ptr, sc.mtp_emb.ptr, 1, 3072, rm.vocab_size as i32, st), "gmega_d_emb")?;
                        run_mtp_forward(mtp, sc, bus, rm.rank, cfg, sc.mtp_emb.ptr, sc.mtp_step_h.ptr, 1, 0, Some(d_pos_d), rm.max_seq as i32, st, &mut ar)?;
                        rm.output_w.forward_f32(sc.mtp_out.ptr, sc.logits_f32.as_f32_mut(), 1, 1.0f32, 0.0f32, st, "gmega_d_lm")?;
                        ck(v100_sm70_ml5_argmax_f32(sc.logits_f32.as_f32(), rm.vocab_local as i32, sc.top64_ids.as_i32_mut(), sc.top64_vals.as_f32_mut(), st), "gmega_d_arg")?;
                        do_ll8b_argmax4(rm, sc.top64_ids.as_i32(), sc.top64_vals.as_f32(), d_out, 1, st, &mut ar)?;
                        if d + 1 < MAX_MTP_DEPTH {
                            ck(v100_sm70_ml5_memcpy_d2d(sc.mtp_step_h.ptr, sc.mtp_out.ptr, 3072 * 2, st), "gmega_step_h")?;
                        }
                    }
                }
                let d_pos_ver = unsafe { sc.d_pos_mtp.as_i32().add(3) };
                run_backbone_layers_gpu(rm, cfg, bus, 0, MAX_MTP_VERIFY, 0, Some(d_pos_ver), true, &mut ar)?;
                unsafe {
                    ck(v100_sm70_ml5_wide_read_rmsnorm_f16(
                        sc.x_state_f32.as_f32(), rm.readout_logit.as_f32(), rm.final_norm.ptr,
                        sc.h_final.ptr, MAX_MTP_VERIFY as i32, 3072, cfg.norm_eps, st,
                    ), "gmega_v_final")?;
                    if rm.mtp_pre_norm {
                        ck(v100_sm70_ml5_wide_read_rmsnorm_f16(
                            sc.x_state_f32.as_f32(), rm.readout_logit.as_f32(), std::ptr::null(),
                            sc.mtp_raw_h.ptr, MAX_MTP_VERIFY as i32, 3072, cfg.norm_eps, st,
                        ), "gmega_v_raw")?;
                    }
                    rm.output_w.forward_f32(sc.h_final.ptr, sc.logits_f32.as_f32_mut(), MAX_MTP_VERIFY as i32, 1.0f32, 0.0f32, st, "gmega_v_lm")?;
                    for i in 0..MAX_MTP_VERIFY {
                        let row_logits = sc.logits_f32.as_f32().add(i * rm.vocab_local);
                        ck(v100_sm70_ml5_argmax_f32(row_logits, rm.vocab_local as i32, sc.top64_ids.as_i32_mut().add(i), sc.top64_vals.as_f32_mut().add(i), st), "gmega_v_arg")?;
                    }
                }
                do_ll8b_argmax4(rm, sc.top64_ids.as_i32(), sc.top64_vals.as_f32(), sc.d_verify_toks.as_i32_mut(), MAX_MTP_VERIFY as i32, st, &mut ar)?;
                *ar_cnt = seq_off;
                Ok(())
            })?;
            if let Some((exec, ar_cnt)) = gopt {
                let pos_arr = [(pos - 1) as i32, pos as i32, (pos + 1) as i32, pos as i32];
                let mut d_buf = [0i32; MAX_MTP_DEPTH];
                let mut v_buf = [0i32; MAX_MTP_VERIFY];
                let mut to_cnt = 0u32;
                unsafe {
                    ck(v100_sm70_set_device(rm.dev_id), "gmega_set_dev")?;
                    ck(v100_sm70_memcpy_h2d(sc.d_tok_ids.ptr, &cur_tok as *const i32 as *const c_void, 4, st), "gmega_tok_h2d")?;
                    ck(v100_sm70_memcpy_h2d(sc.d_pos_mtp.ptr, pos_arr.as_ptr() as *const c_void, 16, st), "gmega_pos_h2d")?;
                }
                let _ = prepare_ll8b_base_seq(rm, bus, ar_cnt)?;
                unsafe {
                    ck(v100_sm70_q4_graph_launch(exec, st), "gmega_launch")?;
                    ck(v100_sm70_memcpy_d2h(d_buf.as_mut_ptr() as *mut c_void, (sc.d_tok_ids.ptr as *const u8).add(4) as *const c_void, MAX_MTP_DEPTH * 4, st), "gmega_d_d2h")?;
                    ck(v100_sm70_memcpy_d2h(v_buf.as_mut_ptr() as *mut c_void, sc.d_verify_toks.ptr, MAX_MTP_VERIFY * 4, st), "gmega_v_d2h")?;
                    ck(v100_sm70_memcpy_d2h(&mut to_cnt as *mut u32 as *mut c_void, sc.d_ll8b_timeouts.ptr, 4, st), "gmega_to_d2h")?;
                    ck(v100_sm70_stream_sync(st), "gmega_sync")?;
                }
                rm.check_ll8b_timeout_val(to_cnt)?;
                let eff_nd = d_buf.iter().position(|&t| t == NEMOCHONK_EOS_ID).map(|i| i + 1).unwrap_or(MAX_MTP_DEPTH);
                let (n_acc, bonus_tok) = verify_greedy_mtp_draft(&d_buf[..eff_nd], &v_buf[..=eff_nd]);
                mega_done = Some((d_buf[..eff_nd].to_vec(), MAX_MTP_DEPTH, n_acc, bonus_tok));
            }
        }
        let (drafts, gdp_ran_steps, n_acc, bonus_tok) = if let Some(res) = mega_done {
            res
        } else {
            let mut drafts = Vec::with_capacity(depth);
            let mut tok_in = cur_tok;
            unsafe {
                ck(v100_sm70_ml5_memcpy_d2d(sc.mtp_step_h.ptr, sc.mtp_prev_h.ptr, 3072 * 2, st), "mtp_init_step_h")?;
            }
            for d in 0..depth {
                let pos_d = pos - 1 + d;
                let mut d_tok_opt: Option<i32> = None;
                if pos_d + 1 <= DSA_TOPK && rm.graph_enabled && bus.p2p_all_ok {
                    let gopt = ensure_graph_slot(3, rm, bus, |ar_cnt| {
                        let mut seq_off = 0u32;
                        let mut ar = ArMode::Ll8b { seq_off: &mut seq_off, d_base_seq: sc.d_ll8b_base_seq.ptr as *const u32 };
                        if let Some(ref te) = rm.tok_emb {
                            unsafe {
                                ck(v100_sm70_ml5_embed_lookup_f16(sc.d_tok_ids.as_i32(), te.ptr, sc.mtp_emb.ptr, 1, 3072, rm.vocab_size as i32, st), "g_mtp_emb")?;
                            }
                        }
                        run_mtp_forward(mtp, sc, bus, rm.rank, cfg, sc.mtp_emb.ptr, sc.mtp_step_h.ptr, 1, 0, Some(sc.d_pos.as_i32()), rm.max_seq as i32, st, &mut ar)?;
                        unsafe {
                            rm.output_w.forward_f32(sc.mtp_out.ptr, sc.logits_f32.as_f32_mut(), 1, 1.0f32, 0.0f32, st, "g_mtp_lm")?;
                            ck(v100_sm70_ml5_argmax_f32(sc.logits_f32.as_f32(), rm.vocab_local as i32, sc.top64_ids.as_i32_mut(), sc.top64_vals.as_f32_mut(), st), "g_mtp_argmax")?;
                            ck(v100_sm70_ml5_memcpy_d2d(sc.mtp_step_h.ptr, sc.mtp_out.ptr, 3072 * 2, st), "g_mtp_step_h")?;
                        }
                        *ar_cnt = seq_off;
                        Ok(())
                    })?;
                    if let Some((exec, ar_cnt)) = gopt {
                        let pos_i32 = pos_d as i32;
                        unsafe {
                            ck(v100_sm70_set_device(rm.dev_id), "gm_set_dev")?;
                            ck(v100_sm70_memcpy_h2d(sc.d_tok_ids.ptr, &tok_in as *const i32 as *const c_void, 4, st), "gm_tok_h2d")?;
                            ck(v100_sm70_memcpy_h2d(sc.d_pos.ptr, &pos_i32 as *const i32 as *const c_void, 4, st), "gm_pos_h2d")?;
                        }
                        if let Some(ref h_emb) = rm.tok_emb_host {
                            upload_host_emb_f16(rm, h_emb, &[tok_in], sc.mtp_emb.ptr, st)?;
                        }
                        let _ = prepare_ll8b_base_seq(rm, bus, ar_cnt)?;
                        unsafe { ck(v100_sm70_q4_graph_launch(exec, st), "gm_launch")?; }
                        d_tok_opt = Some(collect_greedy_batch_winners(rm, bus, 1)?[0]);
                    }
                }
                let d_tok = if let Some(t) = d_tok_opt {
                    t
                } else {
                    if let Some(ref te) = rm.tok_emb {
                        unsafe {
                            ck(v100_sm70_memcpy_h2d(sc.d_tok_ids.ptr, &tok_in as *const i32 as *const c_void, 4, st), "mtp_tok_h2d")?;
                            ck(v100_sm70_ml5_embed_lookup_f16(sc.d_tok_ids.as_i32(), te.ptr, sc.mtp_emb.ptr, 1, 3072, rm.vocab_size as i32, st), "mtp_d_emb")?;
                        }
                    } else if let Some(ref h_emb) = rm.tok_emb_host {
                        upload_host_emb_f16(rm, h_emb, &[tok_in], sc.mtp_emb.ptr, st)?;
                    }
                    if rm.graph_enabled && bus.p2p_all_ok {
                        let _ = prepare_ll8b_base_seq(rm, bus, MTP_AR_COUNT)?;
                        let mut seq_off = 0u32;
                        let mut ar = ArMode::Ll8b { seq_off: &mut seq_off, d_base_seq: sc.d_ll8b_base_seq.ptr as *const u32 };
                        run_mtp_forward(mtp, sc, bus, rm.rank, cfg, sc.mtp_emb.ptr, sc.mtp_step_h.ptr, 1, pos_d as i32, None, rm.max_seq as i32, st, &mut ar)?;
                    } else {
                        let mut ar = ArMode::HostSync;
                        run_mtp_forward(mtp, sc, bus, rm.rank, cfg, sc.mtp_emb.ptr, sc.mtp_step_h.ptr, 1, pos_d as i32, None, rm.max_seq as i32, st, &mut ar)?;
                    }
                    let t = sample_greedy_batch_from_h(rm, bus, sc.mtp_out.ptr, 1)?[0];
                    if d + 1 < depth && t != NEMOCHONK_EOS_ID {
                        unsafe { ck(v100_sm70_ml5_memcpy_d2d(sc.mtp_step_h.ptr, sc.mtp_out.ptr, 3072 * 2, st), "mtp_step_h")?; }
                    }
                    t
                };
                drafts.push(d_tok);
                if d + 1 < depth && d_tok != NEMOCHONK_EOS_ID {
                    tok_in = d_tok;
                } else {
                    break;
                }
            }
            let n_d = drafts.len();
            let mut v_toks = Vec::with_capacity(1 + n_d);
            v_toks.push(cur_tok);
            v_toks.extend_from_slice(&drafts);
            let (n_acc, bonus_tok) = if greedy {
                let target_argmax = forward_verify_batch(rm, cfg, bus, &v_toks, 1 + n_d, pos)?;
                verify_greedy_mtp_draft(&drafts, &target_argmax)
            } else {
                forward_verify_sampling_mtp(rm, cfg, bus, &v_toks, &drafts, pos, sampling, min_p, rng)?
            };
            (drafts, n_d, n_acc, bonus_tok)
        };
        if n_acc < gdp_ran_steps {
            rm.restore_gdp_verify_step(n_acc)?;
        }
        let mtp_h_base = if rm.mtp_pre_norm { sc.mtp_raw_h.ptr } else { sc.h_final.ptr };
        unsafe {
            let src_h = (mtp_h_base as *const u8).add(n_acc * 3072 * 2) as *const c_void;
            ck(v100_sm70_ml5_memcpy_d2d(sc.mtp_prev_h.ptr, src_h, 3072 * 2, st), "mtp_ver_prevh")?;
        }
        if n_acc > 0 {
            if let Some(ref te) = rm.tok_emb {
                unsafe {
                    ck(v100_sm70_memcpy_h2d(sc.d_tok_ids.ptr, drafts.as_ptr() as *const c_void, n_acc * 4, st), "mtp_acc_tok_h2d")?;
                    ck(v100_sm70_ml5_embed_lookup_f16(sc.d_tok_ids.as_i32(), te.ptr, sc.mtp_emb.ptr, n_acc as i32, 3072, rm.vocab_size as i32, st), "mtp_acc_emb")?;
                }
            } else if let Some(ref h_emb) = rm.tok_emb_host {
                upload_host_emb_f16(rm, h_emb, &drafts[..n_acc], sc.mtp_emb.ptr, st)?;
            }
            run_mtp_kv_update_only(mtp, sc, cfg, sc.mtp_emb.ptr, mtp_h_base, n_acc as i32, pos as i32, rm.max_seq as i32, st)?;
        }
        if rm.rank == 0 {
            bus.mtp_proposed.fetch_add(drafts.len() as u64, Ordering::Relaxed);
            bus.mtp_accepted.fetch_add(n_acc as u64, Ordering::Relaxed);
            bus.mtp_steps.fetch_add(1, Ordering::Relaxed);
        }
        Ok((drafts, n_acc, bonus_tok))
    }

    fn run_continuous_worker(
        rm: &RankModel,
        cfg: &NemoChonkConfig,
        tok: &TekkenTokenizer,
        bus: &SharedPeerBus,
        rx_opt: Option<std::sync::mpsc::Receiver<GenJob>>,
    ) {
        let max_slots = rm.max_slots;
        struct PendingPrefill {
            slot: usize,
            job: Arc<GenJob>,
            want_mtp: bool,
            pos: usize,
            rng: u64,
            t_pf: Instant,
        }
        let mut slots: Vec<Option<ActiveSlot>> = (0..max_slots).map(|_| None).collect();
        let mut pending_pf: Option<PendingPrefill> = None;
        let mut consec_pf: usize = 0;
        let mut queue: std::collections::VecDeque<Arc<GenJob>> = std::collections::VecDeque::new();
        let mut rx_closed = false;
        let mut global_rng: u64 = 0x9E37_79B9_7F4A_7C15u64 ^ (rm.rank as u64);

        loop {
            if rm.rank == 0 {
                if let Some(ref rx) = rx_opt {
                    let mut active_cnt = slots.iter().filter(|s| s.is_some()).count();
                    if active_cnt == 0 && pending_pf.is_none() && queue.is_empty() && !rx_closed {
                        bus.active_slots.store(0, Ordering::Relaxed);
                        bus.queued_requests.store(0, Ordering::Relaxed);
                        bus.pending_prefill_tokens.store(0, Ordering::Relaxed);
                        bus.used_kv_blocks.store(0, Ordering::Relaxed);
                        match rx.recv() {
                            Ok(j) => queue.push_back(Arc::new(j)),
                            Err(_) => rx_closed = true,
                        }
                    }
                    if !rx_closed {
                        loop {
                            match rx.try_recv() {
                                Ok(j) => queue.push_back(Arc::new(j)),
                                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                                Err(std::sync::mpsc::TryRecvError::Disconnected) => { rx_closed = true; break; }
                            }
                        }
                    }
                    // Purge cancelled active/prefilling slots before scheduling
                    for sl in slots.iter_mut() {
                        if let Some(ref mut a) = sl {
                            if a.job.cancelled.load(Ordering::Acquire) {
                                a.finish_reason = "stop";
                                *sl = None;
                            }
                        }
                    }
                    if let Some(ref p) = pending_pf {
                        if p.job.cancelled.load(Ordering::Acquire) {
                            pending_pf = None;
                            consec_pf = 0;
                        }
                    }
                    active_cnt = slots.iter().filter(|s| s.is_some()).count();
                    let pf_slot_opt = pending_pf.as_ref().map(|p| p.slot);
                    let kv_blk = crate::runtime::paged_kv::KV_PAGE_SIZE;
                    let used_blks: usize = slots.iter().flatten().map(|a| a.pos.div_ceil(kv_blk)).sum::<usize>()
                        + pending_pf.as_ref().map(|p| p.pos.div_ceil(kv_blk)).unwrap_or(0);
                    let rem_pf_toks: usize = pending_pf.as_ref()
                        .map(|p| p.job.prompt_ids.len().saturating_sub(p.pos))
                        .unwrap_or(0)
                        + queue.iter().map(|j| j.prompt_ids.len()).sum::<usize>();
                    bus.active_slots.store(active_cnt + usize::from(pending_pf.is_some()), Ordering::Relaxed);
                    bus.queued_requests.store(queue.len(), Ordering::Relaxed);
                    bus.pending_prefill_tokens.store(rem_pf_toks, Ordering::Relaxed);
                    bus.used_kv_blocks.store(used_blks, Ordering::Relaxed);

                    let pf_interval = bus.switchboard.prefill_decode_interval.max(1);
                    let ckpt_stride = bus.switchboard.prefix_ckpt_stride.max(128);
                    let free_slot_opt = slots.iter().enumerate().position(|(i, s)| s.is_none() && pf_slot_opt != Some(i));

                    let action = if active_cnt == 0 && pending_pf.is_none() && queue.is_empty() && rx_closed {
                        BatchAction::Shutdown
                    } else if pending_pf.is_some() && (active_cnt == 0 || !bus.switchboard.chunked_prefill || consec_pf < pf_interval) {
                        let p = pending_pf.as_ref().unwrap();
                        let total_pf = p.job.prompt_ids.len();
                        let eff_pf_chunk = bus.switchboard.prefill_chunk_tokens.clamp(1, MAX_PREFILL_CHUNK);
                        let chunk_len = total_pf.saturating_sub(p.pos).min(eff_pf_chunk).max(1);
                        let pos_after = p.pos + chunk_len;
                        let want_logits = pos_after >= total_pf;
                        let tier_stride = if pos_after <= 4096 { ckpt_stride } else if pos_after <= 16384 { 1024 } else { 4096 };
                        let is_periodic = pos_after < total_pf && pos_after >= ckpt_stride && (p.pos / tier_stride) < (pos_after / tier_stride);
                        let is_penultimate = !want_logits && (total_pf - pos_after) <= eff_pf_chunk && pos_after >= 128;
                        let save_ckpt = (want_logits && total_pf >= 128) || is_penultimate || is_periodic;
                        consec_pf += 1;
                        BatchAction::PrefillChunkStep {
                            slot: p.slot,
                            job: Arc::clone(&p.job),
                            pos: p.pos,
                            chunk_len,
                            want_logits,
                            want_mtp: p.want_mtp,
                            save_ckpt,
                            seed_rng: p.rng,
                        }
                    } else if pending_pf.is_none() && free_slot_opt.is_some() && !queue.is_empty() {
                        let free_s = free_slot_opt.unwrap();
                        let job = queue.pop_front().unwrap();
                        bus.total_requests.fetch_add(1, Ordering::Relaxed);
                        bus.queued_requests.store(queue.len(), Ordering::Relaxed);
                        let want_mtp = free_s == 0 && active_cnt == 0 && queue.is_empty() && rm.mtp.is_some() && cfg.mtp_depth > 0;
                        if bus.switchboard.chunked_prefill && active_cnt > 0 && job.prompt_ids.len() > MAX_PREFILL_CHUNK {
                            let rng = if job.sampling.seed != 0 {
                                job.sampling.seed ^ 0xA076_1D64_78BD_642Fu64
                            } else {
                                global_rng = global_rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                                global_rng
                            };
                            pending_pf = Some(PendingPrefill {
                                slot: free_s,
                                job: Arc::clone(&job),
                                want_mtp: false,
                                pos: 0,
                                rng,
                                t_pf: Instant::now(),
                            });
                            consec_pf = 0;
                            BatchAction::PrefillInit { slot: free_s, job, want_mtp: false }
                        } else {
                            BatchAction::AdmitPrefill { slot: free_s, job, want_mtp }
                        }
                    } else if active_cnt == 1 && (queue.is_empty() || pending_pf.is_some()) {
                        // Report #110 live bug fix: sole survivor in ANY slot (not only slot 0!) recovers FastSingle
                        consec_pf = 0;
                        let sole_s = slots.iter().position(|s| s.is_some()).unwrap();
                        let a = slots[sole_s].as_ref().unwrap();
                        let rem = a.max_steps.saturating_sub(a.gen_count);
                        if sole_s == 0 && a.mtp_valid && pending_pf.is_none() && rem >= 2 && a.pos + 1 < rm.max_seq && rm.mtp.is_some() && cfg.mtp_depth > 0 {
                            BatchAction::SingleMtpStep {
                                slot: 0, cur_tok: a.next_tok, pos: a.pos, rem,
                                sampling: a.job.sampling.clone(), min_p: a.job.min_p, seed_rng: a.rng,
                            }
                        } else {
                            BatchAction::SingleM1Step {
                                slot: sole_s, cur_tok: a.next_tok, pos: a.pos,
                                sampling: a.job.sampling.clone(), min_p: a.job.min_p, seed_rng: a.rng,
                            }
                        }
                    } else {
                        consec_pf = 0;
                        let mut slot_ids = Vec::with_capacity(active_cnt);
                        let mut positions = Vec::with_capacity(active_cnt);
                        let mut tok_ids = Vec::with_capacity(active_cnt);
                        let mut samplings = Vec::with_capacity(active_cnt);
                        let mut min_ps = Vec::with_capacity(active_cnt);
                        let mut rngs = Vec::with_capacity(active_cnt);
                        for (idx, sl) in slots.iter_mut().enumerate() {
                            if let Some(ref mut a) = sl {
                                a.mtp_valid = false;
                                slot_ids.push(idx as i32);
                                positions.push(a.pos as i32);
                                tok_ids.push(a.next_tok);
                                samplings.push(a.job.sampling.clone());
                                min_ps.push(a.job.min_p);
                                rngs.push(a.rng);
                            }
                        }
                        BatchAction::BatchedDecode { slot_ids, positions, tok_ids, samplings, min_ps, rngs }
                    };
                    *bus.batch_action.lock().unwrap_or_else(|e| e.into_inner()) = action;
                }
            }
            if bus.sync.step_barrier().is_err() { break; }
            let action = bus.batch_action.lock().unwrap_or_else(|e| e.into_inner()).clone();
            match action {
                BatchAction::Shutdown => break,
                BatchAction::AdmitPrefill { slot, job, want_mtp } => {
                    let mut rng = if job.sampling.seed != 0 {
                        job.sampling.seed ^ 0xA076_1D64_78BD_642Fu64
                    } else {
                        global_rng = global_rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        global_rng
                    };
                    let res = prefill_job_in_slot(rm, cfg, bus, slot, &job, want_mtp, &mut rng);
                    if let Err(ref e) = res {
                        bus.sync.abort_job(format!("rank {}: {}", rm.rank, e));
                    }
                    match bus.sync.end_job_barrier() {
                        Ok(Some(err_msg)) => {
                            if rm.rank == 0 { let _ = job.tx.send(StreamEv::Error(err_msg)); }
                            if !recover_worker_after_err(rm, bus) { break; }
                        }
                        Ok(None) => {
                            if rm.rank == 0 {
                                if let Ok((cancelled, first_tok, prefill_ms)) = res {
                                    if !cancelled {
                                        let total_pf = job.prompt_ids.len();
                                        let max_steps = job.max_new.min(rm.max_seq.saturating_sub(total_pf));
                                        let mut active = ActiveSlot {
                                            job: Arc::clone(&job),
                                            total_pf,
                                            prefill_ms,
                                            t_dec: Instant::now(),
                                            pos: total_pf,
                                            next_tok: first_tok,
                                            max_steps,
                                            gen_count: 0,
                                            spec_steps: 0,
                                            spec_emitted_tokens: 0,
                                            finish_reason: "length",
                                            pending_bytes: Vec::new(),
                                            stop_matcher: NemoStopMatcher::new(job.stop.clone()),
                                            rng,
                                            mtp_valid: want_mtp && slot == 0,
                                        };
                                        let done = if max_steps == 0 {
                                            true
                                        } else {
                                            active.emit_tokens(tok, &[first_tok]) || active.pos >= rm.max_seq
                                        };
                                        if done {
                                            active.finish_and_send_done();
                                        } else {
                                            slots[slot] = Some(active);
                                        }
                                    }
                                }
                            }
                        }
                        Err(fatal) => {
                            if rm.rank == 0 { let _ = job.tx.send(StreamEv::Error(fatal)); }
                            break;
                        }
                    }
                }
                BatchAction::PrefillInit { slot, job, want_mtp } => {
                    let eff_mtp = want_mtp && slot == 0 && rm.mtp.is_some() && cfg.mtp_depth > 0;
                    let init_res: Result<usize, String> = (|| {
                        if job.prompt_ids.is_empty() {
                            return Err("프롬프트 토큰이 비어 있습니다".to_string());
                        }
                        if job.prompt_ids.len() >= rm.max_seq {
                            return Err(format!("프롬프트 길이({}) >= max_seq({})", job.prompt_ids.len(), rm.max_seq));
                        }
                        for &tid in &job.prompt_ids {
                            if tid < 0 || (tid as usize) >= cfg.vocab_size {
                                return Err(format!("토큰 ID 범위 초과: {} (vocab={})", tid, cfg.vocab_size));
                            }
                        }
                        if rm.rank == 0 {
                            let found = bus.prefix_cache.lock().unwrap_or_else(|e| e.into_inner()).lookup_longest_mm(&job.prompt_ids, &job.vis_spans, eff_mtp);
                            *bus.prefix_restore.lock().unwrap_or_else(|e| e.into_inner()) = found;
                        }
                        bus.sync.step_barrier()?;
                        let restore_entry = bus.prefix_restore.lock().unwrap_or_else(|e| e.into_inner()).clone();
                        let start_pos = if let Some(ref entry) = restore_entry {
                            rm.restore_prefix_rank_state(slot, entry, eff_mtp)?;
                            entry.tokens.len()
                        } else {
                            rm.reset_slot_state(slot)?;
                            0usize
                        };
                        bus.sync.step_barrier()?;
                        if rm.rank == 0 {
                            *bus.prefix_restore.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        }
                        Ok(start_pos)
                    })();
                    if let Err(ref e) = init_res {
                        bus.sync.abort_job(format!("rank {}: {}", rm.rank, e));
                    }
                    match bus.sync.end_job_barrier() {
                        Ok(Some(err_msg)) => {
                            if rm.rank == 0 {
                                pending_pf = None;
                                consec_pf = 0;
                                let _ = job.tx.send(StreamEv::Error(err_msg));
                            }
                            if !recover_worker_after_err(rm, bus) { break; }
                        }
                        Ok(None) => {
                            if rm.rank == 0 {
                                if let (Ok(sp), Some(ref mut p)) = (init_res, pending_pf.as_mut()) {
                                    p.pos = sp;
                                }
                            }
                        }
                        Err(fatal) => {
                            if rm.rank == 0 {
                                pending_pf = None;
                                let _ = job.tx.send(StreamEv::Error(fatal));
                            }
                            break;
                        }
                    }
                }
                BatchAction::PrefillChunkStep { slot, job, pos, chunk_len, want_logits, want_mtp, save_ckpt, mut seed_rng } => {
                    let eff_mtp = want_mtp && slot == 0 && rm.mtp.is_some() && cfg.mtp_depth > 0;
                    let pos_after = pos + chunk_len;
                    let chunk_res: Result<Option<i32>, String> = (|| {
                        let chunk_toks = &job.prompt_ids[pos..pos_after];
                        let mut vis_rows: Vec<i32> = Vec::new();
                        let vis_slice: Option<(&[i32], &[u16])> = if !job.vis_embeds.is_empty() {
                            for (li, &tid) in chunk_toks.iter().enumerate() {
                                if tid == NC_IMG_TOKEN_ID { vis_rows.push(li as i32); }
                            }
                            if vis_rows.is_empty() {
                                None
                            } else {
                                let off = job.prompt_ids[..pos].iter().filter(|&&t| t == NC_IMG_TOKEN_ID).count();
                                let s0 = off * 3072;
                                let s1 = (off + vis_rows.len()) * 3072;
                                if s1 <= job.vis_embeds.len() {
                                    Some((vis_rows.as_slice(), &job.vis_embeds[s0..s1]))
                                } else {
                                    return Err(format!("NC vision embed OOB: {} > {}", s1, job.vis_embeds.len()));
                                }
                            }
                        } else {
                            None
                        };
                        let tok_opt = forward_chunk_vis(rm, cfg, bus, slot, chunk_toks, chunk_len, pos, want_logits, eff_mtp, vis_slice, &job.sampling, job.min_p, &mut seed_rng)?;
                        if save_ckpt {
                            if rm.rank == 0 {
                                let est = rm.estimate_prefix_snapshot_bytes(pos_after, eff_mtp);
                                let do_save = bus.prefix_cache.lock().unwrap_or_else(|e| e.into_inner()).should_save_mm(&job.prompt_ids[..pos_after], &job.vis_spans, eff_mtp, est);
                                *bus.prefix_save_flag.lock().unwrap_or_else(|e| e.into_inner()) = do_save;
                            }
                            bus.sync.step_barrier()?;
                            let do_save = *bus.prefix_save_flag.lock().unwrap_or_else(|e| e.into_inner());
                            if do_save {
                                let (gdp_b, dsa_b) = rm.capture_prefix_rank_state(slot, pos_after, rm.rank == 0, eff_mtp)?;
                                bus.prefix_save_gdp.lock().unwrap_or_else(|e| e.into_inner())[rm.rank] = gdp_b;
                                if rm.rank == 0 {
                                    *bus.prefix_save_dsa.lock().unwrap_or_else(|e| e.into_inner()) = dsa_b;
                                }
                                bus.sync.step_barrier()?;
                                if rm.rank == 0 {
                                    let gdps = std::mem::replace(
                                        &mut *bus.prefix_save_gdp.lock().unwrap_or_else(|e| e.into_inner()),
                                        [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
                                    );
                                    let dsa = std::mem::take(&mut *bus.prefix_save_dsa.lock().unwrap_or_else(|e| e.into_inner()));
                                    bus.prefix_cache.lock().unwrap_or_else(|e| e.into_inner()).insert_mm(
                                        job.prompt_ids[..pos_after].to_vec(), job.vis_spans.clone(), eff_mtp, gdps, dsa,
                                    );
                                }
                                bus.sync.step_barrier()?;
                            }
                        }
                        Ok(tok_opt)
                    })();
                    if let Err(ref e) = chunk_res {
                        bus.sync.abort_job(format!("rank {}: {}", rm.rank, e));
                    }
                    match bus.sync.end_job_barrier() {
                        Ok(Some(err_msg)) => {
                            if rm.rank == 0 {
                                pending_pf = None;
                                consec_pf = 0;
                                let _ = job.tx.send(StreamEv::Error(err_msg));
                            }
                            if !recover_worker_after_err(rm, bus) { break; }
                        }
                        Ok(None) => {
                            if rm.rank == 0 {
                                if want_logits {
                                    if let (Ok(tok_opt), Some(p)) = (chunk_res, pending_pf.take()) {
                                        let first_tok = tok_opt.unwrap_or(NEMOCHONK_EOS_ID);
                                        let total_pf = p.job.prompt_ids.len();
                                        let max_steps = p.job.max_new.min(rm.max_seq.saturating_sub(total_pf));
                                        let mut active = ActiveSlot {
                                            job: p.job,
                                            total_pf,
                                            prefill_ms: p.t_pf.elapsed().as_millis() as u64,
                                            t_dec: Instant::now(),
                                            pos: total_pf,
                                            next_tok: first_tok,
                                            max_steps,
                                            gen_count: 0,
                                            spec_steps: 0,
                                            spec_emitted_tokens: 0,
                                            finish_reason: "length",
                                            pending_bytes: Vec::new(),
                                            stop_matcher: NemoStopMatcher::new(job.stop.clone()),
                                            rng: seed_rng,
                                            mtp_valid: false,
                                        };
                                        let done = if max_steps == 0 {
                                            true
                                        } else {
                                            active.emit_tokens(tok, &[first_tok]) || active.pos >= rm.max_seq
                                        };
                                        if done {
                                            active.finish_and_send_done();
                                        } else {
                                            slots[slot] = Some(active);
                                        }
                                        consec_pf = 0;
                                    }
                                } else if let Some(ref mut p) = pending_pf {
                                    p.pos = pos_after;
                                    p.rng = seed_rng;
                                }
                            }
                        }
                        Err(fatal) => {
                            if rm.rank == 0 {
                                pending_pf = None;
                                let _ = job.tx.send(StreamEv::Error(fatal));
                            }
                            break;
                        }
                    }
                }
                BatchAction::SingleMtpStep { slot, cur_tok, pos, rem, sampling, min_p, mut seed_rng } => {
                    let res = run_single_mtp_step(rm, cfg, bus, cur_tok, pos, rem, &sampling, min_p, &mut seed_rng);
                    if let Err(ref e) = res {
                        bus.sync.abort_job(format!("rank {}: {}", rm.rank, e));
                    }
                    match bus.sync.end_job_barrier() {
                        Ok(Some(err_msg)) => {
                            if rm.rank == 0 {
                                if let Some(a) = slots[slot].take() {
                                    let _ = a.job.tx.send(StreamEv::Error(err_msg));
                                }
                            }
                            if !recover_worker_after_err(rm, bus) { break; }
                        }
                        Ok(None) => {
                            if rm.rank == 0 {
                                if let (Ok((drafts, n_acc, bonus_tok)), Some(ref mut a)) = (res, slots[slot].as_mut()) {
                                    a.rng = seed_rng;
                                    a.pos += n_acc + 1;
                                    a.spec_steps += 1;
                                    a.spec_emitted_tokens += n_acc + 1;
                                    let mut emit_vec = Vec::with_capacity(n_acc + 1);
                                    if n_acc > 0 { emit_vec.extend_from_slice(&drafts[..n_acc]); }
                                    emit_vec.push(bonus_tok);
                                    a.next_tok = bonus_tok;
                                    let done = a.emit_tokens(tok, &emit_vec) || a.pos >= rm.max_seq;
                                    if done {
                                        a.finish_and_send_done();
                                        slots[slot] = None;
                                    }
                                }
                            }
                        }
                        Err(fatal) => {
                            if rm.rank == 0 {
                                if let Some(a) = slots[slot].take() {
                                    let _ = a.job.tx.send(StreamEv::Error(fatal));
                                }
                            }
                            break;
                        }
                    }
                }
                BatchAction::SingleM1Step { slot, cur_tok, pos, sampling, min_p, mut seed_rng } => {
                    let tok_arr = [cur_tok];
                    let res = forward_chunk(rm, cfg, bus, slot, &tok_arr, 1, pos, true, false, &sampling, min_p, &mut seed_rng);
                    if let Err(ref e) = res {
                        bus.sync.abort_job(format!("rank {}: {}", rm.rank, e));
                    }
                    match bus.sync.end_job_barrier() {
                        Ok(Some(err_msg)) => {
                            if rm.rank == 0 {
                                if let Some(a) = slots[slot].take() {
                                    let _ = a.job.tx.send(StreamEv::Error(err_msg));
                                }
                            }
                            if !recover_worker_after_err(rm, bus) { break; }
                        }
                        Ok(None) => {
                            if rm.rank == 0 {
                                if let (Ok(tok_opt), Some(ref mut a)) = (res, slots[slot].as_mut()) {
                                    let nt = tok_opt.unwrap_or(NEMOCHONK_EOS_ID);
                                    a.rng = seed_rng;
                                    a.pos += 1;
                                    a.next_tok = nt;
                                    a.mtp_valid = false;
                                    let done = a.emit_tokens(tok, &[nt]) || a.pos >= rm.max_seq;
                                    if done {
                                        a.finish_and_send_done();
                                        slots[slot] = None;
                                    }
                                }
                            }
                        }
                        Err(fatal) => {
                            if rm.rank == 0 {
                                if let Some(a) = slots[slot].take() {
                                    let _ = a.job.tx.send(StreamEv::Error(fatal));
                                }
                            }
                            break;
                        }
                    }
                }
                BatchAction::BatchedDecode { slot_ids, positions, tok_ids, samplings, min_ps, mut rngs } => {
                    let res = forward_decode_batch(rm, cfg, bus, &slot_ids, &positions, &tok_ids, &samplings, &min_ps, &mut rngs);
                    if let Err(ref e) = res {
                        bus.sync.abort_job(format!("rank {}: {}", rm.rank, e));
                    }
                    match bus.sync.end_job_barrier() {
                        Ok(Some(err_msg)) => {
                            if rm.rank == 0 {
                                for &sid in &slot_ids {
                                    if let Some(a) = slots[sid as usize].take() {
                                        let _ = a.job.tx.send(StreamEv::Error(err_msg.clone()));
                                    }
                                }
                            }
                            if !recover_worker_after_err(rm, bus) { break; }
                        }
                        Ok(None) => {
                            if rm.rank == 0 {
                                if let Ok(new_toks) = res {
                                    for (i, &sid) in slot_ids.iter().enumerate() {
                                        let s = sid as usize;
                                        if let Some(ref mut a) = slots[s] {
                                            let nt = new_toks[i];
                                            a.rng = rngs[i];
                                            a.pos += 1;
                                            a.next_tok = nt;
                                            let done = a.emit_tokens(tok, &[nt]) || a.pos >= rm.max_seq;
                                            if done {
                                                a.finish_and_send_done();
                                                slots[s] = None;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Err(fatal) => {
                            if rm.rank == 0 {
                                for &sid in &slot_ids {
                                    if let Some(a) = slots[sid as usize].take() {
                                        let _ = a.job.tx.send(StreamEv::Error(fatal.clone()));
                                    }
                                }
                            }
                            break;
                        }
                    }
                }
            }
        }
        if rm.rank == 0 {
            bus.active_slots.store(0, Ordering::Relaxed);
            bus.queued_requests.store(0, Ordering::Relaxed);
            bus.pending_prefill_tokens.store(0, Ordering::Relaxed);
            bus.used_kv_blocks.store(0, Ordering::Relaxed);
        }
    }

    fn recover_worker_after_err(rm: &RankModel, bus: &SharedPeerBus) -> bool {
        let sync_res = unsafe {
            ck(v100_sm70_set_device(rm.dev_id), "err_rec_set_dev")
                .and_then(|_| ck(v100_sm70_stream_sync(rm.stream.raw), "err_rec_sync"))
        };
        if let Err(se) = sync_res {
            bus.sync.fail_engine(format!("rank {} 오류 복구 스트림 동기화 실패: {}", rm.rank, se));
            return false;
        }
        if bus.sync.step_barrier().is_err() { return false; }
        rm.graphs.borrow_mut().reset_all();
        if let Err(re) = rm.reset_ll8b_state() {
            bus.sync.fail_engine(format!("rank {} LL8B/P2P 상태 재설정 실패: {}", rm.rank, re));
            return false;
        }
        bus.sync.step_barrier().is_ok()
    }

    pub fn run_generate(model_dir: &str, gpu_spec: &str, max_new: usize, prompt: &str) -> Result<(), String> {
        let gpus = parse_gpu_ids4(gpu_spec)?;
        let eng = NemoTp4Engine::start(Path::new(model_dir), gpus, DEFAULT_MAX_SEQ)?;
        let msgs = vec![ChatMessage { role: "user".to_string(), content: prompt.to_string() }];
        let ids = eng.tok.encode_nemochonk_chat(&msgs, Some("high"));
        let sampling = SamplingParams { temperature: 0.0, top_p: 1.0, top_k: 1, seed: 42 };
        let (rx, _cancel) = eng.submit(ids, max_new, sampling, 0.0, Vec::new())?;
        let mut stdout = std::io::stdout();
        let mut got_done = false;
        while let Ok(ev) = rx.recv_timeout(Duration::from_secs(300)) {
            match ev {
                StreamEv::Token { text, .. } => {
                    let _ = stdout.write_all(text.as_bytes());
                    let _ = stdout.flush();
                }
                StreamEv::Done { finish_reason, prompt_tokens, completion_tokens, prefill_ms, decode_ms, .. } => {
                    let tps = if decode_ms > 0 { (completion_tokens as f64) * 1000.0 / (decode_ms as f64) } else { 0.0 };
                    eprintln!(
                        "\n[NemoChonk 완료] reason={} prompt={}tok ({}ms) gen={}tok ({}ms, {:.2} tok/s)",
                        finish_reason, prompt_tokens, prefill_ms, completion_tokens, decode_ms, tps
                    );
                    got_done = true;
                    break;
                }
                StreamEv::Error(e) => return Err(e),
            }
        }
        if !got_done {
            return Err("생성 스트림이 완료 신호 없이 종료되거나 시간 초과되었습니다".to_string());
        }
        Ok(())
    }

    struct NemoTokenStream {
        rx: std::sync::mpsc::Receiver<StreamEv>,
        splitter: NemoThinkSplitter,
    }

    impl crate::serve_http::UnifiedTokenStream for NemoTokenStream {
        fn next_events(
            &mut self,
            timeout: Duration,
        ) -> Result<Vec<crate::serve_http::UnifiedStreamDelta>, crate::serve_http::StreamRecvErr> {
            use crate::serve_http::{StreamRecvErr, UnifiedStreamDelta};
            match self.rx.recv_timeout(timeout) {
                Ok(StreamEv::Token { id, text }) => {
                    let mut out = Vec::new();
                    for ch in self.splitter.push_token(id, &text) {
                        match ch {
                            NemoSplitChunk::Reasoning(s) => {
                                if !s.is_empty() {
                                    out.push(UnifiedStreamDelta::Reasoning(s));
                                }
                            }
                            NemoSplitChunk::Content(s) => {
                                if !s.is_empty() {
                                    out.push(UnifiedStreamDelta::Content(s));
                                }
                            }
                        }
                    }
                    Ok(out)
                }
                Ok(StreamEv::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    spec_steps,
                    spec_emitted_tokens,
                    ..
                }) => {
                    let mut out = Vec::new();
                    for ch in self.splitter.flush_pending() {
                        match ch {
                            NemoSplitChunk::Reasoning(s) => {
                                if !s.is_empty() {
                                    out.push(UnifiedStreamDelta::Reasoning(s));
                                }
                            }
                            NemoSplitChunk::Content(s) => {
                                if !s.is_empty() {
                                    out.push(UnifiedStreamDelta::Content(s));
                                }
                            }
                        }
                    }
                    out.push(UnifiedStreamDelta::Done {
                        prompt_tokens,
                        completion_tokens,
                        finish_reason,
                        spec_steps,
                        spec_emitted_tokens,
                    });
                    Ok(out)
                }
                Ok(StreamEv::Error(e)) => Ok(vec![UnifiedStreamDelta::Error(e)]),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Err(StreamRecvErr::Timeout),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Err(StreamRecvErr::Disconnected),
            }
        }
    }

    struct NemoHttpBackend {
        eng: Arc<NemoTp4Engine>,
        model_name: String,
    }

    impl crate::serve_http::UnifiedHttpBackend for NemoHttpBackend {
        fn model_name(&self) -> &str {
            &self.model_name
        }
        fn max_seq(&self) -> usize {
            self.eng.max_seq
        }
        fn has_vision(&self) -> bool {
            self.eng.vision.is_some()
        }
        fn id_prefix(&self) -> &'static str {
            "ml5"
        }
        fn thread_name(&self) -> &'static str {
            "ml5-http"
        }
        fn is_healthy(&self) -> bool {
            self.eng.is_healthy()
        }
        fn startup_banner(&self, bind_addr: &str) -> String {
            format!(
                "[NemoChonk-95B HTTP] http://{} 대기 중 (model={}, max_seq={})",
                bind_addr, self.model_name, self.eng.max_seq
            )
        }
        fn health_json(&self) -> String {
            let pm = self.eng.prefix_metrics();
            let (active_s, queued_r, total_r) = self.eng.batch_stats();
            let (ma, mp, ms) = self.eng.mtp_stats();
            let (kv_free_blk, kv_tot_blk, pend_pf) = self.eng.kv_pressure_stats();
            let l2_tot = pm.hits + pm.misses;
            let l2_hit_rate = if l2_tot == 0 { 0.0f64 } else { pm.hits as f64 / l2_tot as f64 };
            format!(
                r#"{{"status":"ok","engine":"lucy-nemochonk-95b-tp4","model":"{}","max_seq":{},"max_slots":{},"active_slots":{},"queued_requests":{},"total_requests":{},"kv_free_blocks":{},"kv_total_blocks":{},"pending_prefill_tokens":{},"l2_hit_rate":{:.4},"vision":{},"vision_mode":"{}","mtp_enabled":{},"mtp_stats":{{"accepted":{},"proposed":{},"steps":{}}},"prefix_cache":{{"entries":{},"hits":{},"misses":{},"saved_tokens":{},"evictions":{},"used_bytes":{},"capacity_bytes":{}}}}}"#,
                json_escape(&self.model_name),
                self.eng.max_seq,
                self.eng.max_slots,
                active_s,
                queued_r,
                total_r,
                kv_free_blk,
                kv_tot_blk,
                pend_pf,
                l2_hit_rate,
                self.eng.vision.is_some(),
                self.eng.vision_mode_str(),
                self.eng.has_mtp,
                ma,
                mp,
                ms,
                pm.entries,
                pm.hits,
                pm.misses,
                pm.saved_tokens,
                pm.evictions,
                pm.used_bytes,
                pm.capacity_bytes
            )
        }
        fn start_chat_request(
            &self,
            openai_body: &str,
        ) -> Result<crate::serve_http::UnifiedGenStart, (&'static str, String)> {
            let req = parse_nemochonk_openai_request(openai_body, &self.model_name)
                .map_err(|e| ("400 Bad Request", e))?;
            let mut img_tokens: Vec<Vec<i32>> = Vec::with_capacity(req.images.len());
            let mut img_hashes: Vec<u64> = Vec::with_capacity(req.images.len());
            let mut vis_embeds: Vec<u16> = Vec::new();
            if !req.images.is_empty() {
                let vis = self.eng.vision.as_ref().ok_or_else(|| {
                    (
                        "400 Bad Request",
                        "Mistral 5 Pixtral 비전 타워가 로드되지 않았습니다".to_string(),
                    )
                })?;
                for src in &req.images {
                    let enc = vis
                        .encode_image_source(src)
                        .map_err(|e| ("400 Bad Request", format!("이미지 인코딩 오류: {}", e)))?;
                    img_tokens.push(enc.token_ids.clone());
                    img_hashes.push(enc.hash);
                    vis_embeds.extend_from_slice(&enc.embeds_f16);
                }
            }
            let (ids, vis_spans) = if req.images.is_empty() {
                (
                    self.eng
                        .tok
                        .encode_nemochonk_chat(&req.messages, req.reasoning_effort.as_deref()),
                    Vec::new(),
                )
            } else {
                self.eng.tok.encode_nemochonk_chat_mm(
                    &req.messages,
                    &img_tokens,
                    &img_hashes,
                    req.reasoning_effort.as_deref(),
                )
            };
            crate::vision_runtime::validate_vision_token_embed_parity(
                &ids,
                NC_IMG_TOKEN_ID,
                vis_embeds.len(),
                3072,
            )
            .map_err(|e| ("400 Bad Request", e))?;
            if ids.is_empty() || ids.len() >= self.eng.max_seq {
                return Err((
                    "400 Bad Request",
                    format!(
                        "프롬프트 토큰 길이({})가 max_seq({}) 범위를 벗어납니다",
                        ids.len(),
                        self.eng.max_seq
                    ),
                ));
            }
            let prompt_tokens = ids.len();
            let (rx, cancel) = self
                .eng
                .submit_mm(
                    ids,
                    Arc::new(vis_embeds),
                    vis_spans,
                    req.max_tokens,
                    req.sampling,
                    req.min_p,
                    req.stop,
                )
                .map_err(|e| ("503 Service Unavailable", e))?;
            Ok(crate::serve_http::UnifiedGenStart {
                model: req.model,
                stream: req.stream,
                prompt_tokens,
                rx: Box::new(NemoTokenStream {
                    rx,
                    splitter: NemoThinkSplitter::new(req.enable_thinking),
                }),
                cancel,
            })
        }
    }

    pub fn run_serve(model_dir: &str, gpu_spec: &str, bind_addr: &str, max_seq: usize, model_name: &str) -> Result<(), String> {
        let gpus = parse_gpu_ids4(gpu_spec)?;
        let eng = Arc::new(NemoTp4Engine::start(Path::new(model_dir), gpus, max_seq)?);
        let backend: Arc<dyn crate::serve_http::UnifiedHttpBackend> = Arc::new(NemoHttpBackend {
            eng,
            model_name: model_name.to_string(),
        });
        crate::serve_http::serve_unified_http(bind_addr, backend, MAX_HTTP_CONNS)
    }
}

pub fn run_nemochonk_generate_cli(model_dir: &str, gpu_spec: &str, max_new: usize, prompt: &str) -> Result<(), String> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::run_generate(model_dir, gpu_spec, max_new, prompt)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (model_dir, gpu_spec, max_new, prompt);
        Err("--nemochonk-generate 는 `--features cuda` 빌드가 필요합니다".to_string())
    }
}

pub fn run_nemochonk_serve_cli(model_dir: &str, gpu_spec: &str, bind_addr: &str, max_seq: usize, model_name: &str) -> Result<(), String> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::run_serve(model_dir, gpu_spec, bind_addr, max_seq, model_name)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (model_dir, gpu_spec, bind_addr, max_seq, model_name);
        Err("--serve-nemochonk-tp4 는 `--features cuda` 빌드가 필요합니다".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use crate::nemochonk_prep::{
        cpu_clamped_relu2_scalar, cpu_mxfp4_latent_moe_single, cpu_sigmoid_bias_topk,
    };

    fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += w[r * cols + c] * x[c];
            }
            y[r] = acc;
        }
        y
    }

    #[test]
    fn test_nemochonk_tp4_sharding_equivalence() {
        let h = 16usize;
        let inter = 32usize;
        let x: Vec<f32> = (0..h).map(|i| ((i as f32) - 7.5) * 0.1).collect();
        let w1: Vec<f32> = (0..inter * h).map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.05).collect();
        let w2: Vec<f32> = (0..h * inter).map(|i| (((i * 11) % 23) as f32 - 11.0) * 0.04).collect();
        let h_full: Vec<f32> = matvec(&w1, &x, inter, h).into_iter().map(|v| cpu_clamped_relu2_scalar(v, 16.0)).collect();
        let y_full = matvec(&w2, &h_full, h, inter);

        let mut y_tp4 = vec![0.0f32; h];
        let chunk = inter / 4;
        for r in 0..4 {
            let w1_r = &w1[r * chunk * h..(r + 1) * chunk * h];
            let mut w2_r = Vec::with_capacity(h * chunk);
            for row in 0..h {
                w2_r.extend_from_slice(&w2[row * inter + r * chunk..row * inter + (r + 1) * chunk]);
            }
            let hr: Vec<f32> = matvec(w1_r, &x, chunk, h).into_iter().map(|v| cpu_clamped_relu2_scalar(v, 16.0)).collect();
            let yr = matvec(&w2_r, &hr, h, chunk);
            for i in 0..h { y_tp4[i] += yr[i]; }
        }
        for i in 0..h {
            assert!((y_full[i] - y_tp4[i]).abs() < 1e-4, "Dense TP4 mismatch at {}", i);
        }

        let d_lat = 32usize;
        let d_inter = 32usize;
        let n_exp = 16usize;
        let h_lat: Vec<f32> = (0..d_lat).map(|i| ((i as f32) - 15.5) * 0.03).collect();
        let logits: Vec<f32> = (0..n_exp).map(|i| (i as f32) * 0.17 - 1.1).collect();
        let bias: Vec<f32> = (0..n_exp).map(|i| ((i % 3) as f32 - 1.0) * 0.2).collect();
        let (tids, twts) = cpu_sigmoid_bias_topk(&logits, &bias, 4, 3.16);
        let w1_e: Vec<u8> = (0..n_exp * d_inter * (d_lat / 2)).map(|i| ((i * 37 + 13) & 0x77) as u8).collect();
        let s1_e: Vec<u8> = vec![126u8; n_exp * d_inter * (d_lat / 32)];
        let w2_e: Vec<u8> = (0..n_exp * d_lat * (d_inter / 2)).map(|i| ((i * 29 + 7) & 0x77) as u8).collect();
        let s2_e: Vec<u8> = vec![126u8; n_exp * d_lat * (d_inter / 32)];
        let moe_full = cpu_mxfp4_latent_moe_single(&h_lat, &w1_e, &s1_e, &w2_e, &s2_e, &tids, &twts, 0, n_exp, d_lat, d_inter, 16.0);
        let mut moe_ep4 = vec![0.0f32; d_lat];
        let w1_b = d_inter * (d_lat / 2);
        let s1_b = d_inter * (d_lat / 32);
        let w2_b = d_lat * (d_inter / 2);
        let s2_b = d_lat * (d_inter / 32);
        for r in 0..4 {
            let e0 = r * 4;
            let part = cpu_mxfp4_latent_moe_single(
                &h_lat,
                &w1_e[e0 * w1_b..(e0 + 4) * w1_b],
                &s1_e[e0 * s1_b..(e0 + 4) * s1_b],
                &w2_e[e0 * w2_b..(e0 + 4) * w2_b],
                &s2_e[e0 * s2_b..(e0 + 4) * s2_b],
                &tids, &twts, e0, 4, d_lat, d_inter, 16.0,
            );
            for i in 0..d_lat { moe_ep4[i] += part[i]; }
        }
        for i in 0..d_lat {
            assert!((moe_full[i] - moe_ep4[i]).abs() < 1e-4, "MoE EP4 mismatch at {}", i);
        }

        assert_eq!(parse_gpu_ids4("0,1,2,3").unwrap(), [0, 1, 2, 3]);
        assert!(parse_gpu_ids4("0,1,1,3").is_err());
        assert!(parse_gpu_ids4("0,1,2").is_err());
    }

    #[test]
    fn test_nemochonk_think_stream_splitter() {
        // [P2-09] 태그 없이 시작하면 content로 출력, [THINK] 만나면 reasoning으로 전환
        let mut sp_plain = NemoThinkSplitter::new(true);
        assert_eq!(sp_plain.push_token(100, "바로 답변"), vec![NemoSplitChunk::Content("바로 답변".into())]);

        let mut sp = NemoThinkSplitter::new(true);
        let mut r = String::new();
        let mut c = String::new();
        let feed = |sp: &mut NemoThinkSplitter, id: i32, s: &str, r: &mut String, c: &mut String| {
            for ch in sp.push_token(id, s) {
                match ch {
                    NemoSplitChunk::Reasoning(x) => r.push_str(&x),
                    NemoSplitChunk::Content(x) => c.push_str(&x),
                }
            }
        };
        feed(&mut sp, NEMOCHONK_THINK_START_ID, "", &mut r, &mut c);
        feed(&mut sp, 100, "생각 중", &mut r, &mut c);
        feed(&mut sp, 101, "[/TH", &mut r, &mut c);
        feed(&mut sp, 102, "INK]최종 답변", &mut r, &mut c);
        for ch in sp.flush_pending() {
            match ch {
                NemoSplitChunk::Reasoning(x) => r.push_str(&x),
                NemoSplitChunk::Content(x) => c.push_str(&x),
            }
        }
        assert_eq!(r, "생각 중");
        assert_eq!(c, "최종 답변");

        // allow_think=false면 ID 34를 받아도 reasoning으로 전환하지 않음
        let mut sp_off = NemoThinkSplitter::new(false);
        assert!(sp_off.push_token(NEMOCHONK_THINK_START_ID, "").is_empty());
        assert_eq!(sp_off.push_token(100, "일반 본문"), vec![NemoSplitChunk::Content("일반 본문".into())]);
    }

    #[test]
    fn test_nemochonk_stop_matcher_and_full_vocab_sampling() {
        // [P2-08] 3가지 정지 문자열 반례 검증
        // Case 1: "abcE" -> "ND" => "abc"
        let mut m1 = NemoStopMatcher::new(vec!["END".into()]);
        let (e1a, h1a) = m1.push("abcE");
        assert!(!h1a);
        let (e1b, h1b) = m1.push("ND");
        assert!(h1b);
        assert_eq!(format!("{}{}{}", e1a, e1b, m1.flush()), "abc");

        // Case 2: "abcEND" => "abc"
        let mut m2 = NemoStopMatcher::new(vec!["END".into()]);
        let (e2, h2) = m2.push("abcEND");
        assert!(h2 && e2 == "abc");

        // Case 3: "abcENDxyz" => "abc"
        let mut m3 = NemoStopMatcher::new(vec!["END".into()]);
        let (e3, h3) = m3.push("abcENDxyz");
        assert!(h3 && e3 == "abc");

        // [P1-04] top_k=0 전체 어휘 샘플링에서 한 샤드 집중 후보 보존 확인
        let mut logits = vec![-100.0f32; 256];
        for i in 0..30 { logits[i] = 10.0; }
        let sp = SamplingParams { temperature: 1.0, top_p: 1.0, top_k: 0, seed: 7 };
        let mut rng = 12345u64;
        let mut saw_gt16 = false;
        for _ in 0..100 {
            let tid = sample_from_full_logits(&logits, &sp, 0.005, &mut rng);
            assert!(tid >= 0 && tid < 30);
            if tid >= 16 { saw_gt16 = true; }
        }
        assert!(saw_gt16, "top_k=0은 16번 이후 유효 후보도 샘플링해야 함");
    }

    #[test]
    fn test_cancellable_sync_bus_partial_failure_no_deadlock() {
        // [P0-01] 4스레드 중 랭크 0이 step B에서 실패해도 데드락/세대 섞임 없이 전원 합류 후 다음 작업 정상 실행
        let bus = Arc::new(CancellableSyncBus::new(4));
        let mut handles = Vec::new();
        for r in 0..4usize {
            let b = Arc::clone(&bus);
            handles.push(std::thread::spawn(move || {
                // Job 1: step A 통과 -> rank 0이 step B 전에 abort_job
                let res1 = (|| -> Result<(), String> {
                    b.step_barrier()?;
                    if r == 0 {
                        b.abort_job("rank 0 simulated error".to_string());
                        return Err("rank 0 simulated error".to_string());
                    }
                    b.step_barrier()?;
                    Ok(())
                })();
                assert!(res1.is_err());
                let end1 = b.end_job_barrier().expect("job1 end must not deadlock");
                assert!(end1.is_some());

                // Job 2: 정상 2단계 스텝 배리어 -> 세대 섞임 없이 성공해야 함
                b.step_barrier().expect("job2 step A");
                b.step_barrier().expect("job2 step B");
                let end2 = b.end_job_barrier().expect("job2 end");
                assert!(end2.is_none());
            }));
        }
        for h in handles {
            h.join().expect("worker must not panic");
        }
    }

    #[test]
    fn test_cancellable_sync_bus_late_failure_consistent_across_ranks() {
        let bus = Arc::new(CancellableSyncBus::new(4));
        let mut handles = Vec::new();
        for r in 0..4usize {
            let b = Arc::clone(&bus);
            handles.push(std::thread::spawn(move || {
                if r == 3 {
                    std::thread::sleep(std::time::Duration::from_millis(25));
                    b.abort_job("rank 3 late timeout".to_string());
                }
                let end1 = b.end_job_barrier().expect("late fail end1");
                assert_eq!(end1.as_deref(), Some("rank 3 late timeout"), "rank {} saw mismatched end1", r);
                b.step_barrier().expect("recovery bar1");
                b.step_barrier().expect("recovery bar2");
                let end2 = b.end_job_barrier().expect("next job end2");
                assert!(end2.is_none());
            }));
        }
        for h in handles {
            h.join().expect("late failure worker must not panic");
        }
    }

    #[test]
    fn test_nemochonk_openai_request_parser_defaults() {
        let body = r#"{"messages":[{"role":"user","content":"안녕"}],"stream":true,"max_tokens":256}"#;
        let req = parse_nemochonk_openai_request(body, DEFAULT_NEMOCHONK_MODEL_NAME).unwrap();
        assert_eq!(req.model, DEFAULT_NEMOCHONK_MODEL_NAME);
        assert!(req.stream);
        assert_eq!(req.max_tokens, 256);
        assert!((req.sampling.temperature - 1.0).abs() < 1e-6);
        assert!((req.sampling.top_p - 1.0).abs() < 1e-6);
        assert!((req.min_p - 0.005).abs() < 1e-6);
        assert!(req.enable_thinking);
        assert_eq!(req.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(req.messages.len(), 1);
        assert_eq!(req.messages[0].content, "안녕");
        let filt = apply_min_p_filter(&[(1, 10.0), (2, 9.0), (3, 0.0)], 1.0, 0.005);
        assert_eq!(filt.len(), 2);
        let body2 = r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false}}"#;
        let req2 = parse_nemochonk_openai_request(body2, DEFAULT_NEMOCHONK_MODEL_NAME).unwrap();
        assert!(!req2.enable_thinking);
        assert!(req2.reasoning_effort.is_none());
    }

    #[test]
    fn test_dsa_topk_causal_dense_equiv_and_boundary() {
        use crate::nemochonk_prep::{cpu_mqa_nope_head, cpu_mqa_nope_sparse_head};
        // 1. 경계 걸침 프리필: pos_start=2046, m=4 -> kv_end = 2047, 2048, 2049, 2050
        let m = 4usize;
        let pos_start = 2046usize;
        let k_stride = pos_start + m; // 2050
        let mut scores = vec![0.0f32; m * k_stride];
        for mi in 0..m {
            let kv_end = pos_start + mi + 1;
            for t in 0..k_stride {
                // 과거 토큰은 t%17 점수, 미래 토큰(t >= kv_end)에는 초대형 점수(1e9)를 주입해 인과 누출 검사
                scores[mi * k_stride + t] = if t >= kv_end {
                    1.0e9
                } else {
                    (t % 17) as f32
                };
            }
        }
        // mi=2 (kv_end=2049): t=0을 NaN, t=10을 -100.0으로 설정해 정확히 1개 탈락(t=0) 검증
        scores[2 * k_stride + 0] = f32::NAN;
        scores[2 * k_stride + 10] = -100.0;
        let mut sel = vec![-1i32; m * DSA_TOPK];
        select_dsa_topk_causal(&scores, k_stride, pos_start, m, 16_384, DSA_TOPK, &mut sel);

        // mi=0 (kv_end=2047 <= 2048): [0..2047) + 마지막 1개 -1
        let r0 = &sel[0..DSA_TOPK];
        assert_eq!(r0[0], 0);
        assert_eq!(r0[2046], 2046);
        assert_eq!(r0[2047], -1);

        // mi=1 (kv_end=2048 <= 2048): [0..2048) 전원 선택
        let r1 = &sel[DSA_TOPK..2 * DSA_TOPK];
        assert_eq!(r1[0], 0);
        assert_eq!(r1[2047], 2047);

        // mi=2 (kv_end=2049 > 2048): NaN인 t=0 탈락, 미래 t=2049 절대 미선택, 오름차순 정렬
        let r2 = &sel[2 * DSA_TOPK..3 * DSA_TOPK];
        assert!(!r2.contains(&0), "NaN 점수 토큰은 탈락해야 함");
        assert!(!r2.contains(&2049), "미래 토큰 인과 누출 금지");
        assert!(r2.contains(&10), "유한 음수(-100)는 NaN보다 우선해 유지되어야 함");
        assert!(r2.windows(2).all(|w| w[0] < w[1]), "선택 인덱스는 중복 없이 오름차순이어야 함");

        // mi=3 (kv_end=2050 > 2048): 2048개 선택, 전부 < 2050
        let r3 = &sel[3 * DSA_TOPK..4 * DSA_TOPK];
        assert!(r3.iter().all(|&t| t >= 0 && (t as usize) < 2050));
        assert!(r3.windows(2).all(|w| w[0] < w[1]));

        // 2. 밀집 vs 희소(kv_end <= topk) MQA 오라클 비트-동치 검증
        let k_cache: Vec<Vec<f32>> = (0..16).map(|t| vec![(t as f32) * 0.1, 1.0 - (t as f32) * 0.05]).collect();
        let v_cache: Vec<Vec<f32>> = (0..16).map(|t| vec![(t as f32) * 0.2, -(t as f32) * 0.1]).collect();
        let q = vec![0.7f32, -0.3f32];
        let mut sel16 = vec![-1i32; 32];
        select_dsa_topk_causal(&vec![1.0f32; 16], 16, 15, 1, 16_384, 32, &mut sel16);
        let dense_o = cpu_mqa_nope_head(&q, &k_cache, &v_cache, 0.25);
        let sparse_o = cpu_mqa_nope_sparse_head(&q, &k_cache, &v_cache, &sel16, 16, 0.25);
        for d in 0..2 {
            assert!((dense_o[d] - sparse_o[d]).abs() < 1e-6);
        }

        // 3. [P2] 전부 NaN 행 및 -inf + NaN 혼합 행: NaN 절대 제외 + 부족분 -1 패딩 검증
        let all_nan = vec![f32::NAN; 10];
        let mut sel_nan = vec![99i32; 4];
        select_dsa_topk_causal(&all_nan, 10, 9, 1, 16_384, 4, &mut sel_nan);
        assert_eq!(sel_nan, vec![-1, -1, -1, -1]);

        let mut mix = vec![f32::NAN; 10];
        mix[2] = f32::NEG_INFINITY;
        mix[7] = -5.0;
        let mut sel_mix = vec![99i32; 4];
        select_dsa_topk_causal(&mix, 10, 9, 1, 16_384, 4, &mut sel_mix);
        assert_eq!(sel_mix, vec![2, 7, -1, -1]);
    }

    #[test]
    fn test_tp4_init_handshake_no_deadlock() {
        use std::sync::{Arc, Condvar, Mutex};
        // [P0] 4워커 초기화 핸드셰이크: 전원 성공·일부 실패·워커 패닉 모두 교착 없이 완료 검증
        for mode in [0usize, 1, 2] {
            let (init_tx, init_rx) = std::sync::mpsc::channel::<(usize, Result<(), String>)>();
            let start_gate: Arc<(Mutex<Option<bool>>, Condvar)> = Arc::new((Mutex::new(None), Condvar::new()));
            let mut handles = Vec::new();
            for rank in 0..4usize {
                let itx = init_tx.clone();
                let gate = Arc::clone(&start_gate);
                handles.push(std::thread::spawn(move || {
                    if mode == 1 && rank == 2 {
                        let _ = itx.send((rank, Err("simulated load fail".to_string())));
                        drop(itx);
                        return;
                    }
                    if mode == 2 && rank == 3 {
                        panic!("simulated worker panic");
                    }
                    let _ = itx.send((rank, Ok(())));
                    drop(itx);
                    let (lk, cv) = &*gate;
                    let mut g = lk.lock().unwrap();
                    while g.is_none() {
                        g = cv.wait(g).unwrap();
                    }
                    assert_eq!(g.unwrap(), mode == 0);
                }));
            }
            drop(init_tx);
            let mut first_err: Option<String> = None;
            for _ in 0..4usize {
                match init_rx.recv() {
                    Ok((_r, Ok(()))) => {}
                    Ok((_r, Err(e))) => { if first_err.is_none() { first_err = Some(e); } }
                    Err(_) => { if first_err.is_none() { first_err = Some("panic".to_string()); } break; }
                }
            }
            let proceed = first_err.is_none();
            assert_eq!(proceed, mode == 0);
            let (lk, cv) = &*start_gate;
            *lk.lock().unwrap() = Some(proceed);
            cv.notify_all();
            for h in handles {
                let _ = h.join();
            }
        }
    }

    #[test]
    fn test_phase2_verify_greedy_mtp_draft_and_env() {
        // 0/1/2/3개 수락 및 보너스 토큰 결정론성 검증
        assert_eq!(verify_greedy_mtp_draft(&[10, 20, 30], &[99, 20, 30, 40]), (0, 99));
        assert_eq!(verify_greedy_mtp_draft(&[10, 20, 30], &[10, 88, 30, 40]), (1, 88));
        assert_eq!(verify_greedy_mtp_draft(&[10, 20, 30], &[10, 20, 77, 40]), (2, 77));
        assert_eq!(verify_greedy_mtp_draft(&[10, 20, 30], &[10, 20, 30, 40]), (3, 40));
        // 조기 EOS(depth=1) 및 빈 드래프트 검증
        assert_eq!(verify_greedy_mtp_draft(&[2], &[2, 5]), (1, 5));
        assert_eq!(verify_greedy_mtp_draft(&[], &[42]), (0, 42));
        // 환경변수 미설정 기본값 == true
        if std::env::var_os("LUCY_NEMOCHONK_MTP").is_none() {
            assert!(nemochonk_mtp_enabled_from_env());
        }
    }

    #[test]
    fn test_phase2_p1_emit_two_barrier_and_quiesce_order() {
        use std::sync::{atomic::{AtomicUsize, Ordering}, Arc, Condvar, Mutex};
        // [P1-1] 연속 방출 중 느린 랭크 3이 지연되어도 토큰 A 통과 -> 토큰 B stop(-1)을 모든 랭크가 동일 시점에 관측
        let sync = Arc::new(CancellableSyncBus::new(4));
        let next_tok = Arc::new(Mutex::new(0i32));
        let mut hs = Vec::new();
        for r in 0..4usize {
            let s = Arc::clone(&sync);
            let nt = Arc::clone(&next_tok);
            hs.push(std::thread::spawn(move || {
                let mut observed = Vec::new();
                for step in 0..3usize {
                    if r == 0 {
                        *nt.lock().unwrap() = if step == 1 { -1 } else { 100 + step as i32 };
                    }
                    s.step_barrier().unwrap();
                    if r == 3 && step == 0 {
                        std::thread::sleep(std::time::Duration::from_millis(15));
                    }
                    let flag = *nt.lock().unwrap() < 0;
                    s.step_barrier().unwrap();
                    observed.push(flag);
                    if flag {
                        break;
                    }
                }
                assert_eq!(observed, vec![false, true]);
            }));
        }
        for h in hs {
            h.join().unwrap();
        }

        // [P1-2] 타 랭크가 원격 버퍼 읽기 중 한 랭크가 fail_engine 호출 시, 전원 스트림 정지 합류 전에는 어떤 랭크도 버퍼 해제 불가
        let sync2 = Arc::new(CancellableSyncBus::new(4));
        let start_bar = Arc::new(std::sync::Barrier::new(4));
        let injected = Arc::new((Mutex::new(false), Condvar::new()));
        let q = Arc::new((Mutex::new(0usize), Condvar::new()));
        let still_reading = Arc::new(AtomicUsize::new(0));
        let freed_early = Arc::new(AtomicUsize::new(0));
        let mut hs2 = Vec::new();
        for r in 0..4usize {
            let s = Arc::clone(&sync2);
            let sb = Arc::clone(&start_bar);
            let inj = Arc::clone(&injected);
            let qc = Arc::clone(&q);
            let sr = Arc::clone(&still_reading);
            let fe = Arc::clone(&freed_early);
            hs2.push(std::thread::spawn(move || {
                // 실제 WorkerQuiesceGuard와 동일한 RAII Drop 순서로 예외 시에도 Quiesce 교착 원천 차단
                struct TestQuiesce {
                    qc: Arc<(Mutex<usize>, Condvar)>,
                    sr: Arc<AtomicUsize>,
                    fe: Arc<AtomicUsize>,
                }
                impl Drop for TestQuiesce {
                    fn drop(&mut self) {
                        let (lk, cv) = &*self.qc;
                        let mut g = lk.lock().unwrap_or_else(|e| e.into_inner());
                        *g += 1;
                        if *g >= 4 {
                            cv.notify_all();
                        } else {
                            while *g < 4 {
                                g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
                            }
                        }
                        drop(g);
                        if self.sr.load(Ordering::Acquire) != 0 {
                            self.fe.fetch_add(1, Ordering::AcqRel);
                        }
                    }
                }
                let _guard = TestQuiesce { qc, sr: Arc::clone(&sr), fe };
                if r != 0 {
                    sr.fetch_add(1, Ordering::AcqRel);
                }
                // 전원 첫 단계 진입 동기화(r==1..3이 실제 읽기 구간에 들어간 상태에서 r==0 오류 주입)
                sb.wait();
                if r == 0 {
                    assert!(sr.load(Ordering::Acquire) > 0, "오류 주입 시점에 읽기 중 랭크가 존재해야 함");
                    s.fail_engine("simulated p2p kernel error".to_string());
                    let (lk, cv) = &*inj;
                    let mut g = lk.lock().unwrap_or_else(|e| e.into_inner());
                    *g = true;
                    cv.notify_all();
                } else {
                    if r == 3 {
                        // r==0 오류 주입 완료 신호를 받을 때까지 읽기 상태 유지
                        let (lk, cv) = &*inj;
                        let mut g = lk.lock().unwrap_or_else(|e| e.into_inner());
                        while !*g {
                            g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
                        }
                        drop(g);
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    sr.fetch_sub(1, Ordering::AcqRel);
                    assert!(s.step_barrier().is_err(), "rank {}는 fail_engine 이후 Err를 관측해야 함", r);
                }
            }));
        }
        for h in hs2 {
            h.join().unwrap();
        }
        assert_eq!(freed_early.load(Ordering::Acquire), 0);
    }

    #[test]
    fn test_nemochonk_min_p_top64_bit_exact_parity() {
        let vocab_local = 1024usize;
        let vocab = vocab_local * 4;
        let mut full = vec![-12.0f32; vocab];
        for i in 0..vocab {
            full[i] = -10.0 + (((i * 97 + 13) % 100) as f32) * 0.04;
        }
        // 4개 랭크에 분산된 현실적 상위 피크 20개 주입
        for k in 0..20usize {
            let idx = (k * 1031 + 7) % vocab;
            full[idx] = 10.0 - (k as f32) * 0.35;
        }
        let build_top64 = |logits: &[f32]| -> Vec<Vec<(i32, f32)>> {
            (0..4)
                .map(|r| {
                    let base = r * vocab_local;
                    let mut v: Vec<(i32, f32)> = (0..vocab_local)
                        .map(|j| ((base + j) as i32, logits[base + j]))
                        .filter(|x| !x.1.is_nan())
                        .collect();
                    v.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    v.truncate(64);
                    v
                })
                .collect()
        };
        let shards = build_top64(&full);
        let samp = SamplingParams { temperature: 0.7, top_p: 0.9, top_k: 0, seed: 42 };
        let min_p = 0.005f32;
        let min_logit = nemochonk_min_p_top64_covers(&shards, vocab_local, samp.temperature, min_p)
            .expect("피크 분포는 4x64 후보가 min_p 통과 토큰을 100% 포함해야 함");
        for s in 0..64u64 {
            let mut rng_full = s.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
            let mut rng_fast = rng_full;
            let tok_full = sample_from_full_logits(&full, &samp, min_p, &mut rng_full);
            let tok_fast = sample_from_top64_with_min_p(&shards, &samp, min_logit, &mut rng_fast);
            assert_eq!(tok_fast, tok_full, "seed {} token mismatch", s);
            assert_eq!(rng_fast, rng_full, "seed {} rng state mismatch", s);
        }

        // 극평탄 분포 -> 안전 폴백(None)
        let flat = vec![0.0f32; vocab];
        let flat_shards = build_top64(&flat);
        assert!(nemochonk_min_p_top64_covers(&flat_shards, vocab_local, 0.7, 0.005).is_none());

        // min_p = 0 -> 안전 폴백(None)
        assert!(nemochonk_min_p_top64_covers(&shards, vocab_local, 0.7, 0.0).is_none());

        // 동점 경계(v_64 == min_logit) -> 엄격 `<` 조건으로 안전 폴백(None)
        let mut tie_shards = shards.clone();
        for x in &mut tie_shards[2] { x.1 = x.1.max(min_logit); }
        assert!(nemochonk_min_p_top64_covers(&tie_shards, vocab_local, 0.7, 0.005).is_none());

        // 음수 패딩 ID 포함 -> 안전 폴백(None)
        let mut pad_shards = shards.clone();
        pad_shards[1][0] = (-1, 100.0);
        assert!(nemochonk_min_p_top64_covers(&pad_shards, vocab_local, 0.7, 0.005).is_none());
    }

    #[test]
    fn test_nemochonk_prefix_cache_zero_copy_and_no_mtp_downgrade() {
        let mut c = NemoPrefixCache::new(4096);
        c.insert(vec![1, 2, 3], true, [vec![7u8; 64], vec![7u8; 64], vec![7u8; 64], vec![7u8; 64]], vec![9u8; 128]);
        let h1 = c.lookup_longest(&[1, 2, 3, 4], true).expect("first hit");
        let h2 = c.lookup_longest(&[1, 2, 3, 5], true).expect("second hit");
        assert!(std::sync::Arc::ptr_eq(&h1, &h2), "lookup_longest must return 0-copy Arc::clone");
        c.insert(vec![1, 2, 3], false, [vec![1u8; 64], vec![1u8; 64], vec![1u8; 64], vec![1u8; 64]], vec![2u8; 128]);
        let h3 = c.lookup_longest(&[1, 2, 3, 6], true).expect("MTP entry preserved");
        assert!(h3.has_mtp);
        assert!(std::sync::Arc::ptr_eq(&h1, &h3));
    }

    #[test]
    fn test_nemochonk_prefix_cache_lru_and_mtp_compat() {
        let mut c = NemoPrefixCache::new(1024);
        let mk_gdp = |sz: usize| [vec![1u8; sz], vec![2u8; sz], vec![3u8; sz], vec![4u8; sz]];
        c.insert(vec![10, 20, 30], false, mk_gdp(50), vec![9u8; 100]);
        assert!(c.lookup_longest(&[10, 20, 30], false).is_none());
        assert!(c.lookup_longest(&[10, 20, 30, 40], true).is_none());
        let h1 = c.lookup_longest(&[10, 20, 30, 40], false).expect("non-mtp hit");
        assert_eq!(h1.tokens, vec![10, 20, 30]);
        assert!(c.should_save(&[10, 20, 30], true, 312));
        c.insert(vec![10, 20, 30], true, mk_gdp(50), vec![9u8; 100]);
        assert!(!c.should_save(&[10, 20, 30], true, 312));
        assert!(c.lookup_longest(&[10, 20, 30, 40], true).is_some());
        assert!(c.lookup_longest(&[10, 20, 30, 40], false).is_some());
        c.insert(vec![10, 20, 30, 40, 50], true, mk_gdp(100), vec![7u8; 200]);
        let h2 = c.lookup_longest(&[10, 20, 30, 40, 50, 60], true).expect("longer hit");
        assert_eq!(h2.tokens.len(), 5);
        c.insert(vec![99, 98, 97], true, mk_gdp(100), vec![8u8; 200]);
        let m = c.metrics();
        assert!(m.used_bytes <= 1024);
        assert!(m.evictions >= 1);
        assert!(m.hits >= 3);
        let mut off = NemoPrefixCache::new(0);
        off.insert(vec![1, 2], true, mk_gdp(10), vec![0u8; 10]);
        assert_eq!(off.metrics().entries, 0);
    }

    #[test]
    fn test_nemochonk_wave2_constants_and_lossless_mtp_rejection() {
        assert_eq!(MAX_BATCH, 64);
        assert!(MAX_QUEUE_DEPTH >= 128);
        let sp = crate::serve_http::SamplingParams { temperature: 0.7, top_p: 0.95, top_k: 0, seed: 7 };
        let cands = vec![(100, 3.0f32), (200, 2.2f32), (300, 1.0f32), (400, 0.2f32)];
        let exact = crate::sampling::build_filtered_probs(&cands, &sp, 0.0);
        let drafts = [200i32];
        let cands_per_pos = vec![cands.clone(), cands.clone()];
        let mut counts = [0usize; 4];
        let n = 40_000usize;
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        for _ in 0..n {
            let (na, bonus) = crate::sampling::verify_deterministic_draft_rejection(
                &drafts, &cands_per_pos, &sp, 0.0, NEMOCHONK_EOS_ID, &mut rng,
            );
            let tok0 = if na >= 1 { drafts[0] } else { bonus };
            match tok0 {
                100 => counts[0] += 1,
                200 => counts[1] += 1,
                300 => counts[2] += 1,
                400 => counts[3] += 1,
                _ => panic!("unexpected {}", tok0),
            }
        }
        for (i, &(_tid, p_true)) in exact.iter().enumerate() {
            let emp = counts[i] as f32 / n as f32;
            assert!((emp - p_true).abs() < 0.015, "idx={} emp={} true={}", i, emp, p_true);
        }
    }

    #[test]
    fn test_cancellable_sync_bus_immediate_abort_after_dispatch_100x() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        for iter in 0..100usize {
            let bus = Arc::new(CancellableSyncBus::new(4));
            let dispatch_ok = Arc::new(AtomicUsize::new(0));
            let end_err_seen = Arc::new(AtomicUsize::new(0));
            let next_job_ok = Arc::new(AtomicUsize::new(0));
            let fail_rank = iter % 4;
            let mut hs = Vec::new();
            for r in 0..4usize {
                let b = Arc::clone(&bus);
                let dok = Arc::clone(&dispatch_ok);
                let ees = Arc::clone(&end_err_seen);
                let nok = Arc::clone(&next_job_ok);
                hs.push(std::thread::spawn(move || {
                    // 1. Dispatch barrier: 1 rank immediately aborts after passing, others wake late
                    if r == fail_rank {
                        std::thread::yield_now();
                    }
                    assert!(b.step_barrier().is_ok(), "iter={} rank={} dispatch barrier must succeed", iter, r);
                    dok.fetch_add(1, Ordering::Relaxed);
                    if r == fail_rank {
                        b.abort_job(format!("rank {} invalid token", r));
                    } else {
                        // Simulate late wake / mid-job internal barrier seeing abort
                        if r == (fail_rank + 1) % 4 {
                            std::thread::sleep(Duration::from_micros(50));
                        }
                        let _ = b.step_barrier();
                    }
                    // All 4 ranks must rendezvous in end_job_barrier and see the exact error
                    match b.end_job_barrier() {
                        Ok(Some(msg)) => {
                            assert!(msg.contains("invalid token"));
                            ees.fetch_add(1, Ordering::Relaxed);
                        }
                        other => panic!("iter={} rank={} unexpected end_job_barrier: {:?}", iter, r, other),
                    }
                    // 2. Immediately run a subsequent healthy job with 2 internal barriers -> Ok(None)
                    assert!(b.step_barrier().is_ok());
                    assert!(b.step_barrier().is_ok());
                    assert_eq!(b.end_job_barrier(), Ok(None));
                    nok.fetch_add(1, Ordering::Relaxed);
                }));
            }
            for h in hs {
                h.join().expect("worker thread panicked");
            }
            assert_eq!(dispatch_ok.load(Ordering::Relaxed), 4, "iter={}", iter);
            assert_eq!(end_err_seen.load(Ordering::Relaxed), 4, "iter={}", iter);
            assert_eq!(next_job_ok.load(Ordering::Relaxed), 4, "iter={}", iter);
        }
    }
}

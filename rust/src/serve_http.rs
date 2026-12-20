// OpenAI-compatible HTTP/SSE serving frontend: JSON parser, chat/tools template, <think>/<tool_call> streaming router, and Top-K/Top-P sampler.

use std::sync::Arc;
use crate::think_budget::parse_thinking_controls;
use crate::tokenizer::BpeTokenizer;

#[derive(Debug, Clone)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    pub fn get(&self, k: &str) -> Option<&JsonVal> {
        if let JsonVal::Obj(entries) = self {
            for (ek, ev) in entries {
                if ek == k { return Some(ev); }
            }
        }
        None
    }
    pub fn as_str(&self) -> Option<&str> { if let JsonVal::Str(s) = self { Some(s.as_str()) } else { None } }
    pub fn as_bool(&self) -> Option<bool> { if let JsonVal::Bool(b) = self { Some(*b) } else { None } }
    pub fn as_usize(&self) -> Option<usize> {
        if let JsonVal::Num(n) = self { if *n >= 0.0 { Some(*n as usize) } else { None } } else { None }
    }
    pub fn as_f32(&self) -> Option<f32> {
        if let JsonVal::Num(n) = self { Some(*n as f32) } else { None }
    }
    pub fn as_u64(&self) -> Option<u64> {
        if let JsonVal::Num(n) = self { if *n >= 0.0 { Some(*n as u64) } else { None } } else { None }
    }
    pub fn as_arr(&self) -> Option<&[JsonVal]> { if let JsonVal::Arr(a) = self { Some(a.as_slice()) } else { None } }

    pub fn to_json_string(&self) -> String {
        match self {
            JsonVal::Null => "null".to_string(),
            JsonVal::Bool(b) => if *b { "true".to_string() } else { "false".to_string() },
            JsonVal::Num(n) => {
                if n.is_finite() {
                    if n.fract() == 0.0 && *n >= -9e15 && *n <= 9e15 { format!("{}", *n as i64) }
                    else { format!("{}", n) }
                } else { "null".to_string() }
            }
            JsonVal::Str(s) => format!("\"{}\"", json_escape(s)),
            JsonVal::Arr(items) => {
                let mut out = String::from("[");
                for (idx, it) in items.iter().enumerate() {
                    if idx > 0 { out.push(','); }
                    out.push_str(&it.to_json_string());
                }
                out.push(']');
                out
            }
            JsonVal::Obj(entries) => {
                let mut out = String::from("{");
                for (idx, (k, v)) in entries.iter().enumerate() {
                    if idx > 0 { out.push(','); }
                    out.push('"');
                    out.push_str(&json_escape(k));
                    out.push_str("\":");
                    out.push_str(&v.to_json_string());
                }
                out.push('}');
                out
            }
        }
    }
}

pub struct JsonParser<'a> { pub s: &'a [u8], pub i: usize }
impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\r' | b'\n') { self.i += 1; }
    }
    pub fn parse_val(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        if self.i >= self.s.len() { return Err("unexpected eof".into()); }
        match self.s[self.i] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Ok(JsonVal::Str(self.parse_str()?)),
            b't' => { if self.s[self.i..].starts_with(b"true") { self.i += 4; Ok(JsonVal::Bool(true)) } else { Err("bad true".into()) } }
            b'f' => { if self.s[self.i..].starts_with(b"false") { self.i += 5; Ok(JsonVal::Bool(false)) } else { Err("bad false".into()) } }
            b'n' => { if self.s[self.i..].starts_with(b"null") { self.i += 4; Ok(JsonVal::Null) } else { Err("bad null".into()) } }
            _ => self.parse_num(),
        }
    }
    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.i + 4 > self.s.len() { return Err("short unicode".into()); }
        let h = std::str::from_utf8(&self.s[self.i..self.i + 4]).map_err(|e| e.to_string())?;
        self.i += 4;
        u16::from_str_radix(h, 16).map_err(|e| e.to_string())
    }
    fn parse_str(&mut self) -> Result<String, String> {
        if self.s[self.i] != b'"' { return Err("expected quote".into()); }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.s.len() {
            let c = self.s[self.i];
            if c == b'"' { self.i += 1; return Ok(out); }
            if c == b'\\' {
                self.i += 1;
                if self.i >= self.s.len() { return Err("eof in escape".into()); }
                let e = self.s[self.i]; self.i += 1;
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u1) && self.i + 2 <= self.s.len() && &self.s[self.i..self.i + 2] == b"\\u" {
                            self.i += 2;
                            let u2 = self.parse_hex4()?;
                            if (0xDC00..=0xDFFF).contains(&u2) {
                                let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                if let Some(ch) = char::from_u32(cp) { out.push(ch); }
                            }
                        } else if let Some(ch) = char::from_u32(u1 as u32) {
                            out.push(ch);
                        }
                    }
                    _ => out.push(e as char),
                }
            } else {
                let start = self.i;
                while self.i < self.s.len() && self.s[self.i] != b'"' && self.s[self.i] != b'\\' { self.i += 1; }
                out.push_str(&String::from_utf8_lossy(&self.s[start..self.i]));
            }
        }
        Err("unterminated string".into())
    }
    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.i;
        while self.i < self.s.len() && matches!(self.s[self.i], b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E') { self.i += 1; }
        let s = std::str::from_utf8(&self.s[start..self.i]).map_err(|e| e.to_string())?;
        Ok(JsonVal::Num(s.parse::<f64>().map_err(|e| e.to_string())?))
    }
    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.i += 1;
        let mut out = Vec::new();
        self.skip_ws();
        if self.i < self.s.len() && self.s[self.i] == b']' { self.i += 1; return Ok(JsonVal::Arr(out)); }
        loop {
            out.push(self.parse_val()?);
            self.skip_ws();
            if self.i >= self.s.len() { return Err("eof in arr".into()); }
            if self.s[self.i] == b',' { self.i += 1; } else if self.s[self.i] == b']' { self.i += 1; break; } else { return Err("bad arr".into()); }
        }
        Ok(JsonVal::Arr(out))
    }
    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.i += 1;
        let mut out = Vec::new();
        self.skip_ws();
        if self.i < self.s.len() && self.s[self.i] == b'}' { self.i += 1; return Ok(JsonVal::Obj(out)); }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            self.skip_ws();
            if self.i >= self.s.len() || self.s[self.i] != b':' { return Err("expected :".into()); }
            self.i += 1;
            let v = self.parse_val()?;
            out.push((k, v));
            self.skip_ws();
            if self.i >= self.s.len() { return Err("eof in obj".into()); }
            if self.s[self.i] == b',' { self.i += 1; } else if self.s[self.i] == b'}' { self.i += 1; break; } else { return Err("bad obj".into()); }
        }
        Ok(JsonVal::Obj(out))
    }
}

pub fn strip_json_code_fence(s: &str) -> String {
    let t = s.trim();
    if !t.starts_with("```") {
        return t.to_string();
    }
    let after_open = match t.find('\n') {
        Some(nl) => &t[nl + 1..],
        None => return t.to_string(),
    };
    let body = match after_open.rfind("```") {
        Some(end) => &after_open[..end],
        None => after_open,
    };
    body.trim().to_string()
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self { Self { temperature: 0.0, top_p: 1.0, top_k: 64, seed: 0 } }
}

impl SamplingParams {
    pub fn is_greedy(&self) -> bool { self.temperature <= 1e-6 || self.top_k == 1 }
}

#[inline]
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn rand_f32_unit(rng_state: &mut u64) -> f32 {
    (((splitmix64(rng_state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))) as f32
}

pub fn build_candidate_dist(cands: &[(i32, f32)], params: &SamplingParams) -> Vec<(i32, f32)> {
    if cands.is_empty() { return vec![(0, 1.0)]; }
    let mut list: Vec<(i32, f32)> = cands.iter().copied().filter(|(_, v)| v.is_finite()).collect();
    if list.is_empty() { return vec![(cands[0].0, 1.0)]; }
    list.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0)));
    if params.is_greedy() { return vec![(list[0].0, 1.0)]; }
    let k = if params.top_k == 0 { list.len() } else { params.top_k.min(list.len()) };
    list.truncate(k);

    let temp = params.temperature.max(1e-5);
    let max_l = list[0].1;
    let mut probs: Vec<(i32, f32)> = Vec::with_capacity(list.len());
    let mut sum_p = 0.0f32;
    for (id, l) in list {
        let p = ((l - max_l) / temp).exp();
        probs.push((id, p));
        sum_p += p;
    }
    if sum_p <= 0.0 || !sum_p.is_finite() { return vec![(probs[0].0, 1.0)]; }
    for (_, p) in &mut probs { *p /= sum_p; }

    let top_p = params.top_p.clamp(0.0, 1.0);
    let mut kept = probs.len();
    if top_p < 1.0 {
        let mut cum = 0.0f32;
        kept = 0;
        for (_, p) in &probs {
            cum += *p;
            kept += 1;
            if cum >= top_p { break; }
        }
        kept = kept.max(1);
    }
    probs.truncate(kept);
    let total: f32 = probs.iter().map(|(_, p)| *p).sum();
    if total > 0.0 && total.is_finite() {
        for (_, p) in &mut probs { *p /= total; }
    } else {
        return vec![(probs[0].0, 1.0)];
    }
    probs
}

pub fn sample_from_dist(dist: &[(i32, f32)], rng_state: &mut u64) -> i32 {
    if dist.is_empty() { return 0; }
    if dist.len() == 1 { return dist[0].0; }
    let total: f32 = dist.iter().map(|(_, p)| *p).sum();
    let mut target = rand_f32_unit(rng_state) * total;
    for &(id, p) in dist {
        if target <= p { return id; }
        target -= p;
    }
    dist.last().map(|x| x.0).unwrap_or(0)
}

pub fn sample_from_candidates(cands: &[(i32, f32)], params: &SamplingParams, rng_state: &mut u64) -> i32 {
    let dist = build_candidate_dist(cands, params);
    sample_from_dist(&dist, rng_state)
}

#[inline]
fn dist_prob(dist: &[(i32, f32)], id: i32) -> f32 {
    for &(tid, p) in dist {
        if tid == id { return p; }
    }
    0.0
}

pub fn verify_speculative_sampling(
    drafts: &[i64],
    draft_dists: &[Vec<(i32, f32)>],
    target_dists: &[Vec<(i32, f32)>],
    rng_state: &mut u64,
) -> (usize, i32) {
    let k = drafts.len().min(draft_dists.len()).min(target_dists.len().saturating_sub(1));
    for j in 0..k {
        let x = drafts[j] as i32;
        let px = dist_prob(&target_dists[j], x);
        let qx = dist_prob(&draft_dists[j], x);
        let accept = if px > 0.0 && qx > 0.0 {
            if px >= qx {
                true
            } else {
                let u = rand_f32_unit(rng_state);
                u * qx <= px
            }
        } else {
            false
        };
        if !accept {
            let mut res: Vec<(i32, f32)> = Vec::with_capacity(target_dists[j].len());
            let mut sum_r = 0.0f32;
            for &(v, pv) in &target_dists[j] {
                let qv = dist_prob(&draft_dists[j], v);
                let rv = (pv - qv).max(0.0);
                if rv > 0.0 {
                    res.push((v, rv));
                    sum_r += rv;
                }
            }
            let tok = if sum_r > 0.0 && sum_r.is_finite() {
                for (_, rv) in &mut res { *rv /= sum_r; }
                sample_from_dist(&res, rng_state)
            } else {
                sample_from_dist(&target_dists[j], rng_state)
            };
            return (j, tok);
        }
    }
    let bonus = sample_from_dist(&target_dists[k], rng_state);
    (k, bonus)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SpecStats {
    pub spec_steps: u64,
    pub spec_emitted_tokens: u64,
    pub decode_steps: u64,
}

impl SpecStats {
    #[inline]
    pub fn record_spec_step(&mut self, emitted_tokens: usize) {
        self.spec_steps = self.spec_steps.saturating_add(1);
        self.spec_emitted_tokens = self.spec_emitted_tokens.saturating_add(emitted_tokens as u64);
    }

    #[inline]
    pub fn record_decode_step(&mut self) {
        self.decode_steps = self.decode_steps.saturating_add(1);
    }

    #[inline]
    pub fn mean_accept(&self) -> f64 {
        if self.spec_steps > 0 {
            self.spec_emitted_tokens as f64 / self.spec_steps as f64
        } else if self.decode_steps > 0 {
            1.0
        } else {
            0.0
        }
    }
}

pub enum TokEvent {
    Delta(String),
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
        reasoning_tokens: usize,
        think_budget_forced: bool,
        spec_stats: SpecStats,
    },
}

pub struct ServeReq {
    pub prompt_ids: Vec<i64>,
    pub max_new: usize,
    pub enable_thinking: bool,
    pub thinking_token_budget: Option<usize>,
    pub stop_strs: Vec<String>,
    pub sampling: SamplingParams,
    pub priority: i32,
    pub json_schema_guide: Option<Arc<crate::json_guided::JsonSchemaSpec>>,
    pub tx: std::sync::mpsc::Sender<TokEvent>,
}

pub fn push_req_by_priority(q: &mut VecDeque<ServeReq>, req: ServeReq) {
    let pos = q.iter().position(|existing| existing.priority < req.priority).unwrap_or(q.len());
    q.insert(pos, req);
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall { pub id: String, pub name: String, pub arguments: String }

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouterEvent { Reasoning(String), Content(String), Tool(ToolCall) }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RouterState { Init, Reasoning, ContentStart, Content, Tool }

/// Tool-call IDs must be unique across requests for multi-turn transcript matching.
fn new_tool_call_id() -> String {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    format!("call_lucy_{:016x}{:06x}", nanos, SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
}

pub struct OutputRouter {
    state: RouterState,
    tools_enabled: bool,
    tool_defs: Vec<JsonVal>,
    buf: String,
    pub tool_calls_emitted: usize,
}

fn held_prefix_len(buf: &str, tag: &str) -> usize {
    let max_k = buf.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if buf.is_char_boundary(buf.len() - k) && buf.ends_with(&tag[..k]) { return k; }
    }
    0
}

impl OutputRouter {
    pub fn new(enable_thinking: bool, tools_enabled: bool, tool_defs: Vec<JsonVal>) -> Self {
        Self {
            state: if enable_thinking { RouterState::Init } else { RouterState::ContentStart },
            tools_enabled, tool_defs, buf: String::new(), tool_calls_emitted: 0,
        }
    }
    pub fn push(&mut self, chunk: &str, out: &mut Vec<RouterEvent>) {
        if chunk.is_empty() { return; }
        self.buf.push_str(chunk);
        self.drain(false, out);
    }
    pub fn flush(&mut self, out: &mut Vec<RouterEvent>) { self.drain(true, out); }

    fn drain(&mut self, eof: bool, out: &mut Vec<RouterEvent>) {
        const THINK_OPEN: &str = "<think>";
        const THINK_CLOSE: &str = "</think>";
        const TC_OPEN: &str = "<tool_call>";
        const TC_CLOSE: &str = "</tool_call>";
        loop {
            match self.state {
                RouterState::Init => {
                    let ts = self.buf.len() - self.buf.trim_start_matches(['\n', '\r', ' ']).len();
                    if ts > 0 { self.buf.drain(..ts); }
                    if self.buf.is_empty() { return; }
                    if self.buf.starts_with(THINK_OPEN) {
                        self.buf.drain(..THINK_OPEN.len());
                        self.state = RouterState::Reasoning;
                        continue;
                    }
                    if !eof && THINK_OPEN.starts_with(&self.buf) { return; }
                    self.state = RouterState::ContentStart;
                    continue;
                }
                RouterState::Reasoning => {
                    if let Some(p) = self.buf.find(THINK_CLOSE) {
                        if p > 0 { out.push(RouterEvent::Reasoning(self.buf[..p].to_string())); }
                        self.buf.drain(..p + THINK_CLOSE.len());
                        self.state = RouterState::ContentStart;
                        continue;
                    }
                    if eof {
                        if !self.buf.is_empty() { out.push(RouterEvent::Reasoning(std::mem::take(&mut self.buf))); }
                        return;
                    }
                    let hold = held_prefix_len(&self.buf, THINK_CLOSE);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        out.push(RouterEvent::Reasoning(self.buf[..emit_len].to_string()));
                        self.buf.drain(..emit_len);
                    }
                    return;
                }
                RouterState::ContentStart => {
                    let k = self.buf.len() - self.buf.trim_start_matches(['\n', '\r', ' ']).len();
                    if k > 0 { self.buf.drain(..k); }
                    if self.buf.is_empty() { return; }
                    if self.buf.starts_with(THINK_CLOSE) {
                        self.buf.drain(..THINK_CLOSE.len());
                        continue;
                    }
                    if !eof && THINK_CLOSE.starts_with(&self.buf) { return; }
                    self.state = RouterState::Content;
                    continue;
                }
                RouterState::Content => {
                    if !self.tools_enabled {
                        if !self.buf.is_empty() { out.push(RouterEvent::Content(std::mem::take(&mut self.buf))); }
                        return;
                    }
                    if let Some(p) = self.buf.find(TC_OPEN) {
                        let before = self.buf[..p].trim_end_matches(['\n', '\r', ' ', '\t']);
                        if !before.is_empty() { out.push(RouterEvent::Content(before.to_string())); }
                        self.buf.drain(..p + TC_OPEN.len());
                        self.state = RouterState::Tool;
                        continue;
                    }
                    if eof {
                        if !self.buf.is_empty() { out.push(RouterEvent::Content(std::mem::take(&mut self.buf))); }
                        return;
                    }
                    let hold = held_prefix_len(&self.buf, TC_OPEN);
                    let emit_len = self.buf[..self.buf.len() - hold].trim_end_matches(['\n', '\r', ' ', '\t']).len();
                    if emit_len > 0 {
                        out.push(RouterEvent::Content(self.buf[..emit_len].to_string()));
                        self.buf.drain(..emit_len);
                    }
                    return;
                }
                RouterState::Tool => {
                    if let Some(p) = self.buf.find(TC_CLOSE) {
                        let body = self.buf[..p].to_string();
                        self.buf.drain(..p + TC_CLOSE.len());
                        if let Some(tc) = self.parse_tool_call(&body) {
                            self.tool_calls_emitted += 1;
                            out.push(RouterEvent::Tool(tc));
                        } else {
                            out.push(RouterEvent::Content(format!("{}{}{}", TC_OPEN, body, TC_CLOSE)));
                        }
                        self.state = RouterState::ContentStart;
                        continue;
                    }
                    if eof {
                        let body = std::mem::take(&mut self.buf);
                        if let Some(tc) = self.parse_tool_call(&body) {
                            self.tool_calls_emitted += 1;
                            out.push(RouterEvent::Tool(tc));
                        } else if !body.is_empty() {
                            out.push(RouterEvent::Content(format!("{}{}", TC_OPEN, body)));
                        }
                        return;
                    }
                    return;
                }
            }
        }
    }

    fn param_schema_type(&self, fn_name: &str, pname: &str) -> Option<&str> {
        for t in &self.tool_defs {
            let f = t.get("function").unwrap_or(t);
            if f.get("name").and_then(|x| x.as_str()) == Some(fn_name) {
                if let Some(props) = f.get("parameters").and_then(|p| p.get("properties")) {
                    if let Some(ty) = props.get(pname).and_then(|p| p.get("type")).and_then(|x| x.as_str()) {
                        return Some(ty);
                    }
                }
            }
        }
        None
    }

    fn parse_tool_call(&mut self, body: &str) -> Option<ToolCall> {
        let trimmed = body.trim();
        if let Some(fpos) = trimmed.find("<function=") {
            let rest = &trimmed[fpos + 10..];
            let fend = rest.find('>')?;
            let name = rest[..fend].trim().to_string();
            if name.is_empty() { return None; }
            let mut pos = fpos + 10 + fend + 1;
            let mut entries: Vec<(String, JsonVal)> = Vec::new();
            while let Some(ps_rel) = trimmed[pos..].find("<parameter=") {
                let ps = pos + ps_rel;
                let p_rest = &trimmed[ps + 11..];
                let pe_rel = p_rest.find('>')?;
                let pname = p_rest[..pe_rel].trim().to_string();
                let v_start = ps + 11 + pe_rel + 1;
                let ve_rel = trimmed[v_start..].find("</parameter>")?;
                let mut v_raw = &trimmed[v_start..v_start + ve_rel];
                if let Some(s) = v_raw.strip_prefix('\n') { v_raw = s; }
                if let Some(s) = v_raw.strip_suffix('\n') { v_raw = s; }
                let declared_ty = self.param_schema_type(&name, &pname).unwrap_or("");
                let try_json = if declared_ty == "string" {
                    false
                } else if !declared_ty.is_empty() {
                    true
                } else {
                    let t = v_raw.trim();
                    t == "true" || t == "false" || t == "null"
                        || t.starts_with('{') || t.starts_with('[')
                        || t.parse::<f64>().is_ok()
                };
                let val = if try_json {
                    let mut jp = JsonParser { s: v_raw.as_bytes(), i: 0 };
                    jp.parse_val().unwrap_or_else(|_| JsonVal::Str(v_raw.to_string()))
                } else {
                    JsonVal::Str(v_raw.to_string())
                };
                entries.push((pname, val));
                pos = v_start + ve_rel + 12;
            }
            let id = new_tool_call_id();
            return Some(ToolCall { id, name, arguments: JsonVal::Obj(entries).to_json_string() });
        }
        if trimmed.starts_with('{') {
            let mut jp = JsonParser { s: trimmed.as_bytes(), i: 0 };
            if let Ok(v) = jp.parse_val() {
                if let Some(name) = v.get("name").and_then(|x| x.as_str()) {
                    let args = match v.get("arguments") {
                        Some(JsonVal::Str(s)) => s.clone(),
                        Some(other) => other.to_json_string(),
                        None => "{}".to_string(),
                    };
                    let id = new_tool_call_id();
                    return Some(ToolCall { id, name: name.to_string(), arguments: args });
                }
            }
        }
        None
    }
}

fn extract_text_content(val: &JsonVal) -> String {
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    if let Some(arr) = val.as_arr() {
        let mut out = String::new();
        for item in arr {
            if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(t);
            }
        }
        return out;
    }
    String::new()
}

fn format_tool_defs_block(tools: &[JsonVal]) -> String {
    let mut s = String::from(
        "# Tools\n\nYou have access to the following functions:\n\n<tools>\n",
    );
    for t in tools {
        let func = t.get("function").unwrap_or(t);
        s.push_str(&func.to_json_string());
        s.push('\n');
    }
    s.push_str(
        "</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n</IMPORTANT>",
    );
    s
}

pub fn format_qwen3_chat_with_tools(
    messages: &[JsonVal],
    tools: &[JsonVal],
    enable_thinking: bool,
) -> String {
    format_qwen3_chat_with_options(messages, tools, enable_thinking, &[])
}

pub fn format_qwen3_chat_with_options(
    messages: &[JsonVal],
    tools: &[JsonVal],
    enable_thinking: bool,
    extra_sys: &[String],
) -> String {
    format_qwen3_chat_with_reasoning(messages, tools, enable_thinking, None, extra_sys)
}

pub fn format_qwen3_chat_with_reasoning(
    messages: &[JsonVal],
    tools: &[JsonVal],
    enable_thinking: bool,
    reasoning_instruction: Option<&str>,
    extra_sys: &[String],
) -> String {
    let mut out = String::new();
    let mut sys_parts: Vec<String> = Vec::new();
    if let Some(ri) = reasoning_instruction {
        if !ri.is_empty() {
            sys_parts.push(ri.to_string());
        }
    }
    let mut start_idx = 0usize;
    if let Some(first) = messages.first() {
        if first.get("role").and_then(|x| x.as_str()) == Some("system") {
            let txt = first.get("content").map(extract_text_content).unwrap_or_default();
            if !txt.is_empty() {
                sys_parts.push(txt);
            }
            start_idx = 1;
        }
    }
    if !tools.is_empty() {
        sys_parts.push(format_tool_defs_block(tools));
    }
    for ex in extra_sys {
        if !ex.is_empty() {
            sys_parts.push(ex.clone());
        }
    }
    if !sys_parts.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(&sys_parts.join("\n\n"));
        out.push_str("<|im_end|>\n");
    }
    let mut i = start_idx;
    while i < messages.len() {
        let m = &messages[i];
        let role = m.get("role").and_then(|x| x.as_str()).unwrap_or("user");
        if role == "tool" {
            out.push_str("<|im_start|>user\n");
            while i < messages.len()
                && messages[i].get("role").and_then(|x| x.as_str()) == Some("tool")
            {
                let content = messages[i]
                    .get("content")
                    .map(extract_text_content)
                    .unwrap_or_default();
                out.push_str("<tool_response>\n");
                out.push_str(&content);
                out.push_str("\n</tool_response>\n");
                i += 1;
            }
            out.push_str("<|im_end|>\n");
            continue;
        }
        let content = m.get("content").map(extract_text_content).unwrap_or_default();
        if role == "assistant" {
            out.push_str("<|im_start|>assistant\n");
            if let Some(rc) = m.get("reasoning_content").and_then(|x| x.as_str()) {
                if !rc.is_empty() {
                    out.push_str("<think>\n");
                    out.push_str(rc);
                    out.push_str("\n</think>\n\n");
                }
            }
            if !content.is_empty() {
                out.push_str(&content);
            }
            if let Some(tcs) = m.get("tool_calls").and_then(|x| x.as_arr()) {
                for tc in tcs {
                    let f = tc.get("function").unwrap_or(tc);
                    let name = f.get("name").and_then(|x| x.as_str()).unwrap_or("");
                    let args_val = match f.get("arguments") {
                        Some(JsonVal::Str(s)) => {
                            let mut jp = JsonParser { s: s.as_bytes(), i: 0 };
                            jp.parse_val().unwrap_or(JsonVal::Obj(Vec::new()))
                        }
                        Some(other) => other.clone(),
                        None => JsonVal::Obj(Vec::new()),
                    };
                    if !out.ends_with('\n') {
                        out.push('\n');
                    }
                    out.push_str("<tool_call>\n<function=");
                    out.push_str(name);
                    out.push_str(">\n");
                    if let JsonVal::Obj(entries) = args_val {
                        for (k, v) in entries {
                            out.push_str("<parameter=");
                            out.push_str(&k);
                            out.push_str(">\n");
                            match v {
                                JsonVal::Str(sv) => out.push_str(&sv),
                                other => out.push_str(&other.to_json_string()),
                            }
                            out.push_str("\n</parameter>\n");
                        }
                    }
                    out.push_str("</function>\n</tool_call>\n");
                }
            }
            out.push_str("<|im_end|>\n");
        } else {
            out.push_str("<|im_start|>");
            out.push_str(role);
            out.push('\n');
            out.push_str(&content);
            out.push_str("<|im_end|>\n");
        }
        i += 1;
    }
    out.push_str("<|im_start|>assistant\n");
    if !enable_thinking {
        out.push_str("<think>\n\n</think>\n\n");
    }
    out
}

fn write_http_resp(stream: &mut TcpStream, status: &str, ctype: &str, body: &str) {
    write_http_resp_with_headers(stream, status, ctype, &[], body);
}

fn write_http_resp_with_headers(
    stream: &mut TcpStream,
    status: &str,
    ctype: &str,
    extra_headers: &[(String, String)],
    body: &str,
) {
    let mut hdr = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n",
        status, ctype, body.len()
    );
    for (k, v) in extra_headers {
        hdr.push_str(k);
        hdr.push_str(": ");
        hdr.push_str(v);
        hdr.push_str("\r\n");
    }
    hdr.push_str("\r\n");
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn format_sse_router_event(
    ev: &RouterEvent,
    req_id: &str,
    created: u64,
    model_name: &str,
    tc_idx: &mut usize,
) -> String {
    match ev {
        RouterEvent::Reasoning(s) => format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
            req_id, created, json_escape(model_name), json_escape(s)
        ),
        RouterEvent::Content(s) => format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
            req_id, created, json_escape(model_name), json_escape(s)
        ),
        RouterEvent::Tool(tc) => {
            let idx = *tc_idx;
            *tc_idx += 1;
            format!(
                "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{},\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}]}},\"finish_reason\":null}}]}}\n\n",
                req_id,
                created,
                json_escape(model_name),
                idx,
                json_escape(&tc.id),
                json_escape(&tc.name),
                json_escape(&tc.arguments)
            )
        }
    }
}

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use crate::host_prefix_cache::{HostPrefixMetrics, KvPoolMetrics};

pub fn handle_openai_conn(
    mut stream: TcpStream,
    req_queue: Arc<Mutex<VecDeque<ServeReq>>>,
    tok: Arc<BpeTokenizer>,
    active_count: Arc<AtomicUsize>,
    queued_count: Arc<AtomicUsize>,
    total_reqs: Arc<AtomicU64>,
    prefix_metrics: Arc<HostPrefixMetrics>,
    kv_metrics: Arc<KvPoolMetrics>,
    model_name: &str,
    max_slots: usize,
    max_seq: usize,
) -> std::io::Result<()> {
    stream.set_read_timeout(Some(std::time::Duration::from_secs(30))).ok();
    let mut buf = Vec::with_capacity(8192);
    let mut tmp = [0u8; 4096];
    let mut header_end = None;
    loop {
        let n = match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = Some(pos + 4);
            break;
        }
        if buf.len() > 256 * 1024 {
            break;
        }
    }
    let hend = match header_end {
        Some(p) => p,
        None => return Ok(()),
    };
    let hdr_str = String::from_utf8_lossy(&buf[..hend]).to_string();
    let mut lines = hdr_str.lines();
    let first_line = lines.next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("").split('?').next().unwrap_or("");
    let mut content_len: usize = 0;
    let mut accept_hdr: Option<String> = None;
    let mut hdr_priority: Option<i32> = None;
    let mut hdr_think_budget: Option<String> = None;
    let mut hdr_reasoning_effort: Option<String> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let kt = k.trim();
            if kt.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            } else if kt.eq_ignore_ascii_case("x-lucy-priority") {
                hdr_priority = v.trim().parse::<i32>().ok();
            } else if kt.eq_ignore_ascii_case("x-lucy-thinking-budget") {
                hdr_think_budget = Some(v.trim().to_string());
            } else if kt.eq_ignore_ascii_case("x-lucy-reasoning-effort") {
                hdr_reasoning_effort = Some(v.trim().to_string());
            } else if kt.eq_ignore_ascii_case("accept") {
                accept_hdr = Some(v.trim().to_string());
            }
        }
    }
    if method == "OPTIONS" {
        let _ = crate::compat_api::write_cors_preflight(&mut stream);
        return Ok(());
    }
    if method == "GET" && (path == "/ui" || (path == "/" && crate::compat_api::wants_html(accept_hdr.as_deref()))) {
        let _ = crate::compat_api::write_html_resp(&mut stream, crate::compat_api::PLAYGROUND_HTML);
        return Ok(());
    }
    if method == "GET" && path == "/api/version" {
        let _ = crate::compat_api::write_json_ok(&mut stream, crate::compat_api::ollama_version_json());
        return Ok(());
    }
    if method == "GET" && path == "/api/tags" {
        let _ = crate::compat_api::write_json_ok(&mut stream, &crate::compat_api::ollama_tags_json(model_name, false));
        return Ok(());
    }
    if method == "POST" && path == "/api/show" {
        let _ = crate::compat_api::write_json_ok(&mut stream, &crate::compat_api::ollama_show_json(model_name, max_seq, false));
        return Ok(());
    }
    if method == "GET" && (path == "/health" || path == "/") {
        let cfg_suffix = crate::config::active_runtime_config_json()
            .map(|c| format!(",\"config\":{}", c))
            .unwrap_or_default();
        let body = format!(
            "{{\"status\":\"ok\",\"engine\":\"lucy-v1.5\",\"model\":\"{}\",\"features\":[\"tools\",\"reasoning_content\",\"thinking_token_budget\",\"reasoning_effort\",\"sampling_topk_topp\",\"grouped_dp4a_moe\"],\"active_slots\":{},\"queued_requests\":{},\"total_requests\":{},\"max_slots\":{},\"max_seq\":{},\"prefix_cache\":{{\"entries\":{},\"hits\":{},\"misses\":{},\"saved_tokens\":{},\"evictions\":{},\"used_bytes\":{},\"capacity_bytes\":{}}},\"kv_pool\":{{\"pages_used\":{},\"pages_total\":{},\"tokens_capacity\":{}}}{}}}",
            json_escape(model_name),
            active_count.load(Ordering::Relaxed),
            queued_count.load(Ordering::Relaxed),
            total_reqs.load(Ordering::Relaxed),
            max_slots,
            max_seq,
            prefix_metrics.entries.load(Ordering::Relaxed),
            prefix_metrics.hits.load(Ordering::Relaxed),
            prefix_metrics.misses.load(Ordering::Relaxed),
            prefix_metrics.saved_tokens.load(Ordering::Relaxed),
            prefix_metrics.evictions.load(Ordering::Relaxed),
            prefix_metrics.used_bytes.load(Ordering::Relaxed),
            prefix_metrics.capacity_bytes,
            kv_metrics.pages_used.load(Ordering::Relaxed),
            kv_metrics.pages_total,
            kv_metrics.tokens_capacity,
            cfg_suffix
        );
        write_http_resp(&mut stream, "200 OK", "application/json", &body);
        return Ok(());
    }
    if method == "GET" && path == "/v1/models" {
        let body = format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"lucy\"}}]}}",
            json_escape(model_name)
        );
        write_http_resp(&mut stream, "200 OK", "application/json", &body);
        return Ok(());
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum CompatStyle { OpenAi, Anthropic, OllamaChat, OllamaGenerate }
    let api_style = if method == "POST" && path == "/v1/messages" {
        CompatStyle::Anthropic
    } else if method == "POST" && path == "/api/chat" {
        CompatStyle::OllamaChat
    } else if method == "POST" && path == "/api/generate" {
        CompatStyle::OllamaGenerate
    } else {
        CompatStyle::OpenAi
    };
    let is_chat = api_style != CompatStyle::OpenAi || (method == "POST" && path == "/v1/chat/completions");
    let is_comp = api_style == CompatStyle::OpenAi && method == "POST" && path == "/v1/completions";
    if !is_chat && !is_comp {
        write_http_resp(&mut stream, "404 Not Found", "application/json", "{\"error\":\"not found\"}");
        return Ok(());
    }
    while buf.len() < hend + content_len {
        let n = match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        buf.extend_from_slice(&tmp[..n]);
        if buf.len() > 32 * 1024 * 1024 {
            break;
        }
    }
    let raw_body = &buf[hend..buf.len().min(hend + content_len)];
    let raw_body_str = String::from_utf8_lossy(raw_body);
    let translated_body: Vec<u8> = match api_style {
        CompatStyle::OpenAi => raw_body.to_vec(),
        CompatStyle::Anthropic => match crate::compat_api::anthropic_to_openai_json(&raw_body_str, model_name) {
            Ok((s, _, _)) => s.into_bytes(),
            Err(e) => {
                let msg = format!("{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":\"{}\"}}}}", json_escape(&e));
                write_http_resp(&mut stream, "400 Bad Request", "application/json", &msg);
                return Ok(());
            }
        },
        CompatStyle::OllamaChat | CompatStyle::OllamaGenerate => match crate::compat_api::ollama_to_openai_json(&raw_body_str, model_name, api_style == CompatStyle::OllamaGenerate) {
            Ok((s, _, _)) => s.into_bytes(),
            Err(e) => {
                let msg = format!("{{\"error\":\"{}\"}}", json_escape(&e));
                write_http_resp(&mut stream, "400 Bad Request", "application/json", &msg);
                return Ok(());
            }
        },
    };
    let body_bytes = &translated_body[..];
    let mut parser = JsonParser { s: body_bytes, i: 0 };
    let root = match parser.parse_val() {
        Ok(v) => v,
        Err(e) => {
            let msg = format!("{{\"error\":\"invalid json: {}\"}}", json_escape(&e));
            write_http_resp(&mut stream, "400 Bad Request", "application/json", &msg);
            return Ok(());
        }
    };
    let do_stream = root.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let max_new = root
        .get("max_completion_tokens")
        .or_else(|| root.get("max_tokens"))
        .and_then(|v| v.as_usize())
        .unwrap_or_else(|| std::env::var("LUCY_DEFAULT_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(4096))
        .clamp(1, max_seq.saturating_sub(16));
    let mut stop_strs: Vec<String> = Vec::new();
    if let Some(st) = root.get("stop") {
        if let Some(s) = st.as_str() {
            if !s.is_empty() { stop_strs.push(s.to_string()); }
        } else if let Some(arr) = st.as_arr() {
            for it in arr {
                if let Some(s) = it.as_str() {
                    if !s.is_empty() { stop_strs.push(s.to_string()); }
                }
            }
        }
    }
    let temperature = root.get("temperature").and_then(|v| v.as_f32()).unwrap_or(0.0).max(0.0);
    let top_p = root.get("top_p").and_then(|v| v.as_f32()).unwrap_or(1.0).clamp(0.0, 1.0);
    let top_k = root.get("top_k").and_then(|v| v.as_usize()).unwrap_or(0);
    let seed = root.get("seed").and_then(|v| v.as_u64()).unwrap_or(0);
    let sampling = SamplingParams { temperature, top_p, top_k, seed };
    let thinking_controls = match parse_thinking_controls(
        &root,
        hdr_think_budget.as_deref(),
        hdr_reasoning_effort.as_deref(),
        is_chat,
    ) {
        Ok(tc) => tc,
        Err(e) => {
            let msg = format!(
                "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\"}}}}",
                json_escape(&e)
            );
            write_http_resp(&mut stream, "400 Bad Request", "application/json", &msg);
            return Ok(());
        }
    };
    let enable_thinking = thinking_controls.enable_thinking;
    let thinking_token_budget = thinking_controls.budget;
    let reasoning_instruction = thinking_controls.system_instruction();
    let raw_tools_slice: &[JsonVal] = root.get("tools").and_then(|v| v.as_arr()).unwrap_or(&[]);
    let mut extra_sys: Vec<String> = Vec::new();
    let mut tool_choice_none = false;
    if let Some(tc) = root.get("tool_choice") {
        if let Some(s) = tc.as_str() {
            if s == "none" {
                tool_choice_none = true;
            } else if s == "required" && !raw_tools_slice.is_empty() {
                extra_sys.push("You MUST call one of the provided tools in your response.".to_string());
            }
        } else if let Some(fn_name) = tc.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()) {
            if !fn_name.is_empty() && !raw_tools_slice.is_empty() {
                extra_sys.push(format!("You MUST call the function `{}` in your response.", fn_name));
            }
        }
    }
    let tools_slice: &[JsonVal] = if tool_choice_none { &[] } else { raw_tools_slice };
    let has_tools = is_chat && !tools_slice.is_empty();
    let mut json_mode = false;
    let mut json_schema_guide: Option<Arc<crate::json_guided::JsonSchemaSpec>> = None;
    let guided_enabled = std::env::var("LUCY_JSON_GUIDED").map(|v| v != "0").unwrap_or(true);
    if is_chat {
        if let Some(rf) = root.get("response_format") {
            match rf.get("type").and_then(|v| v.as_str()) {
                Some("json_object") => {
                    json_mode = true;
                    if guided_enabled && !enable_thinking {
                        json_schema_guide = Some(Arc::new(crate::json_guided::JsonSchemaSpec::any_json_object()));
                    }
                    extra_sys.push(
                        "You MUST respond with a single valid JSON object only. Do NOT include markdown code fences, prose, or extra text outside the JSON.".to_string()
                    );
                }
                Some("json_schema") => {
                    json_mode = true;
                    if let Some(sch) = rf.get("json_schema").and_then(|j| j.get("schema")) {
                        if guided_enabled && !enable_thinking {
                            json_schema_guide = Some(Arc::new(crate::json_guided::JsonSchemaSpec::from_json_schema(sch)));
                        }
                        extra_sys.push(format!(
                            "You MUST respond with a single valid JSON value strictly conforming to this JSON Schema. Do NOT include markdown code fences or extra text:\n{}",
                            sch.to_json_string()
                        ));
                    } else {
                        if guided_enabled && !enable_thinking {
                            json_schema_guide = Some(Arc::new(crate::json_guided::JsonSchemaSpec::any_json_object()));
                        }
                        extra_sys.push(
                            "You MUST respond with a single valid JSON value only. Do NOT include markdown code fences or extra text.".to_string()
                        );
                    }
                }
                _ => {}
            }
        }
    }
    let json_guided_active = json_schema_guide.is_some();
    let prompt_text = if is_chat {
        let msgs = match root.get("messages").and_then(|v| v.as_arr()) {
            Some(a) => a,
            None => {
                write_http_resp(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"missing messages\"}");
                return Ok(());
            }
        };
        format_qwen3_chat_with_reasoning(msgs, tools_slice, enable_thinking, reasoning_instruction, &extra_sys)
    } else {
        match root.get("prompt").and_then(|v| v.as_str()) {
            Some(s) => s.to_string(),
            None => {
                write_http_resp(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"missing prompt\"}");
                return Ok(());
            }
        }
    };
    let mut prompt_ids: Vec<i64> = tok.encode(&prompt_text).into_iter().map(|x| x as i64).collect();
    if prompt_ids.is_empty() {
        prompt_ids.push(1);
    }
    if prompt_ids.len() + 2 >= max_seq {
        write_http_resp(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"prompt exceeds max_seq\"}");
        return Ok(());
    }
    let (tx, rx) = mpsc::channel::<TokEvent>();
    let req_num = total_reqs.fetch_add(1, Ordering::Relaxed) + 1;
    {
        let mut q = req_queue.lock().unwrap();
        let priority: i32 = root
            .get("priority")
            .and_then(|v| v.as_f32())
            .map(|f| f.round() as i32)
            .or(hdr_priority)
            .unwrap_or(0)
            .clamp(-100, 100);
        let req_enable_thinking = is_chat && enable_thinking;
        push_req_by_priority(&mut q, ServeReq {
            prompt_ids,
            max_new,
            enable_thinking: req_enable_thinking,
            thinking_token_budget,
            stop_strs,
            sampling,
            priority,
            json_schema_guide,
            tx,
        });
        queued_count.store(q.len(), Ordering::Relaxed);
    }
    let req_id = format!("chatcmpl-lucy-{}", req_num);
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let mut router = OutputRouter::new(is_chat, has_tools, tools_slice.to_vec());
    let mut base_resp_headers: Vec<(String, String)> = Vec::new();
    base_resp_headers.push(("X-Lucy-Json-Guided".to_string(), if json_guided_active { "1".to_string() } else { "0".to_string() }));
    if let Some(ef) = thinking_controls.effort {
        base_resp_headers.push(("X-Lucy-Reasoning-Effort".to_string(), ef.as_str().to_string()));
    }
    if let Some(b) = thinking_controls.budget {
        base_resp_headers.push(("X-Lucy-Think-Budget".to_string(), b.to_string()));
    } else if thinking_controls.explicit_budget {
        base_resp_headers.push(("X-Lucy-Think-Budget".to_string(), "unlimited".to_string()));
    }
    if do_stream && api_style == CompatStyle::Anthropic {
        let msg_id = format!("msg_lucy_{}", req_id);
        let mut aw = crate::compat_api::AnthropicSseWriter::new();
        if aw.write_headers_and_start(&mut stream, &msg_id, model_name, 0).is_err() { return Ok(()); }
        let mut fr = "end_turn";
        let mut ct = 0usize;
        let mut saw_done = false;
        while let Ok(ev) = rx.recv() {
            match ev {
                TokEvent::Delta(d) => {
                    let mut revs = Vec::new();
                    router.push(&d, &mut revs);
                    for rev in &revs {
                        let r = match rev {
                            RouterEvent::Reasoning(s) => aw.write_thinking(&mut stream, s),
                            RouterEvent::Content(s) => aw.write_text(&mut stream, s),
                            RouterEvent::Tool(_) => Ok(()),
                        };
                        if r.is_err() { return Ok(()); }
                    }
                }
                TokEvent::Done { finish_reason, completion_tokens, .. } => {
                    let mut revs = Vec::new();
                    router.flush(&mut revs);
                    for rev in &revs {
                        match rev {
                            RouterEvent::Reasoning(s) => { let _ = aw.write_thinking(&mut stream, s); }
                            RouterEvent::Content(s) => { let _ = aw.write_text(&mut stream, s); }
                            RouterEvent::Tool(_) => {}
                        }
                    }
                    fr = finish_reason; ct = completion_tokens;
                    saw_done = true;
                    break;
                }
            }
        }
        if saw_done {
            let _ = aw.finish(&mut stream, fr, ct);
        } else {
            let _ = aw.write_error(&mut stream, "worker stream terminated without completion");
        }
        return Ok(());
    }
    if do_stream && matches!(api_style, CompatStyle::OllamaChat | CompatStyle::OllamaGenerate) {
        let is_gen = api_style == CompatStyle::OllamaGenerate;
        if crate::compat_api::write_ollama_ndjson_headers(&mut stream).is_err() { return Ok(()); }
        let mut pt = 0usize;
        let mut ct = 0usize;
        let mut saw_done = false;
        while let Ok(ev) = rx.recv() {
            match ev {
                TokEvent::Delta(d) => {
                    let mut revs = Vec::new();
                    router.push(&d, &mut revs);
                    for rev in &revs {
                        let line = match rev {
                            RouterEvent::Reasoning(s) => crate::compat_api::format_ollama_chunk(model_name, is_gen, "", s, false, 0, 0),
                            RouterEvent::Content(s) => crate::compat_api::format_ollama_chunk(model_name, is_gen, s, "", false, 0, 0),
                            RouterEvent::Tool(_) => continue,
                        };
                        if stream.write_all(line.as_bytes()).is_err() { return Ok(()); }
                        let _ = stream.flush();
                    }
                }
                TokEvent::Done { prompt_tokens, completion_tokens, .. } => {
                    let mut revs = Vec::new();
                    router.flush(&mut revs);
                    for rev in &revs {
                        let line = match rev {
                            RouterEvent::Reasoning(s) => crate::compat_api::format_ollama_chunk(model_name, is_gen, "", s, false, 0, 0),
                            RouterEvent::Content(s) => crate::compat_api::format_ollama_chunk(model_name, is_gen, s, "", false, 0, 0),
                            RouterEvent::Tool(_) => continue,
                        };
                        let _ = stream.write_all(line.as_bytes());
                    }
                    pt = prompt_tokens; ct = completion_tokens;
                    saw_done = true;
                    break;
                }
            }
        }
        if saw_done {
            let fin = crate::compat_api::format_ollama_chunk(model_name, is_gen, "", "", true, pt, ct);
            let _ = stream.write_all(fin.as_bytes());
            let _ = stream.flush();
        } else {
            let eline = crate::compat_api::format_ollama_error("worker stream terminated without completion");
            let _ = stream.write_all(eline.as_bytes());
            let _ = stream.flush();
        }
        return Ok(());
    }
    if do_stream {
        let mut hdr = String::from("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n");
        for (k, v) in &base_resp_headers {
            hdr.push_str(k);
            hdr.push_str(": ");
            hdr.push_str(v);
            hdr.push_str("\r\n");
        }
        hdr.push_str("\r\n");
        if stream.write_all(hdr.as_bytes()).is_err() { return Ok(()); }
        if is_chat {
            let role_chunk = format!(
                "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n",
                req_id, created, json_escape(model_name)
            );
            let _ = stream.write_all(role_chunk.as_bytes());
            let _ = stream.flush();
        }
        let mut tc_idx = 0usize;
        while let Ok(ev) = rx.recv() {
            match ev {
                TokEvent::Delta(d) => {
                    if is_chat {
                        let mut revs = Vec::new();
                        router.push(&d, &mut revs);
                        for rev in &revs {
                            let chunk = format_sse_router_event(rev, &req_id, created, model_name, &mut tc_idx);
                            if stream.write_all(chunk.as_bytes()).is_err() { return Ok(()); }
                        }
                    } else {
                        let chunk = format!(
                            "data: {{\"id\":\"{}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{}\",\"finish_reason\":null}}]}}\n\n",
                            req_id, created, json_escape(model_name), json_escape(&d)
                        );
                        if stream.write_all(chunk.as_bytes()).is_err() { return Ok(()); }
                    }
                    let _ = stream.flush();
                }
                TokEvent::Done { finish_reason, prompt_tokens, completion_tokens, reasoning_tokens, think_budget_forced: _, spec_stats } => {
                    if is_chat {
                        let mut revs = Vec::new();
                        router.flush(&mut revs);
                        for rev in &revs {
                            let chunk = format_sse_router_event(rev, &req_id, created, model_name, &mut tc_idx);
                            let _ = stream.write_all(chunk.as_bytes());
                        }
                    }
                    let eff_fr = if is_chat && tc_idx > 0 && finish_reason == "stop" {
                        "tool_calls"
                    } else {
                        finish_reason
                    };
                    let mean_acc = spec_stats.mean_accept();
                    let done_chunk = if is_chat {
                        format!(
                            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"completion_tokens_details\":{{\"reasoning_tokens\":{}}},\"spec_steps\":{},\"spec_emitted_tokens\":{},\"spec_mean_accept\":{:.3}}}}}\n\ndata: [DONE]\n\n",
                            req_id, created, json_escape(model_name), eff_fr, prompt_tokens, completion_tokens, prompt_tokens + completion_tokens, reasoning_tokens,
                            spec_stats.spec_steps, spec_stats.spec_emitted_tokens, mean_acc
                        )
                    } else {
                        format!(
                            "data: {{\"id\":\"{}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"completion_tokens_details\":{{\"reasoning_tokens\":{}}},\"spec_steps\":{},\"spec_emitted_tokens\":{},\"spec_mean_accept\":{:.3}}}}}\n\ndata: [DONE]\n\n",
                            req_id, created, json_escape(model_name), eff_fr, prompt_tokens, completion_tokens, prompt_tokens + completion_tokens, reasoning_tokens,
                            spec_stats.spec_steps, spec_stats.spec_emitted_tokens, mean_acc
                        )
                    };
                    let _ = stream.write_all(done_chunk.as_bytes());
                    let _ = stream.flush();
                    break;
                }
            }
        }
    } else {
        let mut content_acc = String::new();
        let mut reasoning_acc = String::new();
        let mut tool_calls_acc: Vec<ToolCall> = Vec::new();
        let mut raw_acc = String::new();
        let mut fr = "stop";
        let mut pt = 0usize;
        let mut ct = 0usize;
        let mut rt = 0usize;
        let mut think_forced = false;
        let mut final_spec = SpecStats::default();
        while let Ok(ev) = rx.recv() {
            match ev {
                TokEvent::Delta(d) => {
                    if is_chat {
                        let mut revs = Vec::new();
                        router.push(&d, &mut revs);
                        for rev in revs {
                            match rev {
                                RouterEvent::Reasoning(s) => reasoning_acc.push_str(&s),
                                RouterEvent::Content(s) => content_acc.push_str(&s),
                                RouterEvent::Tool(tc) => tool_calls_acc.push(tc),
                            }
                        }
                    } else {
                        raw_acc.push_str(&d);
                    }
                }
                TokEvent::Done { finish_reason, prompt_tokens, completion_tokens, reasoning_tokens, think_budget_forced, spec_stats } => {
                    fr = finish_reason; pt = prompt_tokens; ct = completion_tokens; rt = reasoning_tokens; think_forced = think_budget_forced; final_spec = spec_stats;
                    if is_chat {
                        let mut revs = Vec::new();
                        router.flush(&mut revs);
                        for rev in revs {
                            match rev {
                                RouterEvent::Reasoning(s) => reasoning_acc.push_str(&s),
                                RouterEvent::Content(s) => content_acc.push_str(&s),
                                RouterEvent::Tool(tc) => tool_calls_acc.push(tc),
                            }
                        }
                    }
                    break;
                }
            }
        }
        if is_chat && json_mode && tool_calls_acc.is_empty() && !content_acc.is_empty() {
            content_acc = strip_json_code_fence(&content_acc);
        }
        let eff_fr = if is_chat && !tool_calls_acc.is_empty() && fr == "stop" {
            "tool_calls"
        } else {
            fr
        };
        let body = if is_chat {
            let mut msg_fields = vec![
                "\"role\":\"assistant\"".to_string(),
                if content_acc.is_empty() && !tool_calls_acc.is_empty() {
                    "\"content\":null".to_string()
                } else {
                    format!("\"content\":\"{}\"", json_escape(&content_acc))
                },
            ];
            if !reasoning_acc.is_empty() {
                msg_fields.push(format!("\"reasoning_content\":\"{}\"", json_escape(&reasoning_acc)));
            }
            if !tool_calls_acc.is_empty() {
                let tc_json: Vec<String> = tool_calls_acc.iter().map(|tc| {
                    format!(
                        "{{\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                        json_escape(&tc.id), json_escape(&tc.name), json_escape(&tc.arguments)
                    )
                }).collect();
                msg_fields.push(format!("\"tool_calls\":[{}]", tc_json.join(",")));
            }
            format!(
                "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{{}}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"completion_tokens_details\":{{\"reasoning_tokens\":{}}},\"spec_steps\":{},\"spec_emitted_tokens\":{},\"spec_mean_accept\":{:.3}}}}}",
                req_id, created, json_escape(model_name), msg_fields.join(","), eff_fr, pt, ct, pt + ct, rt,
                final_spec.spec_steps, final_spec.spec_emitted_tokens, final_spec.mean_accept()
            )
        } else {
            format!(
                "{{\"id\":\"{}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{}\",\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"completion_tokens_details\":{{\"reasoning_tokens\":{}}},\"spec_steps\":{},\"spec_emitted_tokens\":{},\"spec_mean_accept\":{:.3}}}}}",
                req_id, created, json_escape(model_name), json_escape(&raw_acc), eff_fr, pt, ct, pt + ct, rt,
                final_spec.spec_steps, final_spec.spec_emitted_tokens, final_spec.mean_accept()
            )
        };
        base_resp_headers.push(("X-Lucy-Think-Tokens".to_string(), rt.to_string()));
        base_resp_headers.push(("X-Lucy-Think-Forced".to_string(), if think_forced { "1".to_string() } else { "0".to_string() }));
        base_resp_headers.push(("X-Lucy-Spec-Mean-Accept".to_string(), format!("{:.3}", final_spec.mean_accept())));
        base_resp_headers.push(("X-Lucy-Spec-Steps".to_string(), final_spec.spec_steps.to_string()));
        base_resp_headers.push(("X-Lucy-Spec-Emitted".to_string(), final_spec.spec_emitted_tokens.to_string()));
        match api_style {
            CompatStyle::OpenAi => write_http_resp_with_headers(&mut stream, "200 OK", "application/json", &base_resp_headers, &body),
            CompatStyle::Anthropic => {
                let msg_id = format!("msg_lucy_{}", req_id);
                let js = crate::compat_api::format_anthropic_nonstream(&msg_id, model_name, &reasoning_acc, &content_acc, eff_fr, pt, ct);
                write_http_resp_with_headers(&mut stream, "200 OK", "application/json", &base_resp_headers, &js);
            }
            CompatStyle::OllamaChat | CompatStyle::OllamaGenerate => {
                let js = crate::compat_api::format_ollama_chunk(model_name, api_style == CompatStyle::OllamaGenerate, &content_acc, &reasoning_acc, true, pt, ct);
                write_http_resp_with_headers(&mut stream, "200 OK", "application/json", &base_resp_headers, js.trim_end());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_call_ids_are_unique() {
        let ids: std::collections::HashSet<String> = (0..10_000).map(|_| new_tool_call_id()).collect();
        assert_eq!(ids.len(), 10_000);
    }


    #[test]
    fn parse_nested_openai_request() {
        let raw = br#"{"model":"qwen","stream":true,"max_tokens":256,"temperature":0.7,"top_p":0.9,"top_k":32,"seed":42,"stop":["END"],"messages":[{"role":"user","content":"hi"}]}"#;
        let mut p = JsonParser { s: raw, i: 0 };
        let v = p.parse_val().expect("parse");
        assert_eq!(v.get("model").and_then(|x| x.as_str()), Some("qwen"));
        assert_eq!(v.get("stream").and_then(|x| x.as_bool()), Some(true));
        assert_eq!(v.get("max_tokens").and_then(|x| x.as_usize()), Some(256));
        assert!((v.get("temperature").and_then(|x| x.as_f32()).unwrap() - 0.7).abs() < 1e-5);
        assert!((v.get("top_p").and_then(|x| x.as_f32()).unwrap() - 0.9).abs() < 1e-5);
        assert_eq!(v.get("top_k").and_then(|x| x.as_usize()), Some(32));
        assert_eq!(v.get("seed").and_then(|x| x.as_u64()), Some(42));
    }

    #[test]
    fn json_escape_handles_control_and_quotes() {
        let escaped = json_escape("a\"b\\c\nd\te\x07");
        assert_eq!(escaped, "a\\\"b\\\\c\\nd\\te\\u0007");
    }

    #[test]
    fn chat_template_with_tools_and_tool_response() {
        let raw = br#"{
            "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}],
            "messages":[
                {"role":"system","content":"be helpful"},
                {"role":"user","content":"Seoul?"},
                {"role":"assistant","content":"","tool_calls":[{"id":"c1","function":{"name":"get_weather","arguments":"{\"city\":\"Seoul\"}"}}]},
                {"role":"tool","content":"21C"}
            ]
        }"#;
        let mut p = JsonParser { s: raw, i: 0 };
        let root = p.parse_val().unwrap();
        let msgs = root.get("messages").unwrap().as_arr().unwrap();
        let tools = root.get("tools").unwrap().as_arr().unwrap();
        let prompt = format_qwen3_chat_with_tools(msgs, tools, false);
        assert!(prompt.contains("<tools>"));
        assert!(prompt.contains("get_weather"));
        assert!(prompt.contains("<function=get_weather>"));
        assert!(prompt.contains("<parameter=city>\nSeoul\n</parameter>"));
        assert!(prompt.contains("<tool_response>\n21C\n</tool_response>"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn stream_router_think_and_xml_tool_call_chunked() {
        let full = "<think>step 1\nstep 2</think>Hello!<tool_call>\n<function=calc>\n<parameter=x>\n42\n</parameter>\n<parameter=op>\nadd\n</parameter>\n</function>\n</tool_call>";
        let mut router = OutputRouter::new(true, true, Vec::new());
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        let mut evs = Vec::new();
        for ch in full.as_bytes().chunks(3) {
            let piece = std::str::from_utf8(ch).unwrap();
            router.push(piece, &mut evs);
        }
        router.flush(&mut evs);
        for ev in evs {
            match ev {
                RouterEvent::Reasoning(s) => reasoning.push_str(&s),
                RouterEvent::Content(s) => content.push_str(&s),
                RouterEvent::Tool(tc) => calls.push(tc),
            }
        }
        assert_eq!(reasoning, "step 1\nstep 2");
        assert_eq!(content, "Hello!");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "calc");
        assert!(calls[0].arguments.contains("\"x\":42"));
        assert!(calls[0].arguments.contains("\"op\":\"add\""));
    }

    #[test]
    fn stream_router_json_tool_call() {
        let full = "<tool_call>{\"name\":\"ping\",\"arguments\":{\"host\":\"v100\"}}</tool_call>";
        let mut router = OutputRouter::new(true, true, Vec::new());
        let mut calls = Vec::new();
        let mut evs = Vec::new();
        router.push(full, &mut evs);
        router.flush(&mut evs);
        for ev in evs {
            if let RouterEvent::Tool(tc) = ev {
                calls.push(tc);
            }
        }
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ping");
        assert_eq!(calls[0].arguments, "{\"host\":\"v100\"}");
    }

    #[test]
    fn sampling_greedy_and_top_p_seeded() {
        let cands = vec![(10, 5.0), (20, 4.8), (30, 4.7), (40, -5.0)];
        let greedy = SamplingParams::default();
        let mut rng = 12345u64;
        assert_eq!(sample_from_candidates(&cands, &greedy, &mut rng), 10);

        let sp = SamplingParams { temperature: 0.8, top_p: 0.9, top_k: 3, seed: 777 };
        let mut rng1 = 777u64;
        let mut rng2 = 777u64;
        let mut seq1 = Vec::new();
        let mut seq2 = Vec::new();
        for _ in 0..16 {
            let t1 = sample_from_candidates(&cands, &sp, &mut rng1);
            let t2 = sample_from_candidates(&cands, &sp, &mut rng2);
            assert_ne!(t1, 40);
            seq1.push(t1);
            seq2.push(t2);
        }
        assert_eq!(seq1, seq2);
    }

    #[test]
    fn json_mode_fence_strip_and_schema_prompt() {
        assert_eq!(strip_json_code_fence("```json\n{\"a\": 1}\n```"), "{\"a\": 1}");
        assert_eq!(strip_json_code_fence("```\n[1, 2]\n```"), "[1, 2]");
        assert_eq!(strip_json_code_fence("  {\"ok\":true}  "), "{\"ok\":true}");
        let raw = br#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"t","schema":{"type":"object","properties":{"ok":{"type":"boolean"}}}}}}"#;
        let v = JsonParser { s: raw, i: 0 }.parse_val().unwrap();
        let sch = v.get("response_format").unwrap().get("json_schema").unwrap().get("schema").unwrap();
        let js = sch.to_json_string();
        assert!(js.contains("\"type\":\"object\"") && js.contains("\"boolean\""));
        let pr = format_qwen3_chat_with_options(
            v.get("messages").unwrap().as_arr().unwrap(),
            &[],
            false,
            &[format!("JSON_SCHEMA: {}", js)],
        );
        assert!(pr.contains("JSON_SCHEMA:") && pr.contains("<|im_start|>system"));
    }

    #[test]
    fn priority_queue_ordering_and_fifo_tiebreak() {
        let mut q = VecDeque::new();
        let mk = |id: i64, prio: i32| {
            let (tx, _rx) = mpsc::channel();
            ServeReq { prompt_ids: vec![id], max_new: 8, enable_thinking: false, thinking_token_budget: None, stop_strs: vec![], sampling: SamplingParams::default(), priority: prio, json_schema_guide: None, tx }
        };
        push_req_by_priority(&mut q, mk(1, 0));
        push_req_by_priority(&mut q, mk(2, 10));
        push_req_by_priority(&mut q, mk(3, 0));
        push_req_by_priority(&mut q, mk(4, 10));
        push_req_by_priority(&mut q, mk(5, -5));
        let order: Vec<i64> = q.into_iter().map(|r| r.prompt_ids[0]).collect();
        assert_eq!(order, vec![2, 4, 1, 3, 5]);
    }

    #[test]
    fn chat_template_includes_reasoning_instruction_only_when_set() {
        let raw = br#"{"messages":[{"role":"system","content":"Be accurate."},{"role":"user","content":"hi"}]}"#;
        let v = JsonParser { s: raw, i: 0 }.parse_val().unwrap();
        let msgs = v.get("messages").unwrap().as_arr().unwrap();
        let plain = format_qwen3_chat_with_reasoning(msgs, &[], true, None, &[]);
        let plain_old = format_qwen3_chat_with_options(msgs, &[], true, &[]);
        assert_eq!(plain, plain_old);
        let with_low = format_qwen3_chat_with_reasoning(
            msgs,
            &[],
            true,
            Some("Reasoning effort is set to low."),
            &[],
        );
        assert!(with_low.starts_with("<|im_start|>system\nReasoning effort is set to low.\n\nBe accurate.<|im_end|>\n"));
    }
}

#[cfg(test)]
mod spec_sampling_tests {
    use super::*;

    #[test]
    fn rejection_sampling_exact_marginal_invariance() {
        let params = SamplingParams { temperature: 0.7, top_p: 0.9, top_k: 40, seed: 42 };
        let target_cands = vec![
            (10, 4.2f32), (20, 3.8), (30, 3.3), (40, 2.9), (50, 2.4), (60, 1.5), (70, 0.2),
        ];
        let draft_cands = vec![
            (10, 3.7f32), (20, 4.1), (30, 2.6), (80, 3.4), (50, 2.9),
        ];
        let p = build_candidate_dist(&target_cands, &params);
        let q = build_candidate_dist(&draft_cands, &params);
        let bonus_p = vec![(99, 1.0f32)];
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let trials = 250_000usize;
        let mut counts = std::collections::HashMap::<i32, usize>::new();
        for _ in 0..trials {
            let x = sample_from_dist(&q, &mut rng) as i64;
            let (na, tok) = verify_speculative_sampling(&[x], &[q.clone()], &[p.clone(), bonus_p.clone()], &mut rng);
            let emitted = if na == 1 { x as i32 } else { tok };
            *counts.entry(emitted).or_insert(0) += 1;
        }
        let mut tv = 0.0f64;
        for &(v, pv) in &p {
            let emp = (*counts.get(&v).unwrap_or(&0) as f64) / (trials as f64);
            let err = (emp - pv as f64).abs();
            assert!(err < 0.004, "tok {} emp={:.5} target={:.5} err={:.5}", v, emp, pv, err);
            tv += 0.5 * err;
        }
        assert_eq!(*counts.get(&80).unwrap_or(&0), 0, "out-of-support draft token must never be emitted");
        assert!(tv < 0.01, "TV distance too large: {}", tv);
    }

    #[test]
    fn spec_stats_mean_accept_tracks_steps_and_decode_fallback() {
        let mut st = SpecStats::default();
        assert_eq!(st.mean_accept(), 0.0);
        st.record_decode_step();
        assert!((st.mean_accept() - 1.0).abs() < 1e-9);
        st.record_spec_step(5);
        st.record_spec_step(9);
        assert_eq!(st.spec_steps, 2);
        assert_eq!(st.spec_emitted_tokens, 14);
        assert!((st.mean_accept() - 7.0).abs() < 1e-9);
    }
}

pub fn parse_strict_content_length_header(prev: Option<usize>, raw: &str) -> Result<usize, &'static str> {
    let vs = raw.trim();
    if vs.is_empty() || !vs.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid content-length");
    }
    let parsed = vs.parse::<usize>().map_err(|_| "content-length overflow")?;
    if let Some(p) = prev {
        if p != parsed {
            return Err("conflicting content-length");
        }
    }
    Ok(parsed)
}

pub fn validate_transfer_encoding(has_te: bool, has_cl: bool) -> Result<(), (&'static str, &'static str)> {
    if has_te {
        if has_cl {
            return Err(("400 Bad Request", "conflicting transfer-encoding and content-length"));
        }
        return Err(("501 Not Implemented", "transfer-encoding not supported"));
    }
    Ok(())
}

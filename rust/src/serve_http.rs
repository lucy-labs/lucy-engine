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
        pub fn as_f64(&self) -> Option<f64> { match self { JsonVal::Num(n) => Some(*n), _ => None } }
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
    pub fn parse(s: &str) -> Result<JsonVal, String> {
        let mut p = JsonParser { s: s.as_bytes(), i: 0 };
        let v = p.parse_val()?;
        p.skip_ws();
        if p.i != p.s.len() {
            return Err("trailing characters after JSON value".to_string());
        }
        Ok(v)
    }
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

pub use crate::sampling::{
    build_candidate_dist, sample_from_candidates, sample_from_dist, splitmix64,
    verify_speculative_sampling, SamplingParams,
};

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

// ============================================================================
// Unified HTTP Serving Layer (`UnifiedHttpBackend` + `serve_unified_http`)
// Single implementation for OpenAI, Anthropic, Ollama, Built-in Web UI & CORS
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamRecvErr {
    Timeout,
    Disconnected,
}

#[derive(Debug, Clone)]
pub enum UnifiedStreamDelta {
    Reasoning(String),
    Content(String),
    Done {
        prompt_tokens: usize,
        completion_tokens: usize,
        finish_reason: &'static str,
        spec_steps: usize,
        spec_emitted_tokens: usize,
    },
    Error(String),
}

pub trait UnifiedTokenStream: Send {
    /// Wait up to `timeout` for the next batch of stream events.
    /// On completion, any pending splitter / stop buffers must be emitted before `Done`.
    fn next_events(&mut self, timeout: std::time::Duration) -> Result<Vec<UnifiedStreamDelta>, StreamRecvErr>;
}

pub struct UnifiedGenStart {
    pub model: String,
    pub stream: bool,
    pub prompt_tokens: usize,
    pub rx: Box<dyn UnifiedTokenStream>,
    pub cancel: Arc<std::sync::atomic::AtomicBool>,
}

pub trait UnifiedHttpBackend: Send + Sync + 'static {
    fn model_name(&self) -> &str;
    fn max_seq(&self) -> usize;
    fn has_vision(&self) -> bool;
    fn id_prefix(&self) -> &'static str;
    fn thread_name(&self) -> &'static str {
        "lucy-http"
    }
    fn is_healthy(&self) -> bool;
    fn health_json(&self) -> String;
    fn startup_banner(&self, bind_addr: &str) -> String {
        format!(
            "[Lucy HTTP] http://{} 대기 중 (model={}, max_seq={}, vision={})",
            bind_addr,
            self.model_name(),
            self.max_seq(),
            self.has_vision()
        )
    }
    /// Parse an OpenAI-formatted JSON body (Anthropic/Ollama bodies are already translated),
    /// encode images, tokenize, validate context length, and enqueue generation.
    fn start_chat_request(&self, openai_body: &str) -> Result<UnifiedGenStart, (&'static str, String)>;
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnifiedApiStyle {
    OpenAi,
    Anthropic,
    OllamaChat,
    OllamaGenerate,
}

fn write_unified_json(stream: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status,
        body.len(),
        body
    );
    stream.write_all(resp.as_bytes())
}

fn write_unified_api_error(
    stream: &mut TcpStream,
    style: UnifiedApiStyle,
    status: &str,
    msg: &str,
) -> std::io::Result<()> {
    let esc = json_escape(msg);
    let body = match style {
        UnifiedApiStyle::Anthropic => {
            let etype = if status.starts_with('5') {
                "api_error"
            } else {
                "invalid_request_error"
            };
            format!(
                "{{\"type\":\"error\",\"error\":{{\"type\":\"{}\",\"message\":\"{}\"}}}}",
                etype, esc
            )
        }
        UnifiedApiStyle::OllamaChat | UnifiedApiStyle::OllamaGenerate => {
            crate::compat_api::format_ollama_error(msg).trim_end().to_string()
        }
        UnifiedApiStyle::OpenAi => format!("{{\"error\":{{\"message\":\"{}\"}}}}", esc),
    };
    write_unified_json(stream, status, &body)
}

struct CancelOnDrop {
    flag: Arc<std::sync::atomic::AtomicBool>,
    armed: bool,
}

impl CancelOnDrop {
    fn new(flag: Arc<std::sync::atomic::AtomicBool>) -> Self {
        Self { flag, armed: true }
    }
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Ordering::Release);
        }
    }
}

fn build_unified_usage_json(pt: usize, ct: usize, s_steps: usize, s_emit: usize) -> String {
    if s_steps > 0 {
        format!(
            "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"spec_steps\":{},\"spec_emitted_tokens\":{},\"spec_mean_accept\":{:.4}}}",
            pt,
            ct,
            pt + ct,
            s_steps,
            s_emit,
            (s_emit as f64) / (s_steps as f64)
        )
    } else {
        format!(
            "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}",
            pt,
            ct,
            pt + ct
        )
    }
}

struct UnifiedConnGuard(Arc<AtomicUsize>);
impl Drop for UnifiedConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Handle a single HTTP/1.1 connection using any `UnifiedHttpBackend`.
pub fn handle_unified_http_conn(
    mut stream: TcpStream,
    backend: &dyn UnifiedHttpBackend,
    req_seq: &AtomicU64,
) -> std::io::Result<()> {
    use std::time::{Duration, Instant};
    const MAX_HDR_BYTES: usize = 256 * 1024;
    const MAX_HEADERS: usize = 128;
    const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;

    stream.set_read_timeout(Some(Duration::from_secs(30))).ok();
    stream.set_write_timeout(Some(Duration::from_secs(60))).ok();
    let mut buf = Vec::with_capacity(8192);
    let mut tmp = [0u8; 4096];
    let mut header_end = None;
    let hdr_deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let now = Instant::now();
        if now >= hdr_deadline {
            return write_unified_json(&mut stream, "408 Request Timeout", "{\"error\":\"header read timeout\"}");
        }
        let rem_dur = hdr_deadline.saturating_duration_since(now).max(Duration::from_millis(1));
        stream.set_read_timeout(Some(rem_dur)).ok();
        let n = match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(ref e)
                if e.kind() == std::io::ErrorKind::TimedOut
                    || e.kind() == std::io::ErrorKind::WouldBlock =>
            {
                return write_unified_json(&mut stream, "408 Request Timeout", "{\"error\":\"header read timeout\"}");
            }
            Err(_) => return Ok(()),
        };
        let scan_from = buf.len().saturating_sub(3);
        buf.extend_from_slice(&tmp[..n]);
        if let Some(rel) = buf[scan_from..].windows(4).position(|w| w == b"\r\n\r\n") {
            let pos = scan_from + rel;
            if pos > MAX_HDR_BYTES {
                return write_unified_json(
                    &mut stream,
                    "431 Request Header Fields Too Large",
                    "{\"error\":\"header too large\"}",
                );
            }
            header_end = Some(pos + 4);
            break;
        }
        if buf.len() > MAX_HDR_BYTES {
            return write_unified_json(
                &mut stream,
                "431 Request Header Fields Too Large",
                "{\"error\":\"header too large\"}",
            );
        }
    }
    let hend = match header_end {
        Some(p) => p,
        None => return Ok(()),
    };
    let hdr = String::from_utf8_lossy(&buf[..hend - 4]).to_string();
    let mut lines = hdr.split("\r\n");
    let first = lines.next().unwrap_or("");
    if first.as_bytes().iter().any(|&b| b == b'\r' || b == b'\n') {
        return write_unified_json(
            &mut stream,
            "400 Bad Request",
            "{\"error\":\"invalid bare CR/LF in request line\"}",
        );
    }
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = match parts.next() {
        Some(p) if !p.is_empty() => p.split('?').next().unwrap_or(p),
        _ => return write_unified_json(&mut stream, "400 Bad Request", "{\"error\":\"missing request path\"}"),
    };
    let mut content_len: Option<usize> = None;
    let mut has_te = false;
    let mut accept_hdr: Option<String> = None;
    let mut hdr_count = 0usize;
    for l in lines {
        if l.is_empty() {
            continue;
        }
        if l.as_bytes().iter().any(|&b| b == b'\r' || b == b'\n') {
            return write_unified_json(
                &mut stream,
                "400 Bad Request",
                "{\"error\":\"invalid bare CR/LF in header\"}",
            );
        }
        hdr_count += 1;
        if hdr_count > MAX_HEADERS {
            return write_unified_json(
                &mut stream,
                "431 Request Header Fields Too Large",
                "{\"error\":\"too many headers\"}",
            );
        }
        let (k, v) = match l.split_once(':') {
            Some(kv) => kv,
            None => return write_unified_json(&mut stream, "400 Bad Request", "{\"error\":\"malformed header line\"}"),
        };
        let kt = k.trim();
        if kt.is_empty() {
            return write_unified_json(&mut stream, "400 Bad Request", "{\"error\":\"empty header name\"}");
        }
        if kt.eq_ignore_ascii_case("content-length") {
            match parse_strict_content_length_header(content_len, v) {
                Ok(parsed) => content_len = Some(parsed),
                Err(msg) => {
                    let body = format!("{{\"error\":\"{}\"}}", json_escape(msg));
                    return write_unified_json(&mut stream, "400 Bad Request", &body);
                }
            }
        } else if kt.eq_ignore_ascii_case("transfer-encoding") {
            has_te = true;
        } else if kt.eq_ignore_ascii_case("accept") {
            accept_hdr = Some(v.trim().to_string());
        }
    }
    if let Err((st, msg)) = validate_transfer_encoding(has_te, content_len.is_some()) {
        let body = format!("{{\"error\":\"{}\"}}", json_escape(msg));
        return write_unified_json(&mut stream, st, &body);
    }
    let clen = content_len.unwrap_or(0);
    if clen > MAX_BODY_BYTES {
        return write_unified_json(&mut stream, "413 Payload Too Large", "{\"error\":\"body too large\"}");
    }
    let total_need = match hend.checked_add(clen) {
        Some(t) => t,
        None => {
            return write_unified_json(
                &mut stream,
                "413 Payload Too Large",
                "{\"error\":\"content-length overflow\"}",
            );
        }
    };
    let body_deadline = Instant::now() + Duration::from_secs(60);
    while buf.len() < total_need {
        let now = Instant::now();
        if now >= body_deadline {
            return write_unified_json(&mut stream, "408 Request Timeout", "{\"error\":\"body read timeout\"}");
        }
        let rem_dur = body_deadline.saturating_duration_since(now).max(Duration::from_millis(1));
        stream.set_read_timeout(Some(rem_dur)).ok();
        let take = (total_need - buf.len()).min(tmp.len());
        let n = match stream.read(&mut tmp[..take]) {
            Ok(0) => {
                return write_unified_json(
                    &mut stream,
                    "408 Request Timeout",
                    "{\"error\":\"incomplete request body\"}",
                );
            }
            Ok(n) => n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(ref e)
                if e.kind() == std::io::ErrorKind::TimedOut
                    || e.kind() == std::io::ErrorKind::WouldBlock =>
            {
                return write_unified_json(&mut stream, "408 Request Timeout", "{\"error\":\"body read timeout\"}");
            }
            Err(_) => return Ok(()),
        };
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = String::from_utf8_lossy(&buf[hend..total_need]).to_string();

    let model_name = backend.model_name();
    let has_vision = backend.has_vision();
    let max_seq = backend.max_seq();

    if method == "OPTIONS" {
        return crate::compat_api::write_cors_preflight(&mut stream);
    }
    if method == "GET"
        && (path == "/ui"
            || (path == "/" && crate::compat_api::wants_html(accept_hdr.as_deref())))
    {
        return crate::compat_api::write_html_resp(&mut stream, crate::compat_api::PLAYGROUND_HTML);
    }
    if method == "GET" && (path == "/health" || path == "/") {
        if !backend.is_healthy() {
            return write_unified_json(
                &mut stream,
                "503 Service Unavailable",
                "{\"status\":\"unhealthy\"}",
            );
        }
        let js = backend.health_json();
        return write_unified_json(&mut stream, "200 OK", &js);
    }
    if method == "GET" && path == "/v1/models" {
        let js = format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"lucy-engine\",\"capabilities\":{{\"vision\":{}}}}}]}}",
            json_escape(model_name),
            has_vision
        );
        return write_unified_json(&mut stream, "200 OK", &js);
    }
    if method == "GET" && path == "/api/version" {
        return crate::compat_api::write_json_ok(&mut stream, crate::compat_api::ollama_version_json());
    }
    if method == "GET" && path == "/api/tags" {
        return crate::compat_api::write_json_ok(
            &mut stream,
            &crate::compat_api::ollama_tags_json(model_name, has_vision),
        );
    }
    if method == "POST" && path == "/api/show" {
        return crate::compat_api::write_json_ok(
            &mut stream,
            &crate::compat_api::ollama_show_json(model_name, max_seq, has_vision),
        );
    }

    let api_style = if method == "POST" && path == "/v1/chat/completions" {
        Some(UnifiedApiStyle::OpenAi)
    } else if method == "POST" && path == "/v1/messages" {
        Some(UnifiedApiStyle::Anthropic)
    } else if method == "POST" && path == "/api/chat" {
        Some(UnifiedApiStyle::OllamaChat)
    } else if method == "POST" && path == "/api/generate" {
        Some(UnifiedApiStyle::OllamaGenerate)
    } else {
        None
    };
    let style = match api_style {
        Some(s) => s,
        None => return write_unified_json(&mut stream, "404 Not Found", "{\"error\":\"not found\"}"),
    };

    let eff_body = match style {
        UnifiedApiStyle::OpenAi => body,
        UnifiedApiStyle::Anthropic => match crate::compat_api::anthropic_to_openai_json(&body, model_name) {
            Ok((oai, _, _)) => oai,
            Err(e) => return write_unified_api_error(&mut stream, style, "400 Bad Request", &e),
        },
        UnifiedApiStyle::OllamaChat => match crate::compat_api::ollama_to_openai_json(&body, model_name, false) {
            Ok((oai, _, _)) => oai,
            Err(e) => return write_unified_api_error(&mut stream, style, "400 Bad Request", &e),
        },
        UnifiedApiStyle::OllamaGenerate => match crate::compat_api::ollama_to_openai_json(&body, model_name, true) {
            Ok((oai, _, _)) => oai,
            Err(e) => return write_unified_api_error(&mut stream, style, "400 Bad Request", &e),
        },
    };

    let gen = match backend.start_chat_request(&eff_body) {
        Ok(g) => g,
        Err((status, msg)) => return write_unified_api_error(&mut stream, style, status, &msg),
    };
    let UnifiedGenStart {
        model: req_model,
        stream: do_stream,
        prompt_tokens: prompt_len_in,
        mut rx,
        cancel,
    } = gen;
    let mut cancel_guard = CancelOnDrop::new(Arc::clone(&cancel));

    let seq_id = req_seq.fetch_add(1, Ordering::Relaxed);
    let prefix = backend.id_prefix();
    let cid = if style == UnifiedApiStyle::Anthropic {
        format!("msg_{}_{}", prefix, seq_id)
    } else {
        format!("chatcmpl-{}-{}", prefix, seq_id)
    };
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let token_timeout = Duration::from_secs(120);
    let model_esc = json_escape(&req_model);

    if do_stream {
        match style {
            UnifiedApiStyle::OpenAi => {
                stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
                )?;
                let init_ev = format!(
                    "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n",
                    cid, created, model_esc
                );
                if stream.write_all(init_ev.as_bytes()).is_err() {
                    cancel.store(true, Ordering::Release);
                    return Ok(());
                }
                let _ = stream.flush();
                loop {
                    match rx.next_events(token_timeout) {
                        Ok(events) => {
                            for ev in events {
                                match ev {
                                    UnifiedStreamDelta::Reasoning(s) => {
                                        if s.is_empty() {
                                            continue;
                                        }
                                        let line = format!(
                                            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                                            cid, created, model_esc, json_escape(&s)
                                        );
                                        if stream.write_all(line.as_bytes()).is_err() {
                                            cancel.store(true, Ordering::Release);
                                            return Ok(());
                                        }
                                        let _ = stream.flush();
                                    }
                                    UnifiedStreamDelta::Content(s) => {
                                        if s.is_empty() {
                                            continue;
                                        }
                                        let line = format!(
                                            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                                            cid, created, model_esc, json_escape(&s)
                                        );
                                        if stream.write_all(line.as_bytes()).is_err() {
                                            cancel.store(true, Ordering::Release);
                                            return Ok(());
                                        }
                                        let _ = stream.flush();
                                    }
                                    UnifiedStreamDelta::Done {
                                        prompt_tokens,
                                        completion_tokens,
                                        finish_reason,
                                        spec_steps,
                                        spec_emitted_tokens,
                                    } => {
                                        cancel_guard.disarm();
                                        let usage_js = build_unified_usage_json(
                                            prompt_tokens,
                                            completion_tokens,
                                            spec_steps,
                                            spec_emitted_tokens,
                                        );
                                        let fin = format!(
                                            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}],\"usage\":{}}}\n\ndata: [DONE]\n\n",
                                            cid, created, model_esc, finish_reason, usage_js
                                        );
                                        let _ = stream.write_all(fin.as_bytes());
                                        let _ = stream.flush();
                                        return Ok(());
                                    }
                                    UnifiedStreamDelta::Error(err) => {
                                        let eev = format!(
                                            "data: {{\"error\":{{\"message\":\"{}\"}}}}\n\ndata: [DONE]\n\n",
                                            json_escape(&err)
                                        );
                                        let _ = stream.write_all(eev.as_bytes());
                                        let _ = stream.flush();
                                        return Ok(());
                                    }
                                }
                            }
                        }
                        Err(StreamRecvErr::Timeout) => {
                            cancel.store(true, Ordering::Release);
                            let _ = stream.write_all(
                                b"data: {\"error\":{\"message\":\"inference timeout\"}}\n\ndata: [DONE]\n\n",
                            );
                            let _ = stream.flush();
                            return Ok(());
                        }
                        Err(StreamRecvErr::Disconnected) => {
                            let _ = stream.write_all(
                                b"data: {\"error\":{\"message\":\"worker stream terminated without completion\"}}\n\ndata: [DONE]\n\n",
                            );
                            let _ = stream.flush();
                            return Ok(());
                        }
                    }
                }
            }
            UnifiedApiStyle::Anthropic => {
                let mut aw = crate::compat_api::AnthropicSseWriter::new();
                if aw.write_headers_and_start(&mut stream, &cid, &req_model, prompt_len_in).is_err() {
                    cancel.store(true, Ordering::Release);
                    return Ok(());
                }
                loop {
                    match rx.next_events(token_timeout) {
                        Ok(events) => {
                            for ev in events {
                                match ev {
                                    UnifiedStreamDelta::Reasoning(s) => {
                                        if !s.is_empty() && aw.write_thinking(&mut stream, &s).is_err() {
                                            cancel.store(true, Ordering::Release);
                                            return Ok(());
                                        }
                                    }
                                    UnifiedStreamDelta::Content(s) => {
                                        if !s.is_empty() && aw.write_text(&mut stream, &s).is_err() {
                                            cancel.store(true, Ordering::Release);
                                            return Ok(());
                                        }
                                    }
                                    UnifiedStreamDelta::Done {
                                        completion_tokens,
                                        finish_reason,
                                        ..
                                    } => {
                                        cancel_guard.disarm();
                                        let _ = aw.finish(&mut stream, finish_reason, completion_tokens);
                                        return Ok(());
                                    }
                                    UnifiedStreamDelta::Error(err) => {
                                        cancel.store(true, Ordering::Release);
                                        let _ = aw.write_error(&mut stream, &err);
                                        return Ok(());
                                    }
                                }
                            }
                        }
                        Err(StreamRecvErr::Timeout) => {
                            cancel.store(true, Ordering::Release);
                            let _ = aw.write_error(&mut stream, "inference timeout");
                            return Ok(());
                        }
                        Err(StreamRecvErr::Disconnected) => {
                            let _ = aw.write_error(&mut stream, "worker stream terminated without completion");
                            return Ok(());
                        }
                    }
                }
            }
            UnifiedApiStyle::OllamaChat | UnifiedApiStyle::OllamaGenerate => {
                let is_gen = style == UnifiedApiStyle::OllamaGenerate;
                if crate::compat_api::write_ollama_ndjson_headers(&mut stream).is_err() {
                    cancel.store(true, Ordering::Release);
                    return Ok(());
                }
                loop {
                    match rx.next_events(token_timeout) {
                        Ok(events) => {
                            for ev in events {
                                match ev {
                                    UnifiedStreamDelta::Reasoning(s) => {
                                        if s.is_empty() {
                                            continue;
                                        }
                                        let line = crate::compat_api::format_ollama_chunk(
                                            &req_model, is_gen, "", &s, false, 0, 0,
                                        );
                                        if stream.write_all(line.as_bytes()).is_err() {
                                            cancel.store(true, Ordering::Release);
                                            return Ok(());
                                        }
                                        let _ = stream.flush();
                                    }
                                    UnifiedStreamDelta::Content(s) => {
                                        if s.is_empty() {
                                            continue;
                                        }
                                        let line = crate::compat_api::format_ollama_chunk(
                                            &req_model, is_gen, &s, "", false, 0, 0,
                                        );
                                        if stream.write_all(line.as_bytes()).is_err() {
                                            cancel.store(true, Ordering::Release);
                                            return Ok(());
                                        }
                                        let _ = stream.flush();
                                    }
                                    UnifiedStreamDelta::Done {
                                        prompt_tokens,
                                        completion_tokens,
                                        finish_reason,
                                        ..
                                    } => {
                                        cancel_guard.disarm();
                                        let fin = crate::compat_api::format_ollama_chunk_with_reason(
                                            &req_model,
                                            is_gen,
                                            "",
                                            "",
                                            true,
                                            finish_reason,
                                            prompt_tokens,
                                            completion_tokens,
                                        );
                                        let _ = stream.write_all(fin.as_bytes());
                                        let _ = stream.flush();
                                        return Ok(());
                                    }
                                    UnifiedStreamDelta::Error(err) => {
                                        cancel.store(true, Ordering::Release);
                                        let eline = crate::compat_api::format_ollama_error(&err);
                                        let _ = stream.write_all(eline.as_bytes());
                                        let _ = stream.flush();
                                        return Ok(());
                                    }
                                }
                            }
                        }
                        Err(StreamRecvErr::Timeout) => {
                            cancel.store(true, Ordering::Release);
                            let eline = crate::compat_api::format_ollama_error("inference timeout");
                            let _ = stream.write_all(eline.as_bytes());
                            let _ = stream.flush();
                            return Ok(());
                        }
                        Err(StreamRecvErr::Disconnected) => {
                            let eline = crate::compat_api::format_ollama_error(
                                "worker stream terminated without completion",
                            );
                            let _ = stream.write_all(eline.as_bytes());
                            let _ = stream.flush();
                            return Ok(());
                        }
                    }
                }
            }
        }
    }

    // Non-streaming response path
    let mut full_reason = String::new();
    let mut full_content = String::new();
    let mut ptoks = 0usize;
    let mut ctoks = 0usize;
    let mut s_steps = 0usize;
    let mut s_emit = 0usize;
    let mut freason = "stop";
    let mut saw_done = false;
    'ns: loop {
        match rx.next_events(token_timeout) {
            Ok(events) => {
                for ev in events {
                    match ev {
                        UnifiedStreamDelta::Reasoning(s) => full_reason.push_str(&s),
                        UnifiedStreamDelta::Content(s) => full_content.push_str(&s),
                        UnifiedStreamDelta::Done {
                            prompt_tokens,
                            completion_tokens,
                            finish_reason,
                            spec_steps,
                            spec_emitted_tokens,
                        } => {
                            ptoks = prompt_tokens;
                            ctoks = completion_tokens;
                            freason = finish_reason;
                            s_steps = spec_steps;
                            s_emit = spec_emitted_tokens;
                            cancel_guard.disarm();
                            saw_done = true;
                            break 'ns;
                        }
                        UnifiedStreamDelta::Error(err) => {
                            return write_unified_api_error(
                                &mut stream,
                                style,
                                "500 Internal Server Error",
                                &err,
                            );
                        }
                    }
                }
            }
            Err(StreamRecvErr::Timeout) => {
                cancel.store(true, Ordering::Release);
                return write_unified_api_error(
                    &mut stream,
                    style,
                    "504 Gateway Timeout",
                    "inference timeout",
                );
            }
            Err(StreamRecvErr::Disconnected) => break 'ns,
        }
    }
    if !saw_done {
        return write_unified_api_error(
            &mut stream,
            style,
            "500 Internal Server Error",
            "worker stream terminated without completion",
        );
    }
    match style {
        UnifiedApiStyle::OpenAi => {
            let rfield = if full_reason.is_empty() {
                String::new()
            } else {
                format!(",\"reasoning_content\":\"{}\"", json_escape(&full_reason))
            };
            let usage_js = build_unified_usage_json(ptoks, ctoks, s_steps, s_emit);
            let js = format!(
                "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"{}}},\"finish_reason\":\"{}\"}}],\"usage\":{}}}",
                cid,
                created,
                model_esc,
                json_escape(&full_content),
                rfield,
                freason,
                usage_js
            );
            write_unified_json(&mut stream, "200 OK", &js)
        }
        UnifiedApiStyle::Anthropic => {
            let js = crate::compat_api::format_anthropic_nonstream(
                &cid,
                &req_model,
                &full_reason,
                &full_content,
                freason,
                ptoks,
                ctoks,
            );
            write_unified_json(&mut stream, "200 OK", &js)
        }
        UnifiedApiStyle::OllamaChat | UnifiedApiStyle::OllamaGenerate => {
            let js = crate::compat_api::format_ollama_chunk_with_reason(
                &req_model,
                style == UnifiedApiStyle::OllamaGenerate,
                &full_content,
                &full_reason,
                true,
                freason,
                ptoks,
                ctoks,
            );
            write_unified_json(&mut stream, "200 OK", js.trim_end())
        }
    }
}

/// Bind `bind_addr` and serve requests for any `UnifiedHttpBackend` with connection limiting.
pub fn serve_unified_http(
    bind_addr: &str,
    backend: Arc<dyn UnifiedHttpBackend>,
    max_conns: usize,
) -> Result<(), String> {
    let listener = std::net::TcpListener::bind(bind_addr)
        .map_err(|e| format!("바인드 실패 ({}): {}", bind_addr, e))?;
    let req_seq = Arc::new(AtomicU64::new(1));
    let active_conns = Arc::new(AtomicUsize::new(0));
    eprintln!("{}", backend.startup_banner(bind_addr));
    let limit = max_conns.max(1);
    for conn in listener.incoming() {
        let mut stream = match conn {
            Ok(s) => s,
            Err(_) => continue,
        };
        let _ = stream.set_nodelay(true);
        let prev = active_conns.fetch_add(1, Ordering::AcqRel);
        if prev >= limit {
            active_conns.fetch_sub(1, Ordering::AcqRel);
            let _ = write_unified_json(
                &mut stream,
                "503 Service Unavailable",
                "{\"error\":\"too many concurrent connections\"}",
            );
            continue;
        }
        let guard = UnifiedConnGuard(Arc::clone(&active_conns));
        let backend_c = Arc::clone(&backend);
        let seq_c = Arc::clone(&req_seq);
        let tname = backend.thread_name().to_string();
        if let Err(e) = std::thread::Builder::new().name(tname).spawn(move || {
            let _g = guard;
            let _ = handle_unified_http_conn(stream, backend_c.as_ref(), &seq_c);
        }) {
            eprintln!("[WARN][Lucy HTTP] worker thread spawn failed: {}", e);
        }
    }
    Ok(())
}

#[cfg(test)]
mod unified_http_tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicBool;

    struct MockStream {
        batches: VecDeque<Result<Vec<UnifiedStreamDelta>, StreamRecvErr>>,
    }

    impl UnifiedTokenStream for MockStream {
        fn next_events(
            &mut self,
            _timeout: std::time::Duration,
        ) -> Result<Vec<UnifiedStreamDelta>, StreamRecvErr> {
            self.batches.pop_front().unwrap_or(Err(StreamRecvErr::Disconnected))
        }
    }

    struct MockBackend {
        healthy: AtomicBool,
        last_cancel: Mutex<Option<Arc<AtomicBool>>>,
    }

    impl UnifiedHttpBackend for MockBackend {
        fn model_name(&self) -> &str {
            "mock-vlm-95b"
        }
        fn max_seq(&self) -> usize {
            131072
        }
        fn has_vision(&self) -> bool {
            true
        }
        fn id_prefix(&self) -> &'static str {
            "mock"
        }
        fn is_healthy(&self) -> bool {
            self.healthy.load(Ordering::Relaxed)
        }
        fn health_json(&self) -> String {
            "{\"status\":\"ok\",\"engine\":\"mock-unified\"}".to_string()
        }
        fn start_chat_request(&self, openai_body: &str) -> Result<UnifiedGenStart, (&'static str, String)> {
            let mut p = JsonParser { s: openai_body.as_bytes(), i: 0 };
            let root = p.parse_val().map_err(|e| ("400 Bad Request", e))?;
            let stream = root.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let model = root
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or("mock-vlm-95b")
                .to_string();
            let prompt_txt = openai_body.to_string();
            let mut batches = VecDeque::new();
            if prompt_txt.contains("TRIGGER_ERR") {
                batches.push_back(Ok(vec![UnifiedStreamDelta::Content("partial".into())]));
                batches.push_back(Ok(vec![UnifiedStreamDelta::Error("cuda oom".into())]));
            } else if prompt_txt.contains("TRIGGER_DROP") {
                batches.push_back(Ok(vec![UnifiedStreamDelta::Content("half".into())]));
            } else if prompt_txt.contains("TRIGGER_LEN") {
                batches.push_back(Ok(vec![UnifiedStreamDelta::Content("truncated".into())]));
                batches.push_back(Ok(vec![UnifiedStreamDelta::Done {
                    prompt_tokens: 12,
                    completion_tokens: 4,
                    finish_reason: "length",
                    spec_steps: 0,
                    spec_emitted_tokens: 0,
                }]));
            } else {
                batches.push_back(Ok(vec![UnifiedStreamDelta::Reasoning("thinking...".into())]));
                batches.push_back(Ok(vec![UnifiedStreamDelta::Content("Hello Lucy!".into())]));
                batches.push_back(Ok(vec![UnifiedStreamDelta::Done {
                    prompt_tokens: 12,
                    completion_tokens: 4,
                    finish_reason: "stop",
                    spec_steps: 2,
                    spec_emitted_tokens: 4,
                }]));
            }
            let cancel = Arc::new(AtomicBool::new(false));
            *self.last_cancel.lock().unwrap() = Some(Arc::clone(&cancel));
            Ok(UnifiedGenStart {
                model,
                stream,
                prompt_tokens: 12,
                rx: Box::new(MockStream { batches }),
                cancel,
            })
        }
    }

    fn send_one(backend: &Arc<MockBackend>, raw_req: &str) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let b = Arc::clone(backend);
        let seq = Arc::new(AtomicU64::new(1));
        let th = std::thread::spawn(move || {
            let (s, _) = listener.accept().unwrap();
            let _ = handle_unified_http_conn(s, b.as_ref(), &seq);
        });
        let mut cli = TcpStream::connect(addr).unwrap();
        cli.write_all(raw_req.as_bytes()).unwrap();
        let mut resp = String::new();
        cli.read_to_string(&mut resp).unwrap();
        th.join().unwrap();
        resp
    }

    #[test]
    fn test_unified_http_routes_protocols_and_error_isolation() {
        let backend = Arc::new(MockBackend { healthy: AtomicBool::new(true), last_cancel: Mutex::new(None) });

        // Health 200 & unhealthy 503
        let r = send_one(&backend, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(r.starts_with("HTTP/1.1 200 OK") && r.contains("mock-unified"));
        backend.healthy.store(false, Ordering::Relaxed);
        let r503 = send_one(&backend, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(r503.starts_with("HTTP/1.1 503 Service Unavailable"));
        backend.healthy.store(true, Ordering::Relaxed);

        // Web UI, Models, Ollama metadata, CORS
        let ui = send_one(&backend, "GET /ui HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(ui.starts_with("HTTP/1.1 200 OK") && ui.contains("text/html"));
        let models = send_one(&backend, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(models.contains("mock-vlm-95b") && models.contains("\"vision\":true"));
        let tags = send_one(&backend, "GET /api/tags HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(tags.starts_with("HTTP/1.1 200 OK") && tags.contains("mock-vlm-95b"));
        let opt = send_one(&backend, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(opt.starts_with("HTTP/1.1 204") && opt.contains("Access-Control-Allow-Origin"));

        // OpenAI non-stream & stream
        let oai_body = r#"{"model":"mock-vlm-95b","messages":[{"role":"user","content":"hi"}],"stream":false}"#;
        let oai_req = format!("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}", oai_body.len(), oai_body);
        let oai = send_one(&backend, &oai_req);
        assert!(oai.starts_with("HTTP/1.1 200 OK") && oai.contains("Hello Lucy!") && oai.contains("thinking...") && oai.contains("spec_mean_accept"));

        let oai_s_body = r#"{"model":"mock-vlm-95b","messages":[{"role":"user","content":"hi"}],"stream":true}"#;
        let oai_s_req = format!("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}", oai_s_body.len(), oai_s_body);
        let oai_s = send_one(&backend, &oai_s_req);
        assert!(oai_s.contains("text/event-stream") && oai_s.contains("Hello Lucy!") && oai_s.contains("data: [DONE]"));

        // Anthropic non-stream & mid-stream error isolation (must NOT emit message_stop)
        let ant_body = r#"{"model":"mock-vlm-95b","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}"#;
        let ant_req = format!("POST /v1/messages HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}", ant_body.len(), ant_body);
        let ant = send_one(&backend, &ant_req);
        assert!(ant.starts_with("HTTP/1.1 200 OK") && ant.contains("Hello Lucy!"));

        let ant_err_body = r#"{"model":"mock-vlm-95b","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"TRIGGER_ERR"}]}"#;
        let ant_err_req = format!("POST /v1/messages HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}", ant_err_body.len(), ant_err_body);
        let ant_err = send_one(&backend, &ant_err_req);
        assert!(ant_err.contains("event: error") && ant_err.contains("cuda oom") && !ant_err.contains("message_stop"));

        // Ollama stream & mid-stream error isolation (must NOT emit done:true)
        let oll_err_body = r#"{"model":"mock-vlm-95b","stream":true,"messages":[{"role":"user","content":"TRIGGER_DROP"}]}"#;
        let oll_err_req = format!("POST /api/chat HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}", oll_err_body.len(), oll_err_body);
        let oll_err = send_one(&backend, &oll_err_req);
        assert!(oll_err.contains("\"error\"") && !oll_err.contains("\"done\":true"));

        assert!(backend.last_cancel.lock().unwrap().as_ref().unwrap().load(Ordering::Acquire));

        // Ollama length finish_reason propagation (non-stream & stream)
        let oll_len_body = r#"{"model":"mock-vlm-95b","stream":false,"messages":[{"role":"user","content":"TRIGGER_LEN"}]}"#;
        let oll_len_req = format!("POST /api/chat HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}", oll_len_body.len(), oll_len_body);
        let oll_len = send_one(&backend, &oll_len_req);
        assert!(oll_len.contains(r#""done_reason":"length""#));
        assert!(!backend.last_cancel.lock().unwrap().as_ref().unwrap().load(Ordering::Acquire));

        let oll_lens_body = r#"{"model":"mock-vlm-95b","stream":true,"messages":[{"role":"user","content":"TRIGGER_LEN"}]}"#;
        let oll_lens_req = format!("POST /api/chat HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}", oll_lens_body.len(), oll_lens_body);
        let oll_lens = send_one(&backend, &oll_lens_req);
        assert!(oll_lens.contains(r#""done_reason":"length""#));

        // Ollama non-stream HTTP error uses flat string format {"error":"..."}
        let oll_ns_err_body = r#"{"model":"mock-vlm-95b","stream":false,"messages":[{"role":"user","content":"TRIGGER_ERR"}]}"#;
        let oll_ns_err_req = format!("POST /api/chat HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}", oll_ns_err_body.len(), oll_ns_err_body);
        let oll_ns_err = send_one(&backend, &oll_ns_err_req);
        assert!(oll_ns_err.starts_with("HTTP/1.1 500") && oll_ns_err.contains(r#"{"error":"cuda oom"}"#));
        assert!(backend.last_cancel.lock().unwrap().as_ref().unwrap().load(Ordering::Acquire));

        // Strict framing guards: conflicting Content-Length -> 400, Transfer-Encoding -> 501
        let bad_cl = send_one(&backend, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 9\r\n\r\nhello");
        assert!(bad_cl.starts_with("HTTP/1.1 400 Bad Request"));
        let bad_te = send_one(&backend, "POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
        assert!(bad_te.starts_with("HTTP/1.1 501 Not Implemented"));
    }
}

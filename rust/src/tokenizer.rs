//! 파이썬/외부 크레이트 0% 순수 러스트 HuggingFace `tokenizer.json` 로더 + ByteLevel BPE + Qwen3 채팅 템플릿.
//! 27B(`./models/qwen-27b-nvfp4/tokenizer.json`)와 QwenNext-Flash(`./models/qwen4-moe-awq-g32/tokenizer.json`)의 248,044 어휘·247,587 병합·33 특수토큰을 그대로 로드.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// GPT-2 / Qwen ByteLevel BPE의 256바이트 <-> 유니코드 문자 전단사 표.
pub fn build_byte_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' { bs.push(b); }
    for b in 0xA1u8..=0xACu8 { bs.push(b); }
    for b in 0xAEu8..=0xFFu8 { bs.push(b); }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u16..=255 {
        let bb = b as u8;
        if !bs.contains(&bb) {
            bs.push(bb);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (b, c_u32) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c_u32).unwrap();
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Qwen3 / Qwen3.8 공식 채팅 템플릿 (`enable_thinking=false` 시 `<think>\n\n</think>\n\n` 삽입).
pub fn format_qwen3_chat(
    messages: &[ChatMessage],
    enable_thinking: bool,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str("<|im_start|>");
        out.push_str(&m.role);
        out.push('\n');
        out.push_str(&m.content);
        out.push_str("<|im_end|>\n");
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        if !enable_thinking {
            out.push_str("<think>\n\n</think>\n\n");
        }
    }
    out
}

pub struct BpeTokenizer {
    token_to_id: HashMap<String, i32>,
    id_to_token: Vec<String>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, i32)>,
    special_ids: HashMap<i32, bool>,
    b2u: [char; 256],
    u2b: HashMap<char, u8>,
}

impl BpeTokenizer {
    /// 테스트/오프라인용 최소 바이트 BPE 초기화.
    pub fn new_byte_fallback(merge_pairs: &[(u8, u8)]) -> Self {
        let (b2u, u2b) = build_byte_unicode_tables();
        let mut token_to_id = HashMap::new();
        let mut id_to_token = Vec::new();
        for b in 0u16..=255 {
            let s = b2u[b as usize].to_string();
            token_to_id.insert(s.clone(), b as i32);
            id_to_token.push(s);
        }
        let mut merges = HashMap::new();
        for (rank, &(a, b)) in merge_pairs.iter().enumerate() {
            let sa = b2u[a as usize].to_string();
            let sb = b2u[b as usize].to_string();
            let combined = format!("{}{}", sa, sb);
            let id = id_to_token.len() as i32;
            token_to_id.insert(combined.clone(), id);
            id_to_token.push(combined);
            merges.insert((sa, sb), rank);
        }
        let mut special_tokens = Vec::new();
        let mut special_ids = HashMap::new();
        for (tok, id) in [
            ("<|endoftext|>", 248044),
            ("<|im_start|>", 248045),
            ("<|im_end|>", 248046),
            ("<think>", 248068),
            ("</think>", 248069),
        ] {
            special_tokens.push((tok.to_string(), id));
            special_ids.insert(id, true);
            token_to_id.insert(tok.to_string(), id);
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        Self { token_to_id, id_to_token, merges, special_tokens, special_ids, b2u, u2b }
    }

    /// 실제 HuggingFace `tokenizer.json` 파일에서 248K 어휘·병합표·특수 토큰을 외부 크레이트 없이 직접 로드.
    pub fn from_tokenizer_json_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read(path.as_ref()).map_err(|e| format!("read tokenizer.json: {}", e))?;
        Self::from_tokenizer_json_bytes(&raw)
    }

    pub fn from_tokenizer_json_bytes(raw: &[u8]) -> Result<Self, String> {
        let (b2u, u2b) = build_byte_unicode_tables();
        let mut token_to_id: HashMap<String, i32> = HashMap::with_capacity(260_000);
        let mut merges: HashMap<(String, String), usize> = HashMap::with_capacity(260_000);
        let mut special_tokens: Vec<(String, i32)> = Vec::new();
        let mut special_ids: HashMap<i32, bool> = HashMap::new();
        let mut max_id: i32 = 0;

        let mut i = 0usize;
        skip_ws(raw, &mut i);
        expect_byte(raw, &mut i, b'{')?;
        loop {
            skip_ws(raw, &mut i);
            if i >= raw.len() || raw[i] == b'}' { break; }
            let key = parse_json_str(raw, &mut i)?;
            skip_ws(raw, &mut i); expect_byte(raw, &mut i, b':')?; skip_ws(raw, &mut i);
            match key.as_str() {
                "added_tokens" => {
                    parse_added_tokens(raw, &mut i, &mut token_to_id, &mut special_tokens, &mut special_ids, &mut max_id)?;
                }
                "model" => {
                    parse_model_section(raw, &mut i, &mut token_to_id, &mut merges, &mut max_id)?;
                }
                _ => skip_json_value(raw, &mut i)?,
            }
            skip_ws(raw, &mut i);
            if i < raw.len() && raw[i] == b',' { i += 1; }
        }

        let mut id_to_token = vec![String::new(); (max_id + 1).max(0) as usize];
        for (tok, &id) in &token_to_id {
            if id >= 0 && (id as usize) < id_to_token.len() {
                id_to_token[id as usize] = tok.clone();
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        Ok(Self { token_to_id, id_to_token, merges, special_tokens, special_ids, b2u, u2b })
    }

    pub fn vocab_size(&self) -> usize { self.token_to_id.len() }
    pub fn merges_len(&self) -> usize { self.merges.len() }
    pub fn special_id(&self, tok: &str) -> Option<i32> { self.token_to_id.get(tok).copied() }

    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < text.len() {
            // 1) 특수 토큰 최장 일치 검사
            let mut matched_special = None;
            for (st, id) in &self.special_tokens {
                if text[pos..].starts_with(st.as_str()) {
                    matched_special = Some((st.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched_special {
                out.push(id);
                pos += len;
                continue;
            }
            // 다음 특수 토큰 앞까지 일반 텍스트 구간 추출
            let mut next_sp = text.len();
            for (st, _) in &self.special_tokens {
                if let Some(rel) = text[pos..].find(st.as_str()) {
                    next_sp = next_sp.min(pos + rel);
                }
            }
            let chunk = &text[pos..next_sp];
            self.encode_plain_chunk(chunk, &mut out);
            pos = next_sp;
        }
        out
    }

    fn qwen_pretokenize(chunk: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let bytes = chunk.as_bytes();
        let n = chunk.len();
        let mut i = 0usize;
        let is_letter = |c: char| c.is_alphabetic();
        let is_digit = |c: char| c.is_numeric();
        let is_nl = |c: char| c == '\r' || c == '\n';
        let next_char = |s: &str, pos: usize| -> Option<(char, usize)> {
            s[pos..].chars().next().map(|c| (c, pos + c.len_utf8()))
        };
        while i < n {
            if bytes[i] == b'\'' {
                let rem = &chunk.as_bytes()[i + 1..];
                let clen = if rem.len() >= 2 && (rem[..2].eq_ignore_ascii_case(b"re") || rem[..2].eq_ignore_ascii_case(b"ve") || rem[..2].eq_ignore_ascii_case(b"ll")) {
                    3
                } else if rem.len() >= 1 && matches!(rem[0], b's'|b'S'|b't'|b'T'|b'm'|b'M'|b'd'|b'D') {
                    2
                } else { 0 };
                if clen > 0 {
                    out.push(&chunk[i..i + clen]);
                    i += clen;
                    continue;
                }
            }
            let (c0, i1) = next_char(chunk, i).unwrap();
            if is_letter(c0) {
                let mut j = i1;
                while let Some((c, nj)) = next_char(chunk, j) {
                    if is_letter(c) { j = nj; } else { break; }
                }
                out.push(&chunk[i..j]);
                i = j;
                continue;
            }
            if !is_nl(c0) && !is_digit(c0) {
                if let Some((c1, i2)) = next_char(chunk, i1) {
                    if is_letter(c1) {
                        let mut j = i2;
                        while let Some((c, nj)) = next_char(chunk, j) {
                            if is_letter(c) { j = nj; } else { break; }
                        }
                        out.push(&chunk[i..j]);
                        i = j;
                        continue;
                    }
                }
            }
            if is_digit(c0) {
                out.push(&chunk[i..i1]);
                i = i1;
                continue;
            }
            let mut p_start = i;
            if c0 == ' ' {
                if let Some((c1, _)) = next_char(chunk, i1) {
                    if !c1.is_whitespace() && !is_letter(c1) && !is_digit(c1) {
                        p_start = i1;
                    }
                }
            }
            if let Some((cp, mut j)) = next_char(chunk, p_start) {
                if !cp.is_whitespace() && !is_letter(cp) && !is_digit(cp) {
                    while let Some((c, nj)) = next_char(chunk, j) {
                        if !c.is_whitespace() && !is_letter(c) && !is_digit(c) { j = nj; } else { break; }
                    }
                    while let Some((c, nj)) = next_char(chunk, j) {
                        if is_nl(c) { j = nj; } else { break; }
                    }
                    out.push(&chunk[i..j]);
                    i = j;
                    continue;
                }
            }
            if c0.is_whitespace() {
                let mut j = i;
                let mut last_nl_end = None;
                while let Some((c, nj)) = next_char(chunk, j) {
                    if !c.is_whitespace() { break; }
                    j = nj;
                    if is_nl(c) { last_nl_end = Some(j); }
                }
                if let Some(nle) = last_nl_end {
                    out.push(&chunk[i..nle]);
                    i = nle;
                } else if j < n {
                    let mut prev_ws = i;
                    let mut cur = i;
                    while cur < j {
                        let (_, nc) = next_char(chunk, cur).unwrap();
                        if nc < j { prev_ws = nc; }
                        cur = nc;
                    }
                    if prev_ws > i {
                        out.push(&chunk[i..prev_ws]);
                        i = prev_ws;
                    } else {
                        out.push(&chunk[i..j]);
                        i = j;
                    }
                } else {
                    out.push(&chunk[i..j]);
                    i = j;
                }
                continue;
            }
            out.push(&chunk[i..i1]);
            i = i1;
        }
        out
    }

    fn encode_plain_chunk(&self, chunk: &str, out: &mut Vec<i32>) {
        let pieces: Vec<&str> = Self::qwen_pretokenize(chunk);
        let mut piece_cache: HashMap<&str, Vec<i32>> = HashMap::new();
        for piece in pieces {
            if let Some(cached) = piece_cache.get(piece) {
                out.extend_from_slice(cached);
                continue;
            }
            let mut symbols: Vec<String> = piece.as_bytes().iter().map(|&b| self.b2u[b as usize].to_string()).collect();
            if symbols.len() >= 2 && !self.merges.is_empty() {
                loop {
                    let mut best: Option<(usize, usize)> = None;
                    for i in 0..symbols.len() - 1 {
                        if let Some(&rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                            if best.map_or(true, |(_, br)| rank < br) {
                                best = Some((i, rank));
                            }
                        }
                    }
                    match best {
                        Some((idx, _)) => {
                            let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
                            symbols[idx] = merged;
                            symbols.remove(idx + 1);
                            if symbols.len() < 2 { break; }
                        }
                        None => break,
                    }
                }
            }
            let mut ids = Vec::with_capacity(symbols.len());
            for sym in symbols {
                if let Some(&id) = self.token_to_id.get(&sym) {
                    ids.push(id);
                }
            }
            out.extend_from_slice(&ids);
            piece_cache.insert(piece, ids);
        }
    }

    pub fn decode(&self, ids: &[i32], skip_special: bool) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        let mut out = String::new();
        let flush_bytes = |b: &mut Vec<u8>, o: &mut String| {
            if !b.is_empty() {
                o.push_str(&String::from_utf8_lossy(b));
                b.clear();
            }
        };
        for &id in ids {
            if id < 0 { continue; }
            let is_sp = self.special_ids.contains_key(&id);
            if is_sp {
                if skip_special { continue; }
                flush_bytes(&mut bytes, &mut out);
                if let Some(tok) = self.special_tokens.iter().find(|(_, sid)| *sid == id).map(|(s, _)| s) {
                    out.push_str(tok);
                }
                continue;
            }
            if (id as usize) < self.id_to_token.len() {
                for ch in self.id_to_token[id as usize].chars() {
                    if let Some(&b) = self.u2b.get(&ch) {
                        bytes.push(b);
                    } else {
                        flush_bytes(&mut bytes, &mut out);
                        out.push(ch);
                    }
                }
            }
        }
        flush_bytes(&mut bytes, &mut out);
        out
    }

    pub fn id_table_len(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn is_special_id(&self, id: i32) -> bool {
        self.special_ids.contains_key(&id)
    }

    pub fn token_bytes(&self, id: i32) -> Option<Vec<u8>> {
        if id < 0 || self.special_ids.contains_key(&id) {
            return None;
        }
        let u = id as usize;
        if u >= self.id_to_token.len() {
            return None;
        }
        let mut out = Vec::new();
        for ch in self.id_to_token[u].chars() {
            if let Some(&b) = self.u2b.get(&ch) {
                out.push(b);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        Some(out)
    }
}

// ---- 최소 JSON 파서 (tokenizer.json 전용, 외부 크레이트 0개) ----

fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
}
fn expect_byte(b: &[u8], i: &mut usize, want: u8) -> Result<(), String> {
    if *i < b.len() && b[*i] == want { *i += 1; Ok(()) }
    else { Err(format!("expected '{}' at {}", want as char, *i)) }
}
fn parse_hex4(b: &[u8], i: &mut usize) -> Result<u16, String> {
    if *i + 4 > b.len() { return Err("truncated \\u escape".into()); }
    let s = std::str::from_utf8(&b[*i..*i + 4]).map_err(|_| "bad hex".to_string())?;
    *i += 4;
    u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex {}", s))
}
fn parse_json_str(b: &[u8], i: &mut usize) -> Result<String, String> {
    expect_byte(b, i, b'"')?;
    let mut out = String::new();
    while *i < b.len() {
        let start = *i;
        while *i < b.len() && b[*i] != b'"' && b[*i] != b'\\' { *i += 1; }
        if *i > start {
            out.push_str(std::str::from_utf8(&b[start..*i]).map_err(|_| "utf8".to_string())?);
        }
        if *i >= b.len() { return Err("unterminated string".into()); }
        if b[*i] == b'"' { *i += 1; return Ok(out); }
        *i += 1; // skip backslash
        if *i >= b.len() { return Err("unterminated escape".into()); }
        match b[*i] {
            b'"' => { out.push('"'); *i += 1; }
            b'\\' => { out.push('\\'); *i += 1; }
            b'/' => { out.push('/'); *i += 1; }
            b'b' => { out.push('\x08'); *i += 1; }
            b'f' => { out.push('\x0C'); *i += 1; }
            b'n' => { out.push('\n'); *i += 1; }
            b'r' => { out.push('\r'); *i += 1; }
            b't' => { out.push('\t'); *i += 1; }
            b'u' => {
                *i += 1;
                let u1 = parse_hex4(b, i)?;
                if (0xD800..=0xDBFF).contains(&u1) {
                    if *i + 2 <= b.len() && b[*i] == b'\\' && b[*i + 1] == b'u' {
                        *i += 2;
                        let u2 = parse_hex4(b, i)?;
                        let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                        if let Some(ch) = char::from_u32(cp) { out.push(ch); }
                    }
                } else if let Some(ch) = char::from_u32(u1 as u32) {
                    out.push(ch);
                }
            }
            other => { out.push(other as char); *i += 1; }
        }
    }
    Err("unterminated string".into())
}
fn parse_i32(b: &[u8], i: &mut usize) -> Result<i32, String> {
    skip_ws(b, i);
    let start = *i;
    if *i < b.len() && b[*i] == b'-' { *i += 1; }
    while *i < b.len() && b[*i].is_ascii_digit() { *i += 1; }
    std::str::from_utf8(&b[start..*i]).map_err(|_| "int".to_string())?.parse::<i32>().map_err(|_| "bad i32".into())
}
fn skip_json_value(b: &[u8], i: &mut usize) -> Result<(), String> {
    skip_ws(b, i);
    if *i >= b.len() { return Err("eof".into()); }
    match b[*i] {
        b'"' => { let _ = parse_json_str(b, i)?; Ok(()) }
        b'{' => {
            *i += 1;
            loop {
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b'}' { *i += 1; return Ok(()); }
                let _ = parse_json_str(b, i)?;
                skip_ws(b, i); expect_byte(b, i, b':')?;
                skip_json_value(b, i)?;
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b',' { *i += 1; }
            }
        }
        b'[' => {
            *i += 1;
            loop {
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b']' { *i += 1; return Ok(()); }
                skip_json_value(b, i)?;
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b',' { *i += 1; }
            }
        }
        _ => {
            while *i < b.len() && !matches!(b[*i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
            Ok(())
        }
    }
}

fn parse_added_tokens(
    b: &[u8], i: &mut usize,
    token_to_id: &mut HashMap<String, i32>,
    special_tokens: &mut Vec<(String, i32)>,
    special_ids: &mut HashMap<i32, bool>,
    max_id: &mut i32,
) -> Result<(), String> {
    expect_byte(b, i, b'[')?;
    loop {
        skip_ws(b, i);
        if *i < b.len() && b[*i] == b']' { *i += 1; return Ok(()); }
        expect_byte(b, i, b'{')?;
        let mut id = -1i32;
        let mut content = String::new();
        loop {
            skip_ws(b, i);
            if *i < b.len() && b[*i] == b'}' { *i += 1; break; }
            let k = parse_json_str(b, i)?;
            skip_ws(b, i); expect_byte(b, i, b':')?; skip_ws(b, i);
            match k.as_str() {
                "id" => id = parse_i32(b, i)?,
                "content" => content = parse_json_str(b, i)?,
                _ => skip_json_value(b, i)?,
            }
            skip_ws(b, i);
            if *i < b.len() && b[*i] == b',' { *i += 1; }
        }
        if id >= 0 && !content.is_empty() {
            *max_id = (*max_id).max(id);
            token_to_id.insert(content.clone(), id);
            special_tokens.push((content, id));
            special_ids.insert(id, true);
        }
        skip_ws(b, i);
        if *i < b.len() && b[*i] == b',' { *i += 1; }
    }
}

fn parse_model_section(
    b: &[u8], i: &mut usize,
    token_to_id: &mut HashMap<String, i32>,
    merges: &mut HashMap<(String, String), usize>,
    max_id: &mut i32,
) -> Result<(), String> {
    expect_byte(b, i, b'{')?;
    loop {
        skip_ws(b, i);
        if *i < b.len() && b[*i] == b'}' { *i += 1; return Ok(()); }
        let k = parse_json_str(b, i)?;
        skip_ws(b, i); expect_byte(b, i, b':')?; skip_ws(b, i);
        match k.as_str() {
            "vocab" => {
                expect_byte(b, i, b'{')?;
                loop {
                    skip_ws(b, i);
                    if *i < b.len() && b[*i] == b'}' { *i += 1; break; }
                    let tok = parse_json_str(b, i)?;
                    skip_ws(b, i); expect_byte(b, i, b':')?;
                    let id = parse_i32(b, i)?;
                    *max_id = (*max_id).max(id);
                    token_to_id.insert(tok, id);
                    skip_ws(b, i);
                    if *i < b.len() && b[*i] == b',' { *i += 1; }
                }
            }
            "merges" => {
                expect_byte(b, i, b'[')?;
                let mut rank = 0usize;
                loop {
                    skip_ws(b, i);
                    if *i < b.len() && b[*i] == b']' { *i += 1; break; }
                    if b[*i] == b'"' {
                        let pair = parse_json_str(b, i)?;
                        if let Some((l, r)) = pair.split_once(' ') {
                            merges.insert((l.to_string(), r.to_string()), rank);
                        }
                    } else if b[*i] == b'[' {
                        *i += 1;
                        skip_ws(b, i); let l = parse_json_str(b, i)?;
                        skip_ws(b, i); expect_byte(b, i, b',')?;
                        skip_ws(b, i); let r = parse_json_str(b, i)?;
                        skip_ws(b, i); expect_byte(b, i, b']')?;
                        merges.insert((l, r), rank);
                    } else {
                        skip_json_value(b, i)?;
                    }
                    rank += 1;
                    skip_ws(b, i);
                    if *i < b.len() && b[*i] == b',' { *i += 1; }
                }
            }
            _ => skip_json_value(b, i)?,
        }
        skip_ws(b, i);
        if *i < b.len() && b[*i] == b',' { *i += 1; }
    }
}

#[cfg(test)]
mod tests {
    use super::BpeTokenizer;

    #[test]
    fn qwen_pretokenize_keeps_double_newline_intact() {
        assert_eq!(BpeTokenizer::qwen_pretokenize("\n\n"), vec!["\n\n"]);
        assert_eq!(BpeTokenizer::qwen_pretokenize("abc\n\ndef"), vec!["abc", "\n\n", "def"]);
        assert_eq!(BpeTokenizer::qwen_pretokenize("  \n\n"), vec!["  \n\n"]);
        assert_eq!(BpeTokenizer::qwen_pretokenize("Hello, world!"), vec!["Hello", ",", " world", "!"]);
    }
}

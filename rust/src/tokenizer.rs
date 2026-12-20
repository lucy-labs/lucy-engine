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
    use_ds41_pretok: bool,
    byte_ids: [i32; 256],
    merges_u64: HashMap<u64, (usize, i32)>,
    fast_bpe_ready: bool,
    piece_cache: std::sync::RwLock<HashMap<String, Vec<i32>>>,
    id_to_bytes: Vec<Option<Vec<u8>>>,
}

impl BpeTokenizer {
    /// 테스트/오프라인용 최소 바이트 BPE 초기화.
    fn build_fast_tables(
        token_to_id: &HashMap<String, i32>,
        id_to_token: &[String],
        merges: &HashMap<(String, String), usize>,
        special_ids: &HashMap<i32, bool>,
        b2u: &[char; 256],
        u2b: &HashMap<char, u8>,
    ) -> ([i32; 256], HashMap<u64, (usize, i32)>, bool, Vec<Option<Vec<u8>>>) {
        let is_bijective_id = |tok: &str, id: i32| -> bool {
            id >= 0 && (id as usize) < id_to_token.len() && id_to_token[id as usize] == tok
        };
        let mut byte_ids = [-1i32; 256];
        let mut all_bytes_ok = true;
        for b in 0..256 {
            let key = b2u[b].to_string();
            if let Some(&id) = token_to_id.get(&key) {
                if is_bijective_id(&key, id) {
                    byte_ids[b] = id;
                } else {
                    all_bytes_ok = false;
                }
            } else {
                all_bytes_ok = false;
            }
        }
        let mut merges_u64: HashMap<u64, (usize, i32)> = HashMap::with_capacity(merges.len());
        let mut all_merges_ok = all_bytes_ok;
        let mut joined = String::new();
        for ((a, b), &rank) in merges {
            if let (Some(&ia), Some(&ib)) = (token_to_id.get(a), token_to_id.get(b)) {
                joined.clear();
                joined.push_str(a);
                joined.push_str(b);
                if let Some(&im) = token_to_id.get(&joined) {
                    if is_bijective_id(a, ia) && is_bijective_id(b, ib) && is_bijective_id(&joined, im) {
                        let k = ((ia as u32 as u64) << 32) | (ib as u32 as u64);
                        if merges_u64.insert(k, (rank, im)).is_some() {
                            all_merges_ok = false;
                        }
                    } else {
                        all_merges_ok = false;
                    }
                } else {
                    all_merges_ok = false;
                }
            } else {
                all_merges_ok = false;
            }
        }
        let mut id_to_bytes: Vec<Option<Vec<u8>>> = Vec::with_capacity(id_to_token.len());
        for (id_u, tok_s) in id_to_token.iter().enumerate() {
            let id = id_u as i32;
            if special_ids.contains_key(&id) || tok_s.is_empty() {
                id_to_bytes.push(None);
                continue;
            }
            let mut bs = Vec::with_capacity(tok_s.len());
            let mut pure = true;
            for ch in tok_s.chars() {
                if let Some(&bv) = u2b.get(&ch) {
                    bs.push(bv);
                } else {
                    pure = false;
                    break;
                }
            }
            id_to_bytes.push(if pure { Some(bs) } else { None });
        }
        (byte_ids, merges_u64, all_merges_ok, id_to_bytes)
    }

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
        let (byte_ids, merges_u64, fast_bpe_ready, id_to_bytes) = Self::build_fast_tables(&token_to_id, &id_to_token, &merges, &special_ids, &b2u, &u2b);
        Self {
            token_to_id, id_to_token, merges, special_tokens, special_ids, b2u, u2b,
            use_ds41_pretok: false, byte_ids, merges_u64, fast_bpe_ready,
            piece_cache: std::sync::RwLock::new(HashMap::with_capacity(4096)),
            id_to_bytes,
        }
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
        let mut use_ds41_pretok = false;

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
                "pre_tokenizer" => {
                    let st = i;
                    skip_json_value(raw, &mut i)?;
                    if let Ok(seg) = std::str::from_utf8(&raw[st..i]) {
                        if seg.contains("p{N}{1,3}") { use_ds41_pretok = true; }
                    }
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
        let mut id_occupied = vec![false; id_to_token.len()];
        let mut has_dup_vocab_id = false;
        for (tok, &id) in &token_to_id {
            if id >= 0 && (id as usize) < id_to_token.len() {
                let ui = id as usize;
                if id_occupied[ui] && id_to_token[ui] != *tok {
                    has_dup_vocab_id = true;
                }
                id_occupied[ui] = true;
                id_to_token[ui] = tok.clone();
            } else {
                has_dup_vocab_id = true;
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let (byte_ids, merges_u64, fast_ok, id_to_bytes) = Self::build_fast_tables(&token_to_id, &id_to_token, &merges, &special_ids, &b2u, &u2b);
        let fast_bpe_ready = fast_ok && !has_dup_vocab_id;
        Ok(Self {
            token_to_id, id_to_token, merges, special_tokens, special_ids, b2u, u2b,
            use_ds41_pretok, byte_ids, merges_u64, fast_bpe_ready,
            piece_cache: std::sync::RwLock::new(HashMap::with_capacity(16384)),
            id_to_bytes,
        })
    }

    pub fn vocab_size(&self) -> usize { self.token_to_id.len() }
    pub fn merges_len(&self) -> usize { self.merges.len() }
    pub fn special_id(&self, tok: &str) -> Option<i32> { self.token_to_id.get(tok).copied() }
    pub fn is_ds41_pretok(&self) -> bool { self.use_ds41_pretok }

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

    fn ds41_pretokenize(chunk: &str) -> Vec<&str> {
        let is_nl = |c: char| c == '\r' || c == '\n';
        let is_cjk_jp = |c: char| matches!(c as u32, 0x4E00..=0x9FA5 | 0x3040..=0x309F | 0x30A0..=0x30FF);
        let is_mark = |c: char| matches!(c as u32, 0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F);
        let is_lm = |c: char| c.is_alphabetic() || is_mark(c);
        let is_ps = |c: char| c.is_ascii_punctuation() || (!c.is_ascii() && !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() && !c.is_control() && !is_mark(c));
        let next_char = |s: &str, pos: usize| -> Option<(char, usize)> {
            s[pos..].chars().next().map(|c| (c, pos + c.len_utf8()))
        };
        // Step 0: Split(p{N}{1,3}, Isolated)
        let mut step0: Vec<(&str, bool)> = Vec::new();
        let mut i = 0usize;
        while i < chunk.len() {
            let (c0, i1) = next_char(chunk, i).unwrap();
            if c0.is_numeric() {
                let mut j = i1;
                let mut cnt = 1usize;
                while cnt < 3 {
                    if let Some((c, nj)) = next_char(chunk, j) {
                        if c.is_numeric() { j = nj; cnt += 1; continue; }
                    }
                    break;
                }
                step0.push((&chunk[i..j], true));
                i = j;
            } else {
                let mut j = i1;
                while let Some((c, nj)) = next_char(chunk, j) {
                    if !c.is_numeric() { j = nj; } else { break; }
                }
                step0.push((&chunk[i..j], false));
                i = j;
            }
        }
        // Step 1: Split(CJK/Kana 0x4E00..0x9FA5 / 0x3040..0x30FF, Isolated)
        let mut step1: Vec<(&str, bool)> = Vec::new();
        for (seg, iso) in step0 {
            if iso { step1.push((seg, true)); continue; }
            let mut k = 0usize;
            while k < seg.len() {
                let (c0, k1) = next_char(seg, k).unwrap();
                if is_cjk_jp(c0) {
                    let mut j = k1;
                    while let Some((c, nj)) = next_char(seg, j) {
                        if is_cjk_jp(c) { j = nj; } else { break; }
                    }
                    step1.push((&seg[k..j], true));
                    k = j;
                } else {
                    let mut j = k1;
                    while let Some((c, nj)) = next_char(seg, j) {
                        if !is_cjk_jp(c) { j = nj; } else { break; }
                    }
                    step1.push((&seg[k..j], false));
                    k = j;
                }
            }
        }
        // Step 2: DeepSeek-V4.1 main regex Split(Isolated)
        let mut out: Vec<&str> = Vec::new();
        for (seg, iso) in step1 {
            if iso { out.push(seg); continue; }
            let n = seg.len();
            let mut p = 0usize;
            while p < n {
                let (c0, p1) = next_char(seg, p).unwrap();
                if c0.is_ascii_punctuation() {
                    if let Some((c1, p2)) = next_char(seg, p1) {
                        if c1.is_ascii_alphabetic() {
                            let mut j = p2;
                            while let Some((c, nj)) = next_char(seg, j) {
                                if c.is_ascii_alphabetic() { j = nj; } else { break; }
                            }
                            out.push(&seg[p..j]);
                            p = j;
                            continue;
                        }
                    }
                }
                if is_lm(c0) {
                    let mut j = p1;
                    while let Some((c, nj)) = next_char(seg, j) {
                        if is_lm(c) { j = nj; } else { break; }
                    }
                    out.push(&seg[p..j]);
                    p = j;
                    continue;
                }
                if !is_nl(c0) && !c0.is_alphabetic() && !is_ps(c0) {
                    if let Some((c1, p2)) = next_char(seg, p1) {
                        if is_lm(c1) {
                            let mut j = p2;
                            while let Some((c, nj)) = next_char(seg, j) {
                                if is_lm(c) { j = nj; } else { break; }
                            }
                            out.push(&seg[p..j]);
                            p = j;
                            continue;
                        }
                    }
                }
                let ps_start = if c0 == ' ' {
                    match next_char(seg, p1) {
                        Some((c1, _)) if is_ps(c1) => Some(p1),
                        _ => None,
                    }
                } else if is_ps(c0) {
                    Some(p)
                } else {
                    None
                };
                if let Some(ps_p) = ps_start {
                    let (_, mut j) = next_char(seg, ps_p).unwrap();
                    while let Some((c, nj)) = next_char(seg, j) {
                        if is_ps(c) { j = nj; } else { break; }
                    }
                    while let Some((c, nj)) = next_char(seg, j) {
                        if is_nl(c) { j = nj; } else { break; }
                    }
                    out.push(&seg[p..j]);
                    p = j;
                    continue;
                }
                if c0.is_whitespace() {
                    let mut j = p;
                    let mut last_nl_end = None;
                    while let Some((c, nj)) = next_char(seg, j) {
                        if !c.is_whitespace() { break; }
                        j = nj;
                        if is_nl(c) { last_nl_end = Some(j); }
                    }
                    if let Some(nle) = last_nl_end {
                        out.push(&seg[p..nle]);
                        p = nle;
                    } else if j < n {
                        let mut prev_ws = p;
                        let mut cur = p;
                        while cur < j {
                            let (_, nc) = next_char(seg, cur).unwrap();
                            if nc < j { prev_ws = nc; }
                            cur = nc;
                        }
                        if prev_ws > p {
                            out.push(&seg[p..prev_ws]);
                            p = prev_ws;
                        } else {
                            out.push(&seg[p..j]);
                            p = j;
                        }
                    } else {
                        out.push(&seg[p..j]);
                        p = j;
                    }
                    continue;
                }
                out.push(&seg[p..p1]);
                p = p1;
            }
        }
        out
    }

    fn encode_plain_chunk(&self, chunk: &str, out: &mut Vec<i32>) {
        let pieces: Vec<&str> = if self.use_ds41_pretok { Self::ds41_pretokenize(chunk) } else { Self::qwen_pretokenize(chunk) };
        const MAX_SHARED_PIECE_CACHE: usize = 65_536;
        let mut syms_i32: Vec<i32> = Vec::with_capacity(64);
        let mut local_cache: HashMap<&str, Vec<i32>> = HashMap::new();
        for piece in pieces {
            let pb = piece.as_bytes();
            if pb.len() == 1 && self.fast_bpe_ready {
                out.push(self.byte_ids[pb[0] as usize]);
                continue;
            }
            if let Some(cached) = local_cache.get(piece) {
                out.extend_from_slice(cached);
                continue;
            }
            if let Ok(guard) = self.piece_cache.read() {
                if let Some(cached) = guard.get(piece) {
                    out.extend_from_slice(cached);
                    continue;
                }
            }
            let ids: Vec<i32> = if self.fast_bpe_ready {
                syms_i32.clear();
                syms_i32.extend(pb.iter().map(|&b| self.byte_ids[b as usize]));
                if syms_i32.len() >= 2 && !self.merges_u64.is_empty() {
                    if syms_i32.len() <= 32 {
                        loop {
                            let mut best: Option<(usize, usize, i32)> = None;
                            for i in 0..syms_i32.len() - 1 {
                                let key = ((syms_i32[i] as u32 as u64) << 32) | (syms_i32[i + 1] as u32 as u64);
                                if let Some(&(rank, mid)) = self.merges_u64.get(&key) {
                                    if best.map_or(true, |(_, br, _)| rank < br) {
                                        best = Some((i, rank, mid));
                                    }
                                }
                            }
                            match best {
                                Some((idx, _, mid)) => {
                                    syms_i32[idx] = mid;
                                    syms_i32.remove(idx + 1);
                                    if syms_i32.len() < 2 { break; }
                                }
                                None => break,
                            }
                        }
                    } else {
                        use std::cmp::Reverse;
                        use std::collections::BinaryHeap;
                        let n = syms_i32.len();
                        let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { usize::MAX } else { i - 1 }).collect();
                        let mut next: Vec<usize> = (0..n).map(|i| if i + 1 < n { i + 1 } else { usize::MAX }).collect();
                        let mut alive = vec![true; n];
                        let mut ver = vec![0u32; n];
                        let mut heap: BinaryHeap<Reverse<(usize, usize, u32, u32, i32)>> = BinaryHeap::with_capacity(n);
                        for i in 0..(n - 1) {
                            let key = ((syms_i32[i] as u32 as u64) << 32) | (syms_i32[i + 1] as u32 as u64);
                            if let Some(&(rank, mid)) = self.merges_u64.get(&key) {
                                heap.push(Reverse((rank, i, 0, 0, mid)));
                            }
                        }
                        while let Some(Reverse((_, l, lv, rv, mid))) = heap.pop() {
                            if !alive[l] || ver[l] != lv {
                                continue;
                            }
                            let r = next[l];
                            if r == usize::MAX || !alive[r] || ver[r] != rv {
                                continue;
                            }
                            syms_i32[l] = mid;
                            alive[r] = false;
                            ver[l] = ver[l].wrapping_add(1);
                            let rr = next[r];
                            next[l] = rr;
                            if rr != usize::MAX {
                                prev[rr] = l;
                                let key = ((syms_i32[l] as u32 as u64) << 32) | (syms_i32[rr] as u32 as u64);
                                if let Some(&(rank, m2)) = self.merges_u64.get(&key) {
                                    heap.push(Reverse((rank, l, ver[l], ver[rr], m2)));
                                }
                            }
                            let ll = prev[l];
                            if ll != usize::MAX && alive[ll] {
                                let key = ((syms_i32[ll] as u32 as u64) << 32) | (syms_i32[l] as u32 as u64);
                                if let Some(&(rank, m2)) = self.merges_u64.get(&key) {
                                    heap.push(Reverse((rank, ll, ver[ll], ver[l], m2)));
                                }
                            }
                        }
                        let mut compacted = Vec::with_capacity(n);
                        let mut cur = 0usize;
                        while cur != usize::MAX {
                            if alive[cur] {
                                compacted.push(syms_i32[cur]);
                            }
                            cur = next[cur];
                        }
                        syms_i32.clear();
                        syms_i32.extend_from_slice(&compacted);
                    }
                }
                syms_i32.clone()
            } else {
                let mut symbols: Vec<String> = pb.iter().map(|&b| self.b2u[b as usize].to_string()).collect();
                if symbols.len() >= 2 && !self.merges.is_empty() {
                    if symbols.len() <= 32 {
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
                    } else {
                        use std::cmp::Reverse;
                        use std::collections::BinaryHeap;
                        let n = symbols.len();
                        let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { usize::MAX } else { i - 1 }).collect();
                        let mut next: Vec<usize> = (0..n).map(|i| if i + 1 < n { i + 1 } else { usize::MAX }).collect();
                        let mut alive = vec![true; n];
                        let mut ver = vec![0u32; n];
                        let mut heap: BinaryHeap<Reverse<(usize, usize, u32, u32)>> = BinaryHeap::with_capacity(n);
                        for i in 0..(n - 1) {
                            if let Some(&rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                                heap.push(Reverse((rank, i, 0, 0)));
                            }
                        }
                        while let Some(Reverse((_, l, lv, rv))) = heap.pop() {
                            if !alive[l] || ver[l] != lv {
                                continue;
                            }
                            let r = next[l];
                            if r == usize::MAX || !alive[r] || ver[r] != rv {
                                continue;
                            }
                            let merged = format!("{}{}", symbols[l], symbols[r]);
                            symbols[l] = merged;
                            symbols[r] = String::new();
                            alive[r] = false;
                            ver[l] = ver[l].wrapping_add(1);
                            let rr = next[r];
                            next[l] = rr;
                            if rr != usize::MAX {
                                prev[rr] = l;
                                if let Some(&rank) = self.merges.get(&(symbols[l].clone(), symbols[rr].clone())) {
                                    heap.push(Reverse((rank, l, ver[l], ver[rr])));
                                }
                            }
                            let ll = prev[l];
                            if ll != usize::MAX && alive[ll] {
                                if let Some(&rank) = self.merges.get(&(symbols[ll].clone(), symbols[l].clone())) {
                                    heap.push(Reverse((rank, ll, ver[ll], ver[l])));
                                }
                            }
                        }
                        let mut compacted = Vec::with_capacity(n);
                        let mut cur = 0usize;
                        while cur != usize::MAX {
                            if alive[cur] {
                                compacted.push(std::mem::take(&mut symbols[cur]));
                            }
                            cur = next[cur];
                        }
                        symbols = compacted;
                    }
                }
                let mut v = Vec::with_capacity(symbols.len());
                for sym in symbols {
                    if let Some(&id) = self.token_to_id.get(&sym) {
                        v.push(id);
                    }
                }
                v
            };
            out.extend_from_slice(&ids);
            if piece.len() <= 128 && local_cache.len() < 1024 {
                local_cache.insert(piece, ids);
            }
        }
        if !local_cache.is_empty() {
            if let Ok(mut guard) = self.piece_cache.write() {
                if guard.len() >= MAX_SHARED_PIECE_CACHE {
                    guard.clear();
                }
                for (piece, ids) in local_cache {
                    if guard.len() >= MAX_SHARED_PIECE_CACHE && !guard.contains_key(piece) {
                        break;
                    }
                    guard.entry(piece.to_string()).or_insert(ids);
                }
            }
        }
    }

    /// O(1) incremental UTF-8 decode: append 1 token into pending_bytes and flush valid UTF-8 prefix into out.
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

    pub fn decode_token_incremental(
        &self,
        id: i32,
        skip_special: bool,
        pending_bytes: &mut Vec<u8>,
        out: &mut String,
    ) {
        if id < 0 { return; }
        let flush_lossy = |b: &mut Vec<u8>, o: &mut String| {
            if !b.is_empty() {
                o.push_str(&String::from_utf8_lossy(b));
                b.clear();
            }
        };
        if self.special_ids.contains_key(&id) {
            if skip_special { return; }
            flush_lossy(pending_bytes, out);
            if let Some(tok) = self.special_tokens.iter().find(|(_, sid)| *sid == id).map(|(s, _)| s) {
                out.push_str(tok);
            }
            return;
        }
        let idx = id as usize;
        if idx < self.id_to_bytes.len() {
            if let Some(ref bs) = self.id_to_bytes[idx] {
                pending_bytes.extend_from_slice(bs);
            } else if idx < self.id_to_token.len() {
                for ch in self.id_to_token[idx].chars() {
                    if let Some(&b) = self.u2b.get(&ch) {
                        pending_bytes.push(b);
                    } else {
                        flush_lossy(pending_bytes, out);
                        out.push(ch);
                    }
                }
            }
        }
        let mut consumed = 0usize;
        while consumed < pending_bytes.len() {
            match std::str::from_utf8(&pending_bytes[consumed..]) {
                Ok(valid) => {
                    out.push_str(valid);
                    consumed = pending_bytes.len();
                    break;
                }
                Err(e) => {
                    let vlen = e.valid_up_to();
                    if vlen > 0 {
                        if let Ok(valid) = std::str::from_utf8(&pending_bytes[consumed..consumed + vlen]) {
                            out.push_str(valid);
                        }
                        consumed += vlen;
                    }
                    if let Some(elen) = e.error_len() {
                        out.push(char::REPLACEMENT_CHARACTER);
                        consumed += elen;
                    } else {
                        break;
                    }
                }
            }
        }
        if consumed > 0 {
            pending_bytes.drain(..consumed);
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

/// Pure-Rust Mistral Tekken v15 tokenizer (`tekken.json`, 262,144 vocab = 1,000 special + 261,144 byte-BPE).
/// Zero external crates: streaming JSON parser, Base64 decoder, Tekken v15 pre-tokenizer, and tiktoken-exact
/// rank-priority byte-pair merge with `+ default_num_special_tokens` ID offset.
pub struct TekkenTokenizer {
    pub num_special_tokens: usize,
    pub vocab_size_total: usize,
    pub version: String,
    special_id_to_str: Vec<Option<String>>,
    special_str_to_id: HashMap<String, i32>,
    named_special_list: Vec<(String, i32)>,
    all_special_list: Vec<(String, i32)>,
    id_to_bytes: Vec<Vec<u8>>,
    bytes_to_rank: HashMap<Vec<u8>, u32>,
}

fn tekken_b64_decode(s: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.len() % 4 != 0 {
        return Err(format!("invalid base64 length {} (not multiple of 4)", clean.len()));
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for (qi, chunk) in clean.chunks_exact(4).enumerate() {
        let is_last = (qi + 1) * 4 == clean.len();
        let mut vals = [0u32; 4];
        let mut pad = 0usize;
        for k in 0..4 {
            let b = chunk[k];
            if b == b'=' {
                if !is_last || k < 2 || (k == 2 && chunk[3] != b'=') {
                    return Err("invalid base64 padding position".to_string());
                }
                pad += 1;
            } else {
                if pad > 0 {
                    return Err("invalid base64 data after padding".to_string());
                }
                vals[k] = match b {
                    b'A'..=b'Z' => (b - b'A') as u32,
                    b'a'..=b'z' => (b - b'a' + 26) as u32,
                    b'0'..=b'9' => (b - b'0' + 52) as u32,
                    b'+' => 62,
                    b'/' => 63,
                    _ => return Err(format!("invalid base64 byte 0x{:02x}", b)),
                };
            }
        }
        if pad == 2 {
            if (vals[1] & 0x0F) != 0 {
                return Err("invalid non-zero base64 trailing bits (==)".to_string());
            }
            out.push(((vals[0] << 2) | (vals[1] >> 4)) as u8);
        } else if pad == 1 {
            if (vals[2] & 0x03) != 0 {
                return Err("invalid non-zero base64 trailing bits (=)".to_string());
            }
            out.push(((vals[0] << 2) | (vals[1] >> 4)) as u8);
            out.push((((vals[1] & 0x0F) << 4) | (vals[2] >> 2)) as u8);
        } else {
            out.push(((vals[0] << 2) | (vals[1] >> 4)) as u8);
            out.push((((vals[1] & 0x0F) << 4) | (vals[2] >> 2)) as u8);
            out.push((((vals[2] & 0x03) << 6) | vals[3]) as u8);
        }
    }
    Ok(out)
}

struct TekkenJsonCursor<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> TekkenJsonCursor<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, i: 0 }
    }
    #[inline]
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }
    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.i).copied()
    }
    fn expect(&mut self, ch: u8) -> Result<(), String> {
        self.skip_ws();
        if self.i < self.b.len() && self.b[self.i] == ch {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("tekken.json expected '{}' at byte {}", ch as char, self.i))
        }
    }
    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let start = self.i;
        let mut has_esc = false;
        let mut closed = false;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                let slice = &self.b[start..self.i];
                self.i += 1;
                closed = true;
                if !has_esc {
                    return std::str::from_utf8(slice)
                        .map(|s| s.to_string())
                        .map_err(|e| format!("tekken.json utf8 err: {}", e));
                }
                break;
            }
            if c == b'\\' {
                has_esc = true;
                if self.i + 1 >= self.b.len() {
                    return Err("tekken.json truncated escape in string".to_string());
                }
                self.i += 2;
            } else {
                self.i += 1;
            }
        }
        if !closed {
            return Err("tekken.json unterminated string".to_string());
        }
        let raw = &self.b[start..self.i - 1];
        let mut out = String::with_capacity(raw.len());
        let mut k = 0usize;
        while k < raw.len() {
            if raw[k] != b'\\' {
                let s0 = k;
                while k < raw.len() && raw[k] != b'\\' {
                    k += 1;
                }
                let seg = std::str::from_utf8(&raw[s0..k]).map_err(|e| format!("tekken.json utf8: {}", e))?;
                out.push_str(seg);
            } else {
                k += 1;
                if k >= raw.len() {
                    return Err("tekken.json truncated escape".to_string());
                }
                match raw[k] {
                    b'"' => { out.push('"'); k += 1; }
                    b'\\' => { out.push('\\'); k += 1; }
                    b'/' => { out.push('/'); k += 1; }
                    b'b' => { out.push('\u{0008}'); k += 1; }
                    b'f' => { out.push('\u{000C}'); k += 1; }
                    b'n' => { out.push('\n'); k += 1; }
                    b'r' => { out.push('\r'); k += 1; }
                    b't' => { out.push('\t'); k += 1; }
                    b'u' => {
                        if k + 5 > raw.len() {
                            return Err("tekken.json truncated \\u escape".to_string());
                        }
                        let hex = std::str::from_utf8(&raw[k + 1..k + 5]).map_err(|_| "bad hex".to_string())?;
                        let cp = u16::from_str_radix(hex, 16).map_err(|_| "bad hex".to_string())?;
                        k += 5;
                        if (0xD800..=0xDBFF).contains(&cp) && k + 6 <= raw.len() && raw[k] == b'\\' && raw[k + 1] == b'u' {
                            let hex2 = std::str::from_utf8(&raw[k + 2..k + 6]).map_err(|_| "bad hex2".to_string())?;
                            let cp2 = u16::from_str_radix(hex2, 16).map_err(|_| "bad hex2".to_string())?;
                            if (0xDC00..=0xDFFF).contains(&cp2) {
                                let full = 0x10000 + (((cp as u32 - 0xD800) << 10) | (cp2 as u32 - 0xDC00));
                                if let Some(ch) = char::from_u32(full) {
                                    out.push(ch);
                                }
                                k += 6;
                                continue;
                            }
                        }
                        if let Some(ch) = char::from_u32(cp as u32) {
                            out.push(ch);
                        }
                    }
                    other => return Err(format!("tekken.json unsupported escape \\{}", other as char)),
                }
            }
        }
        Ok(out)
    }
    fn parse_u64(&mut self) -> Result<u64, String> {
        self.skip_ws();
        let start = self.i;
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        if self.i == start {
            return Err(format!("tekken.json expected u64 at byte {}", self.i));
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad u64".to_string())?;
        s.parse::<u64>().map_err(|e| format!("parse u64: {}", e))
    }
    fn skip_value(&mut self) -> Result<(), String> {
        self.skip_value_depth(0)
    }
    fn skip_value_depth(&mut self, depth: usize) -> Result<(), String> {
        if depth > 64 {
            return Err("tekken.json nesting depth exceeded".to_string());
        }
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.i += 1;
                if self.peek() == Some(b'}') { self.i += 1; return Ok(()); }
                loop {
                    let _ = self.parse_string()?;
                    self.expect(b':')?;
                    self.skip_value_depth(depth + 1)?;
                    match self.peek() {
                        Some(b',') => { self.i += 1; }
                        Some(b'}') => { self.i += 1; return Ok(()); }
                        _ => return Err(format!("tekken.json expected ',' or '}}' at byte {}", self.i)),
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                if self.peek() == Some(b']') { self.i += 1; return Ok(()); }
                loop {
                    self.skip_value_depth(depth + 1)?;
                    match self.peek() {
                        Some(b',') => { self.i += 1; }
                        Some(b']') => { self.i += 1; return Ok(()); }
                        _ => return Err(format!("tekken.json expected ',' or ']' at byte {}", self.i)),
                    }
                }
            }
            Some(_) => {
                let s0 = self.i;
                while self.i < self.b.len()
                    && !matches!(self.b[self.i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
                {
                    self.i += 1;
                }
                if self.i == s0 { return Err("tekken.json empty primitive".to_string()); }
                Ok(())
            }
            None => Err("tekken.json unexpected EOF".to_string()),
        }
    }
}

/// Unicode General Category `\p{M}` (Combining Marks: Mn/Mc/Me) 주요 범위 분류기.
/// Tekken v15 regex의 `[\p{L}\p{M}]`와 결합 부호(Devanagari, Latin, Arabic, Indic 등)를 단일 조각으로 묶는다.
#[inline]
fn is_unicode_mark(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x0300..=0x036F | // Combining Diacritical Marks
        0x0483..=0x0489 | // Cyrillic combining
        0x0591..=0x05BD | 0x05BF | 0x05C1..=0x05C2 | 0x05C4..=0x05C5 | 0x05C7 | // Hebrew
        0x0610..=0x061A | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06DC | 0x06DF..=0x06E4 | 0x06E7..=0x06E8 | 0x06EA..=0x06ED | // Arabic
        0x0711 | 0x0730..=0x074A | 0x07A6..=0x07B0 | 0x07EB..=0x07F3 | // Syriac/Thaana/NKo
        0x0900..=0x0903 | 0x093A..=0x094F | 0x0951..=0x0957 | 0x0962..=0x0963 | // Devanagari (incl. U+094D Virama)
        0x0981..=0x0983 | 0x09BC | 0x09BE..=0x09C4 | 0x09C7..=0x09C8 | 0x09CB..=0x09CD | 0x09D7 | 0x09E2..=0x09E3 | // Bengali
        0x0A01..=0x0A03 | 0x0A3C | 0x0A3E..=0x0A42 | 0x0A47..=0x0A48 | 0x0A4B..=0x0A4D | 0x0A51 | 0x0A70..=0x0A71 | 0x0A75 | // Gurmukhi
        0x0A81..=0x0A83 | 0x0ABC | 0x0ABE..=0x0AC5 | 0x0AC7..=0x0AC9 | 0x0ACB..=0x0ACD | 0x0AE2..=0x0AE3 | // Gujarati
        0x0B01..=0x0B03 | 0x0B3C | 0x0B3E..=0x0B44 | 0x0B47..=0x0B48 | 0x0B4B..=0x0B4D | 0x0B56..=0x0B57 | 0x0B62..=0x0B63 | // Oriya
        0x0B82 | 0x0BBE..=0x0BC2 | 0x0BC6..=0x0BC8 | 0x0BCA..=0x0BCD | 0x0BD7 | // Tamil
        0x0C00..=0x0C04 | 0x0C3E..=0x0C44 | 0x0C46..=0x0C48 | 0x0C4A..=0x0C4D | 0x0C55..=0x0C56 | 0x0C62..=0x0C63 | // Telugu
        0x0C81..=0x0C83 | 0x0CBC | 0x0CBE..=0x0CC4 | 0x0CC6..=0x0CC8 | 0x0CCA..=0x0CCD | 0x0CD5..=0x0CD6 | 0x0CE2..=0x0CE3 | // Kannada
        0x0D00..=0x0D03 | 0x0D3B..=0x0D3C | 0x0D3E..=0x0D44 | 0x0D46..=0x0D48 | 0x0D4A..=0x0D4D | 0x0D57 | 0x0D62..=0x0D63 | // Malayalam
        0x0D82..=0x0D83 | 0x0DCA | 0x0DCF..=0x0DD4 | 0x0DD6 | 0x0DD8..=0x0DDF | 0x0DF2..=0x0DF3 | // Sinhala
        0x0E31 | 0x0E34..=0x0E3A | 0x0E47..=0x0E4E | // Thai
        0x0EB1 | 0x0EB4..=0x0EBC | 0x0EC8..=0x0ECD | // Lao
        0x0F18..=0x0F19 | 0x0F35 | 0x0F37 | 0x0F39 | 0x0F3E..=0x0F3F | 0x0F71..=0x0F84 | 0x0F86..=0x0F87 | 0x0F8D..=0x0FBC | // Tibetan
        0x102B..=0x103E | 0x1056..=0x1059 | 0x105E..=0x1060 | 0x1062..=0x1064 | 0x1067..=0x106D | 0x1071..=0x1074 | 0x1082..=0x108D | 0x108F | 0x109A..=0x109D | // Myanmar
        0x17B4..=0x17D3 | 0x17DD | // Khmer
        0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | // Combining Ext/Supplement/Symbols
        0x302A..=0x302F | 0x3099..=0x309A | // CJK / Kana combining
        0xFE00..=0xFE0F | 0xFE20..=0xFE2F | // Variation Selectors / Combining Half Marks
        0xE0100..=0xE01EF
    )
}

/// Pure-Rust Tekken v15 pre-tokenizer matching `tekken.json` `config.pattern` (`O(N)`).
fn pretokenize_tekken_v15(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte_at = |idx: usize| -> usize {
        if idx < n { chars[idx].0 } else { text.len() }
    };
    let is_letter = |c: char| -> bool { c.is_alphabetic() || is_unicode_mark(c) };
    let is_upper_like = |c: char| -> bool {
        c.is_uppercase() || (is_letter(c) && !c.is_lowercase())
    };
    let is_lower_like = |c: char| -> bool {
        c.is_lowercase() || is_unicode_mark(c) || (c.is_alphabetic() && !c.is_uppercase())
    };
    let is_number = |c: char| -> bool { c.is_numeric() };
    let is_nl = |c: char| -> bool { c == '\r' || c == '\n' };
    let is_ws = |c: char| -> bool { c.is_whitespace() };

    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c0 = chars[i].1;
        let letter_start = if is_letter(c0) {
            Some(i)
        } else if !is_nl(c0) && !is_number(c0) && i + 1 < n && is_letter(chars[i + 1].1) {
            Some(i + 1)
        } else {
            None
        };
        if let Some(ls) = letter_start {
            let mut j = ls;
            // [\p{Lu}\p{Lt}...]* then [\p{Ll}\p{Lm}\p{Lo}\p{M}]*
            while j < n && is_upper_like(chars[j].1) {
                j += 1;
            }
            while j < n && is_lower_like(chars[j].1) {
                j += 1;
            }
            if j > ls {
                out.push(&text[byte_at(i)..byte_at(j)]);
                i = j;
                continue;
            }
        }
        // O(N) 단일 스캔 우측 기준 3자리 숫자 분할
        if is_number(c0) {
            let mut end = i + 1;
            while end < n && is_number(chars[end].1) {
                end += 1;
            }
            let run_len = end - i;
            let first = ((run_len - 1) % 3) + 1;
            out.push(&text[byte_at(i)..byte_at(i + first)]);
            let mut cur_p = i + first;
            while cur_p < end {
                let nxt = (cur_p + 3).min(end);
                out.push(&text[byte_at(cur_p)..byte_at(nxt)]);
                cur_p = nxt;
            }
            i = end;
            continue;
        }
        let punct_start = if !is_ws(c0) && !is_letter(c0) && !is_number(c0) {
            Some(i)
        } else if c0 == ' ' && i + 1 < n {
            let c1 = chars[i + 1].1;
            if !is_ws(c1) && !is_letter(c1) && !is_number(c1) {
                Some(i + 1)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(ps) = punct_start {
            let mut j = ps + 1;
            while j < n {
                let cj = chars[j].1;
                if is_ws(cj) || is_letter(cj) || is_number(cj) {
                    break;
                }
                j += 1;
            }
            while j < n && matches!(chars[j].1, '\r' | '\n' | '/') {
                j += 1;
            }
            out.push(&text[byte_at(i)..byte_at(j)]);
            i = j;
            continue;
        }
        if is_ws(c0) {
            let mut ws_end = i + 1;
            while ws_end < n && is_ws(chars[ws_end].1) {
                ws_end += 1;
            }
            let mut last_nl: Option<usize> = None;
            for k in i..ws_end {
                if is_nl(chars[k].1) {
                    last_nl = Some(k);
                }
            }
            if let Some(nl_idx) = last_nl {
                out.push(&text[byte_at(i)..byte_at(nl_idx + 1)]);
                i = nl_idx + 1;
                continue;
            }
            if ws_end < n && (ws_end - i) > 1 {
                out.push(&text[byte_at(i)..byte_at(ws_end - 1)]);
                i = ws_end - 1;
                continue;
            }
            out.push(&text[byte_at(i)..byte_at(ws_end)]);
            i = ws_end;
            continue;
        }
        out.push(&text[byte_at(i)..byte_at(i + 1)]);
        i += 1;
    }
    out
}

impl TekkenTokenizer {
    pub fn from_tekken_json_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read(path.as_ref())
            .map_err(|e| format!("read tekken.json {:?}: {}", path.as_ref(), e))?;
        Self::from_tekken_json_bytes(&raw)
    }

    pub fn from_tekken_json_bytes(raw: &[u8]) -> Result<Self, String> {
        const MAX_TEKKEN_RANK: usize = 2_000_000;
        let mut cur = TekkenJsonCursor::new(raw);
        cur.expect(b'{')?;
        let mut num_special_tokens: usize = 1000;
        let mut vocab_size_total: usize = 0;
        let mut version = String::new();
        let mut special_pairs: Vec<(usize, String)> = Vec::new();
        let mut vocab_pairs: Vec<(usize, Vec<u8>)> = Vec::with_capacity(262_144);

        if cur.peek() != Some(b'}') {
            loop {
                let key = cur.parse_string()?;
                cur.expect(b':')?;
                match key.as_str() {
                    "config" => {
                        cur.expect(b'{')?;
                        if cur.peek() != Some(b'}') {
                            loop {
                                let ck = cur.parse_string()?;
                                cur.expect(b':')?;
                                match ck.as_str() {
                                    "default_num_special_tokens" => {
                                        num_special_tokens = cur.parse_u64()? as usize;
                                    }
                                    "default_vocab_size" | "num_vocab_tokens" => {
                                        let v = cur.parse_u64()? as usize;
                                        if v > vocab_size_total { vocab_size_total = v; }
                                    }
                                    "version" => {
                                        version = cur.parse_string()?;
                                    }
                                    _ => cur.skip_value()?,
                                }
                                match cur.peek() {
                                    Some(b',') => { cur.i += 1; }
                                    Some(b'}') => { cur.i += 1; break; }
                                    _ => return Err("tekken.json malformed config object".to_string()),
                                }
                            }
                        } else {
                            cur.i += 1;
                        }
                    }
                    "special_tokens" => {
                        cur.expect(b'[')?;
                        if cur.peek() != Some(b']') {
                            loop {
                                cur.expect(b'{')?;
                                let mut rank: Option<usize> = None;
                                let mut token_str: Option<String> = None;
                                if cur.peek() != Some(b'}') {
                                    loop {
                                        let fk = cur.parse_string()?;
                                        cur.expect(b':')?;
                                        match fk.as_str() {
                                            "rank" => rank = Some(cur.parse_u64()? as usize),
                                            "token_str" => {
                                                if cur.peek() == Some(b'"') {
                                                    token_str = Some(cur.parse_string()?);
                                                } else {
                                                    cur.skip_value()?;
                                                }
                                            }
                                            _ => cur.skip_value()?,
                                        }
                                        match cur.peek() {
                                            Some(b',') => { cur.i += 1; }
                                            Some(b'}') => { cur.i += 1; break; }
                                            _ => return Err("tekken.json malformed special_token object".to_string()),
                                        }
                                    }
                                } else {
                                    cur.i += 1;
                                }
                                if let (Some(r), Some(ts)) = (rank, token_str) {
                                    special_pairs.push((r, ts));
                                }
                                match cur.peek() {
                                    Some(b',') => { cur.i += 1; }
                                    Some(b']') => { cur.i += 1; break; }
                                    _ => return Err("tekken.json malformed special_tokens array".to_string()),
                                }
                            }
                        } else {
                            cur.i += 1;
                        }
                    }
                    "vocab" => {
                        cur.expect(b'[')?;
                        if cur.peek() != Some(b']') {
                            loop {
                                cur.expect(b'{')?;
                                let mut rank: Option<usize> = None;
                                let mut b64: Option<String> = None;
                                if cur.peek() != Some(b'}') {
                                    loop {
                                        let fk = cur.parse_string()?;
                                        cur.expect(b':')?;
                                        match fk.as_str() {
                                            "rank" => rank = Some(cur.parse_u64()? as usize),
                                            "token_bytes" => b64 = Some(cur.parse_string()?),
                                            _ => cur.skip_value()?,
                                        }
                                        match cur.peek() {
                                            Some(b',') => { cur.i += 1; }
                                            Some(b'}') => { cur.i += 1; break; }
                                            _ => return Err("tekken.json malformed vocab entry".to_string()),
                                        }
                                    }
                                } else {
                                    cur.i += 1;
                                }
                                if let (Some(r), Some(bstr)) = (rank, b64) {
                                    let bytes = tekken_b64_decode(&bstr)?;
                                    vocab_pairs.push((r, bytes));
                                }
                                match cur.peek() {
                                    Some(b',') => { cur.i += 1; }
                                    Some(b']') => { cur.i += 1; break; }
                                    _ => return Err("tekken.json malformed vocab array".to_string()),
                                }
                            }
                        } else {
                            cur.i += 1;
                        }
                    }
                    _ => cur.skip_value()?,
                }
                match cur.peek() {
                    Some(b',') => { cur.i += 1; }
                    Some(b'}') => { cur.i += 1; break; }
                    _ => return Err("tekken.json malformed root object".to_string()),
                }
            }
        } else {
            cur.i += 1;
        }
        if cur.peek().is_some() {
            return Err("tekken.json trailing data after root object".to_string());
        }

        if !version.is_empty() && version != "v15" {
            return Err(format!("unsupported tekken version '{}' (expected v15)", version));
        }
        if vocab_pairs.is_empty() {
            return Err("tekken.json has empty vocab".to_string());
        }
        if num_special_tokens > MAX_TEKKEN_RANK {
            return Err(format!("tekken num_special_tokens {} out of bounds", num_special_tokens));
        }
        let max_v_rank = vocab_pairs.iter().map(|(r, _)| *r).max().unwrap_or(0);
        if max_v_rank > MAX_TEKKEN_RANK {
            return Err(format!("tekken vocab rank {} exceeds limit {}", max_v_rank, MAX_TEKKEN_RANK));
        }
        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); max_v_rank + 1];
        let mut seen_rank = vec![false; max_v_rank + 1];
        let mut bytes_to_rank: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab_pairs.len());
        for (r, bytes) in vocab_pairs {
            if seen_rank[r] {
                return Err(format!("tekken.json duplicate vocab rank {}", r));
            }
            if bytes_to_rank.contains_key(&bytes) {
                return Err(format!("tekken.json duplicate vocab token_bytes at rank {}", r));
            }
            seen_rank[r] = true;
            bytes_to_rank.insert(bytes.clone(), r as u32);
            id_to_bytes[r] = bytes;
        }
        for b in 0u8..=255u8 {
            if !bytes_to_rank.contains_key(&[b][..]) {
                return Err(format!("tekken.json missing single-byte token 0x{:02x}", b));
            }
        }

        let mut special_id_to_str: Vec<Option<String>> = vec![None; num_special_tokens];
        let mut special_str_to_id: HashMap<String, i32> = HashMap::with_capacity(special_pairs.len());
        let mut named_special_list: Vec<(String, i32)> = Vec::new();
        let mut all_special_list: Vec<(String, i32)> = Vec::new();
        for (r, ts) in special_pairs {
            if r >= num_special_tokens {
                return Err(format!("tekken special token rank {} >= num_special_tokens {}", r, num_special_tokens));
            }
            if special_id_to_str[r].is_some() {
                return Err(format!("tekken duplicate special token rank {}", r));
            }
            special_id_to_str[r] = Some(ts.clone());
            if !ts.is_empty() {
                special_str_to_id.insert(ts.clone(), r as i32);
                if !ts.starts_with("<SPECIAL_") {
                    named_special_list.push((ts.clone(), r as i32));
                }
                all_special_list.push((ts, r as i32));
            }
        }
        named_special_list.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        all_special_list.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let computed_total = num_special_tokens + id_to_bytes.len();
        if vocab_size_total < computed_total {
            vocab_size_total = computed_total;
        }

        Ok(Self {
            num_special_tokens,
            vocab_size_total,
            version,
            special_id_to_str,
            special_str_to_id,
            named_special_list,
            all_special_list,
            id_to_bytes,
            bytes_to_rank,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size_total
    }

    pub fn special_id(&self, tok: &str) -> Option<i32> {
        self.special_str_to_id.get(tok).copied()
    }

    /// O(N log N) tiktoken 최저 랭크(동점 시 왼쪽 우선) 바이트-쌍 병합.
    fn encode_piece_bytes(&self, piece: &[u8], out: &mut Vec<i32>) {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        let n = piece.len();
        if n == 0 {
            return;
        }
        let off = self.num_special_tokens as i32;
        if let Some(&r) = self.bytes_to_rank.get(piece) {
            out.push(r as i32 + off);
            return;
        }
        if n == 1 {
            let r = self.bytes_to_rank.get(piece).copied().unwrap_or(0);
            out.push(r as i32 + off);
            return;
        }
        let start: Vec<usize> = (0..n).collect();
        let mut end: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { usize::MAX } else { i - 1 }).collect();
        let mut next: Vec<usize> = (0..n).map(|i| if i + 1 < n { i + 1 } else { usize::MAX }).collect();
        let mut alive = vec![true; n];
        let mut ver = vec![0u32; n];
        // Heap item: Reverse((rank, left_byte_start, left_node, left_ver, right_ver))
        let mut heap: BinaryHeap<Reverse<(u32, usize, usize, u32, u32)>> = BinaryHeap::with_capacity(n);
        for i in 0..(n - 1) {
            if let Some(&r) = self.bytes_to_rank.get(&piece[start[i]..end[i + 1]]) {
                heap.push(Reverse((r, start[i], i, 0, 0)));
            }
        }
        while let Some(Reverse((_, _, l, lv, rv))) = heap.pop() {
            if !alive[l] || ver[l] != lv {
                continue;
            }
            let r_node = next[l];
            if r_node == usize::MAX || !alive[r_node] || ver[r_node] != rv {
                continue;
            }
            // 병합: l = [start[l]..end[r_node]], r_node 제거
            end[l] = end[r_node];
            alive[r_node] = false;
            ver[l] = ver[l].wrapping_add(1);
            let rr = next[r_node];
            next[l] = rr;
            if rr != usize::MAX {
                prev[rr] = l;
                if let Some(&rk) = self.bytes_to_rank.get(&piece[start[l]..end[rr]]) {
                    heap.push(Reverse((rk, start[l], l, ver[l], ver[rr])));
                }
            }
            let ll = prev[l];
            if ll != usize::MAX && alive[ll] {
                if let Some(&rk) = self.bytes_to_rank.get(&piece[start[ll]..end[l]]) {
                    heap.push(Reverse((rk, start[ll], ll, ver[ll], ver[l])));
                }
            }
        }
        let mut cur = 0usize;
        while cur != usize::MAX {
            if alive[cur] {
                let seg = &piece[start[cur]..end[cur]];
                let r = self.bytes_to_rank.get(seg).copied().unwrap_or(0);
                out.push(r as i32 + off);
            }
            cur = next[cur];
        }
    }

    /// 특수 토큰 해석 없이 순수 BPE 바이트 경로로만 인코딩한다 (사용자 메시지 제어 토큰 인젝션 차단).
    pub fn encode_ordinary(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        for piece in pretokenize_tekken_v15(text) {
            self.encode_piece_bytes(piece.as_bytes(), &mut out);
        }
        out
    }

    /// 제어 토큰은 정수 ID로 직접 조립하고, 모든 메시지 본문은 `encode_ordinary`로 안전 인코딩한다.
    pub fn encode_nemochonk_chat(&self, messages: &[ChatMessage], reasoning_effort: Option<&str>) -> Vec<i32> {
        let mut out = Vec::with_capacity(64);
        let bos = self.special_id("<s>").unwrap_or(1);
        let eos = self.special_id("</s>").unwrap_or(2);
        let inst_s = self.special_id("[INST]").unwrap_or(3);
        let inst_e = self.special_id("[/INST]").unwrap_or(4);
        let sys_s = self.special_id("[SYSTEM_PROMPT]").unwrap_or(17);
        let sys_e = self.special_id("[/SYSTEM_PROMPT]").unwrap_or(18);
        let ms_s = self.special_id("[MODEL_SETTINGS]").unwrap_or(36);
        let ms_e = self.special_id("[/MODEL_SETTINGS]").unwrap_or(37);

        out.push(bos);
        let sys_parts: Vec<&str> = messages
            .iter()
            .filter(|m| m.role == "system")
            .map(|m| m.content.as_str())
            .collect();
        if !sys_parts.is_empty() {
            out.push(sys_s);
            out.extend(self.encode_ordinary(&sys_parts.join("\n")));
            out.push(sys_e);
        }
        if let Some(eff) = reasoning_effort {
            let e = eff.trim();
            if matches!(e, "low" | "high" | "max") {
                out.push(ms_s);
                let cfg_str = format!("{{\"reasoning_effort\":\"{}\"}}", e);
                out.extend(self.encode_ordinary(&cfg_str));
                out.push(ms_e);
            }
        }
        for m in messages {
            match m.role.as_str() {
                "user" => {
                    out.push(inst_s);
                    out.extend(self.encode_ordinary(&m.content));
                    out.push(inst_e);
                }
                "assistant" => {
                    out.extend(self.encode_ordinary(&m.content));
                    out.push(eos);
                }
                _ => {}
            }
        }
        out
    }

    /// 멀티모달 NemoChonk(Mistral 5) 채팅 안전 인코딩: `\x1EIMG{k}\x1F` 센티널 위치에
    /// `image_tokens[k]` (`[IMG]*w_tok + [IMG_BREAK] ... [IMG_END]`)를 삽입하고
    /// 프리픽스 캐시 격리용 `(start_token_pos, image_hash)` 스팬 목록을 함께 반환한다.
    pub fn encode_nemochonk_chat_mm(
        &self,
        messages: &[ChatMessage],
        image_tokens: &[Vec<i32>],
        image_hashes: &[u64],
        reasoning_effort: Option<&str>,
    ) -> (Vec<i32>, Vec<(usize, u64)>) {
        if image_tokens.is_empty() {
            return (self.encode_nemochonk_chat(messages, reasoning_effort), Vec::new());
        }
        let mut out = Vec::with_capacity(64 + image_tokens.iter().map(|v| v.len()).sum::<usize>());
        let mut vis_spans: Vec<(usize, u64)> = Vec::with_capacity(image_tokens.len());
        let bos = self.special_id("<s>").unwrap_or(1);
        let eos = self.special_id("</s>").unwrap_or(2);
        let inst_s = self.special_id("[INST]").unwrap_or(3);
        let inst_e = self.special_id("[/INST]").unwrap_or(4);
        let sys_s = self.special_id("[SYSTEM_PROMPT]").unwrap_or(17);
        let sys_e = self.special_id("[/SYSTEM_PROMPT]").unwrap_or(18);
        let ms_s = self.special_id("[MODEL_SETTINGS]").unwrap_or(36);
        let ms_e = self.special_id("[/MODEL_SETTINGS]").unwrap_or(37);

        let push_mm_text = |text: &str, out: &mut Vec<i32>, vis_spans: &mut Vec<(usize, u64)>| {
            let mut rest = text;
            while let Some(s) = rest.find("\x1EIMG") {
                if s > 0 {
                    out.extend(self.encode_ordinary(&rest[..s]));
                }
                let after = &rest[s + 4..];
                if let Some(e) = after.find('\x1F') {
                    if let Ok(idx) = after[..e].parse::<usize>() {
                        if idx < image_tokens.len() {
                            let h = image_hashes.get(idx).copied().unwrap_or(0);
                            vis_spans.push((out.len(), h));
                            out.extend_from_slice(&image_tokens[idx]);
                        }
                    }
                    rest = &after[e + 1..];
                } else {
                    out.extend(self.encode_ordinary(after));
                    rest = "";
                    break;
                }
            }
            if !rest.is_empty() {
                out.extend(self.encode_ordinary(rest));
            }
        };

        out.push(bos);
        let sys_parts: Vec<&str> = messages
            .iter()
            .filter(|m| m.role == "system")
            .map(|m| m.content.as_str())
            .collect();
        if !sys_parts.is_empty() {
            out.push(sys_s);
            out.extend(self.encode_ordinary(&sys_parts.join("\n")));
            out.push(sys_e);
        }
        if let Some(eff) = reasoning_effort {
            let e = eff.trim();
            if matches!(e, "low" | "high" | "max") {
                out.push(ms_s);
                let cfg_str = format!("{{\"reasoning_effort\":\"{}\"}}", e);
                out.extend(self.encode_ordinary(&cfg_str));
                out.push(ms_e);
            }
        }
        for m in messages {
            match m.role.as_str() {
                "user" => {
                    out.push(inst_s);
                    push_mm_text(&m.content, &mut out, &mut vis_spans);
                    out.push(inst_e);
                }
                "assistant" => {
                    out.extend(self.encode_ordinary(&m.content));
                    out.push(eos);
                }
                _ => {}
            }
        }
        (out, vis_spans)
    }

    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 8);
        let mut pos = 0usize;
        let bytes = text.as_bytes();
        let use_all = text.contains("<SPECIAL_");
        let sp_list = if use_all { &self.all_special_list } else { &self.named_special_list };
        while pos < bytes.len() {
            let mut best_sp: Option<(usize, usize, i32)> = None;
            let rem = &text[pos..];
            if rem.contains('[') || rem.contains('<') {
                for (sp, id) in sp_list {
                    if let Some(rel) = rem.find(sp.as_str()) {
                        let cand = (pos + rel, sp.len(), *id);
                        match best_sp {
                            None => best_sp = Some(cand),
                            Some(cur) => {
                                if cand.0 < cur.0 || (cand.0 == cur.0 && cand.1 > cur.1) {
                                    best_sp = Some(cand);
                                }
                            }
                        }
                        if rel == 0 {
                            break;
                        }
                    }
                }
            }
            if let Some((sp_pos, sp_len, sp_id)) = best_sp {
                if sp_pos > pos {
                    for piece in pretokenize_tekken_v15(&text[pos..sp_pos]) {
                        self.encode_piece_bytes(piece.as_bytes(), &mut out);
                    }
                }
                out.push(sp_id);
                pos = sp_pos + sp_len;
            } else {
                for piece in pretokenize_tekken_v15(rem) {
                    self.encode_piece_bytes(piece.as_bytes(), &mut out);
                }
                break;
            }
        }
        out
    }

    pub fn decode_token_incremental(&self, id: i32, pending: &mut Vec<u8>, skip_special: bool) -> String {
        if id < 0 {
            return String::new();
        }
        let uid = id as usize;
        if uid < self.num_special_tokens {
            if skip_special {
                return String::new();
            }
            if let Some(Some(s)) = self.special_id_to_str.get(uid) {
                pending.extend_from_slice(s.as_bytes());
            }
        } else {
            let vidx = uid - self.num_special_tokens;
            if let Some(bs) = self.id_to_bytes.get(vidx) {
                pending.extend_from_slice(bs);
            }
        }
        let mut out = String::new();
        loop {
            match std::str::from_utf8(pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(seg) = std::str::from_utf8(&pending[..valid_up_to]) {
                            out.push_str(seg);
                        }
                        pending.drain(..valid_up_to);
                        continue;
                    }
                    if let Some(err_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        pending.drain(..err_len);
                        continue;
                    }
                    break;
                }
            }
        }
        out
    }

    /// 스트림 종료 시 남은 불완전 UTF-8 바이트를 일반 `decode()`와 동일하게 대체 문자(`\u{FFFD}`)로 배출한다.
    pub fn flush_incremental_utf8(pending: &mut Vec<u8>) -> String {
        if pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(pending).into_owned();
        pending.clear();
        s
    }

    pub fn decode(&self, ids: &[i32], skip_special: bool) -> String {
        let mut raw = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id < 0 { continue; }
            let uid = id as usize;
            if uid < self.num_special_tokens {
                if !skip_special {
                    if let Some(Some(s)) = self.special_id_to_str.get(uid) {
                        raw.extend_from_slice(s.as_bytes());
                    }
                }
            } else {
                let vidx = uid - self.num_special_tokens;
                if let Some(bs) = self.id_to_bytes.get(vidx) {
                    raw.extend_from_slice(bs);
                }
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

/// Mistral Tekken v15 chat formatter (`<s>`, `[SYSTEM_PROMPT]`, `[MODEL_SETTINGS]`, `[INST]`..`[/INST]`).
pub fn format_nemochonk_chat(messages: &[ChatMessage], reasoning_effort: Option<&str>) -> String {
    let mut out = String::from("<s>");
    let mut sys_parts: Vec<&str> = Vec::new();
    for m in messages {
        if m.role == "system" {
            sys_parts.push(m.content.as_str());
        }
    }
    if !sys_parts.is_empty() {
        out.push_str("[SYSTEM_PROMPT]");
        out.push_str(&sys_parts.join("\n"));
        out.push_str("[/SYSTEM_PROMPT]");
    }
    if let Some(eff) = reasoning_effort {
        let e = eff.trim();
        if matches!(e, "low" | "high" | "max") {
            out.push_str("[MODEL_SETTINGS]{\"reasoning_effort\":\"");
            out.push_str(e);
            out.push_str("\"}[/MODEL_SETTINGS]");
        }
    }
    for m in messages {
        match m.role.as_str() {
            "user" => {
                out.push_str("[INST]");
                out.push_str(&m.content);
                out.push_str("[/INST]");
            }
            "assistant" => {
                out.push_str(&m.content);
                out.push_str("</s>");
            }
            _ => {}
        }
    }
    out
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

    #[test]
    fn ds41_pretokenize_digits_and_real_json() {
        assert_eq!(BpeTokenizer::ds41_pretokenize("ARTSFORET-7391"), vec!["ARTSFORET", "-", "739", "1"]);
        assert_eq!(BpeTokenizer::ds41_pretokenize("2026-12-17"), vec!["202", "6", "-", "12", "-", "17"]);
        assert_eq!(BpeTokenizer::ds41_pretokenize("보라빛사자-9182"), vec!["보라빛사자", "-", "918", "2"]);
        assert_eq!(BpeTokenizer::ds41_pretokenize("SEOUL-FOREST-ALPHA"), vec!["SEOUL", "-FOREST", "-ALPHA"]);
        assert_eq!(BpeTokenizer::ds41_pretokenize("a-bc 한글-가나"), vec!["a", "-bc", " 한글", "-", "가나"]);
        let tp = std::path::Path::new("/raid/models/DeepSeek-V4.1-Flash-1214/tokenizer.json");
        if tp.exists() {
            let tk = BpeTokenizer::from_tokenizer_json_file(tp).expect("load ds41 tok");
            assert!(tk.is_ds41_pretok());
            assert_eq!(tk.encode("7391"), vec![30793, 19]);
            for sample in ["ARTSFORET-7391", "2026-12-17", "보라빛사자-9182", "ABC-99"] {
                let ids = tk.encode(sample);
                assert_eq!(tk.decode(&ids, true), sample);
            }
        }
    }

    #[test]
    fn fast_bpe_fallback_on_duplicate_vocab_and_piece_cache_cap() {
        // Build complete 256-byte GPT-2 BPE vocab (control group -> fast_bpe_ready == true)
        let b2u = BpeTokenizer::from_tokenizer_json_bytes(br#"{"model":{"type":"BPE","vocab":{},"merges":[]},"added_tokens":[]}"#).unwrap().b2u;
        let mut base_entries = Vec::with_capacity(258);
        for b in 0..256usize {
            let ch = b2u[b];
            let esc = match ch {
                '"' => "\\\"".to_string(),
                '\\' => "\\\\".to_string(),
                _ => ch.to_string(),
            };
            base_entries.push(format!("\"{}\":{}", esc, b));
        }
        let clean_json = format!(
            r#"{{"model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"added_tokens":[]}}"#,
            base_entries.join(",")
        );
        let tk_clean = BpeTokenizer::from_tokenizer_json_bytes(clean_json.as_bytes()).expect("clean 256 tok");
        assert!(tk_clean.fast_bpe_ready, "complete 256-byte vocab must enable fast_bpe_ready");

        // Add two unrelated extra tokens colliding on ID 300 -> must disable fast_bpe_ready
        let mut dup_entries = base_entries.clone();
        dup_entries.push("\"EXTRA_A\":300".to_string());
        dup_entries.push("\"EXTRA_B\":300".to_string());
        let dup_json = format!(
            r#"{{"model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"added_tokens":[]}}"#,
            dup_entries.join(",")
        );
        let tk_dup = BpeTokenizer::from_tokenizer_json_bytes(dup_json.as_bytes()).expect("dup 256 tok");
        assert!(!tk_dup.fast_bpe_ready, "duplicate vocab ID anywhere must disable fast_bpe_ready");
        assert_eq!(tk_dup.encode("hello"), tk_clean.encode("hello"));

        // Pre-fill shared piece_cache to 65_535, then encode 50 new distinct pieces -> cap must hold at <= 65_536
        {
            let mut g = tk_clean.piece_cache.write().unwrap();
            g.clear();
            for k in 0..65_535usize {
                g.insert(format!("seed_{}", k), vec![0]);
            }
        }
        let mut fresh = String::new();
        for k in 0..50usize {
            if k > 0 {
                fresh.push(' ');
            }
            fresh.push_str(&format!("newword{}", (b'a' + (k % 26) as u8) as char));
            fresh.push((b'a' + ((k / 26) % 26) as u8) as char);
        }
        let ids = tk_clean.encode(&fresh);
        assert!(!ids.is_empty());
        let cache_len = tk_clean.piece_cache.read().unwrap().len();
        assert!(cache_len <= 65_536, "piece_cache exceeded cap: {}", cache_len);
    }

    #[test]
    fn test_tekken_v15_roundtrip_and_offset() {
        use super::TekkenTokenizer;
        use std::path::Path;
        let b64_enc = |data: &[u8]| -> String {
            const TAB: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::new();
            let mut i = 0;
            while i < data.len() {
                let b0 = data[i] as u32;
                let b1 = if i + 1 < data.len() { data[i + 1] as u32 } else { 0 };
                let b2 = if i + 2 < data.len() { data[i + 2] as u32 } else { 0 };
                let n = (b0 << 16) | (b1 << 8) | b2;
                out.push(TAB[((n >> 18) & 63) as usize] as char);
                out.push(TAB[((n >> 12) & 63) as usize] as char);
                out.push(if i + 1 < data.len() { TAB[((n >> 6) & 63) as usize] as char } else { '=' });
                out.push(if i + 2 < data.len() { TAB[(n & 63) as usize] as char } else { '=' });
                i += 3;
            }
            out
        };
        let mut vocab_items = Vec::new();
        for b in 0u8..=255u8 {
            vocab_items.push(format!("{{\"rank\":{},\"token_bytes\":\"{}\",\"token_str\":null}}", b, b64_enc(&[b])));
        }
        for (rk, bs) in [
            (256usize, b"he".as_slice()),
            (257, b"ll".as_slice()),
            (258, b"hell".as_slice()),
            (259, b"hello".as_slice()),
            (260, "한글".as_bytes()),
        ] {
            vocab_items.push(format!("{{\"rank\":{},\"token_bytes\":\"{}\",\"token_str\":null}}", rk, b64_enc(bs)));
        }
        let json = format!(
            "{{\"config\":{{\"version\":\"v15\",\"default_num_special_tokens\":1000,\"default_vocab_size\":1261}},\"special_tokens\":[{{\"rank\":0,\"token_str\":\"<unk>\",\"is_control\":true}},{{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true}},{{\"rank\":2,\"token_str\":\"</s>\",\"is_control\":true}},{{\"rank\":3,\"token_str\":\"[INST]\",\"is_control\":true}},{{\"rank\":4,\"token_str\":\"[/INST]\",\"is_control\":true}},{{\"rank\":34,\"token_str\":\"[THINK]\",\"is_control\":false}},{{\"rank\":35,\"token_str\":\"[/THINK]\",\"is_control\":false}}],\"vocab\":[{}]}}",
            vocab_items.join(",")
        );
        let tk = TekkenTokenizer::from_tekken_json_bytes(json.as_bytes()).expect("parse synthetic tekken");
        assert_eq!(tk.num_special_tokens, 1000);
        assert_eq!(tk.special_id("<s>"), Some(1));
        assert_eq!(tk.special_id("[INST]"), Some(3));
        assert_eq!(tk.special_id("[THINK]"), Some(34));

        let ids = tk.encode("<s>[INST]hello 한글 1234567[/INST]");
        assert_eq!(ids[0], 1);
        assert_eq!(ids[1], 3);
        assert_eq!(ids[2], 1000 + 259);
        assert_eq!(*ids.last().unwrap(), 4);
        assert_eq!(tk.decode(&ids, false), "<s>[INST]hello 한글 1234567[/INST]");
        assert_eq!(tk.decode(&ids, true), "hello 한글 1234567");

        let ko_ids = tk.encode("미스트랄 95B 테스트!");
        let mut pending = Vec::new();
        let mut streamed = String::new();
        for &id in &ko_ids {
            streamed.push_str(&tk.decode_token_incremental(id, &mut pending, true));
        }
        assert!(pending.is_empty());
        assert_eq!(streamed, "미스트랄 95B 테스트!");

        let real_path = Path::new("/raid/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json");
        if real_path.exists() {
            let t0 = std::time::Instant::now();
            let rtk = TekkenTokenizer::from_tekken_json_file(real_path).expect("load real tekken.json");
            let load_ms = t0.elapsed().as_millis();
            assert_eq!(rtk.vocab_size(), 262_144);
            assert_eq!(rtk.num_special_tokens, 1000);
            assert_eq!(rtk.special_id("<s>"), Some(1));
            assert_eq!(rtk.special_id("</s>"), Some(2));
            assert_eq!(rtk.special_id("[INST]"), Some(3));
            assert_eq!(rtk.special_id("[/INST]"), Some(4));
            assert_eq!(rtk.special_id("[THINK]"), Some(34));
            assert_eq!(rtk.special_id("[/THINK]"), Some(35));
            let sample = "<s>[INST]미스트랄 NemoChonk-95B 루시 엔진 실구동 테스트! How many primes below 100? 1234567[/INST]";
            let enc = rtk.encode(sample);
            eprintln!("[Tekken v15 real] loaded in {}ms, sample {} bytes -> {} toks: {:?}", load_ms, sample.len(), enc.len(), &enc[..enc.len().min(12)]);
            assert_eq!(enc[0], 1);
            assert_eq!(enc[1], 3);
            assert_eq!(*enc.last().unwrap(), 4);
            assert!(enc.len() < 45, "real 262K BPE should compress efficiently, got {} toks", enc.len());
            assert_eq!(rtk.decode(&enc, false), sample);
        }
    }

    #[test]
    fn test_tekken_v15_wave138_golden_15() {
        use super::{format_nemochonk_chat, ChatMessage, TekkenTokenizer};
        use std::path::Path;
        let real_path = Path::new("/raid/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json");
        if !real_path.exists() {
            assert!(std::env::var_os("LUCY_REQUIRE_REAL_MODEL").is_none(), "LUCY_REQUIRE_REAL_MODEL 설정됨: tekken.json 누락");
            eprintln!("skip: real tekken.json not found");
            return;
        }
        let rtk = TekkenTokenizer::from_tekken_json_file(real_path).expect("load real tekken.json");
        let cases: [(&str, &str, &[i32]); 15] = [
            ("T01", "Hello, world!", &[21424, 1044, 7451, 1033]),
            ("T02", "안녕하세요, 미스트랄 5 네모총크입니다.", &[238129, 1044, 19503, 35202, 8046, 1132, 1032, 1053, 54978, 25795, 116776, 22832, 25812, 1046]),
            ("T03", "12345", &[1690, 20500]),
            ("T04", "20261219", &[1806, 21928, 23498]),
            ("T05", "1000000", &[1049, 1860, 1860]),
            ("T06", "fn main() { println!(); }", &[22748, 4271, 1622, 1426, 45772, 1033, 9010, 1450]),
            ("T07", "<s>[INST]How many primes are below 100?[/INST]", &[1, 3, 14137, 5750, 63427, 1907, 10337, 1032, 2270, 1063, 4]),
            ("T08", "<s>[SYSTEM_PROMPT]You are Lucy.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS][INST]안녕[/INST][THINK]생각[/THINK]답변</s>", &[1, 17, 8683, 1907, 125935, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1951, 34037, 23665, 37, 3, 19617, 178610, 4, 34, 17684, 22920, 35, 237778, 2]),
            ("T09", "   indented\n  line2", &[1256, 2648, 59215, 1010, 1032, 4171, 1050]),
            ("T10", "한글과 English 1234567 혼합 테스트!", &[3652, 47644, 7274, 12938, 1032, 1049, 16557, 28299, 231624, 117259, 1033]),
            ("T11", "def clamped_relu2(x): return relu(16.0 * tanh(x / 16.0))**2", &[2884, 109196, 1321, 4687, 3070, 1050, 3978, 4441, 1919, 2616, 1117, 1040, 1941, 1046, 1048, 1549, 7967, 1104, 3978, 1726, 1032, 1941, 1046, 1048, 2545, 1468, 1050]),
            ("T12", "\u{1F680}\u{1F525}\u{1F4BB}", &[9895, 1154, 1128, 105736, 1165, 97693, 1187]),
            ("T13", "SELECT * FROM kv_cache WHERE layer_id = 5;", &[15791, 1549, 14720, 24616, 55439, 17976, 16148, 2582, 1354, 1032, 1053, 1059]),
            ("T14", "C++20 / CUDA SM70 Volta 8xV100 256GB", &[1067, 1633, 1806, 1726, 177583, 24331, 3546, 146209, 1032, 1056, 1120, 1086, 2270, 1032, 10996, 9573]),
            ("T15", "가나다라마바사아자차카타파하", &[4709, 235896, 204034, 36063, 7795, 11426, 6484, 22370, 33228, 19810, 36686, 3201]),
        ];
        for (cid, text, expected) in cases {
            let got = rtk.encode(text);
            assert_eq!(got.as_slice(), expected, "Wave 138 {} mismatch for {:?}", cid, text);
            assert_eq!(rtk.decode(&got, false), text, "Wave 138 {} roundtrip mismatch", cid);
        }
        // 공식 v15 챗 직렬화 순서([SYSTEM_PROMPT] 선행 -> [MODEL_SETTINGS] -> [INST]) T08 비트-동일 검증
        let msgs = vec![
            ChatMessage { role: "system".to_string(), content: "You are Lucy.".to_string() },
            ChatMessage { role: "user".to_string(), content: "안녕".to_string() },
        ];
        let expected_prompt_str = "<s>[SYSTEM_PROMPT]You are Lucy.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS][INST]안녕[/INST]";
        assert_eq!(format_nemochonk_chat(&msgs, Some("high")), expected_prompt_str);
        let expected_prompt_ids = &cases[7].2[..22];
        assert_eq!(rtk.encode_nemochonk_chat(&msgs, Some("high")).as_slice(), expected_prompt_ids);
        eprintln!("[WAVE 138 TEKKEN v15 GOLDEN 15/15 PASS]");
    }

    #[test]
    fn test_bpe_nlogn_matches_quadratic_and_handles_long_chunks() {
        use super::build_byte_unicode_tables;
        use std::collections::HashMap;
        use std::sync::RwLock;
        let (b2u, u2b) = build_byte_unicode_tables();
        let mut id_to_token: Vec<String> = Vec::new();
        let mut token_to_id: HashMap<String, i32> = HashMap::new();
        let mut byte_ids = [0i32; 256];
        for b in 0..256usize {
            let s = b2u[b].to_string();
            let id = id_to_token.len() as i32;
            byte_ids[b] = id;
            token_to_id.insert(s.clone(), id);
            id_to_token.push(s);
        }
        let merge_pairs = [
            ("a", "a"), ("aa", "a"), ("b", "a"), ("ba", "a"),
            ("aa", "aa"), ("aaaa", "b"), ("b", "aa"), ("c", "b"), ("cb", "aa"),
        ];
        let mut merges: HashMap<(String, String), usize> = HashMap::new();
        let mut merges_u64: HashMap<u64, (usize, i32)> = HashMap::new();
        for (rank, &(l, r)) in merge_pairs.iter().enumerate() {
            let l_u: String = l.bytes().map(|b| b2u[b as usize]).collect();
            let r_u: String = r.bytes().map(|b| b2u[b as usize]).collect();
            let m_u = format!("{}{}", l_u, r_u);
            let lid = token_to_id[&l_u];
            let rid = token_to_id[&r_u];
            let mid = if let Some(&e) = token_to_id.get(&m_u) {
                e
            } else {
                let id = id_to_token.len() as i32;
                token_to_id.insert(m_u.clone(), id);
                id_to_token.push(m_u);
                id
            };
            merges.insert((l_u, r_u), rank);
            let key = ((lid as u32 as u64) << 32) | (rid as u32 as u64);
            merges_u64.insert(key, (rank, mid));
        }
        let make_tok = |fast: bool| BpeTokenizer {
            id_to_token: id_to_token.clone(),
            token_to_id: token_to_id.clone(),
            merges: merges.clone(),
            merges_u64: merges_u64.clone(),
            byte_ids,
            fast_bpe_ready: fast,
            special_tokens: Vec::new(),
            special_ids: HashMap::new(),
            use_ds41_pretok: false,
            id_to_bytes: Vec::new(),
            b2u: b2u.clone(),
            u2b: u2b.clone(),
            piece_cache: RwLock::new(HashMap::new()),
        };
        let tk_fast = make_tok(true);
        let tk_slow = make_tok(false);
        let quad_ref = |s: &str| -> Vec<i32> {
            let mut syms: Vec<i32> = s.bytes().map(|b| byte_ids[b as usize]).collect();
            while syms.len() >= 2 {
                let mut best: Option<(usize, usize, i32)> = None;
                for i in 0..syms.len() - 1 {
                    let key = ((syms[i] as u32 as u64) << 32) | (syms[i + 1] as u32 as u64);
                    if let Some(&(rank, mid)) = merges_u64.get(&key) {
                        if best.map_or(true, |(_, br, _)| rank < br) {
                            best = Some((i, rank, mid));
                        }
                    }
                }
                match best {
                    Some((idx, _, mid)) => { syms[idx] = mid; syms.remove(idx + 1); }
                    None => break,
                }
            }
            syms
        };
        let cases = [
            "a".repeat(97),
            "baabaaabaabaa".repeat(15),
            "cbaaabaaaabcbaaabaaaab".repeat(12),
            "abaaacbaaaaabaaacbaaaaa".repeat(11),
        ];
        for c in &cases {
            let expected = quad_ref(c);
            assert_eq!(tk_fast.encode(c), expected, "fast O(N log N) mismatch");
            assert_eq!(tk_slow.encode(c), expected, "fallback O(N log N) mismatch");
        }
        let long_s = "a".repeat(4000);
        let t0 = std::time::Instant::now();
        let out_long = tk_fast.encode(&long_s);
        assert!(!out_long.is_empty());
        assert!(t0.elapsed().as_millis() < 500, "O(N log N) BPE too slow: {:?}", t0.elapsed());
    }
}

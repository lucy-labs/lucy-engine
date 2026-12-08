//! 외부 의존성 없이 실제 HuggingFace `.safetensors` 파일 헤더를 읽어 텐서 이름·형상·오프셋을 색인하는 로더.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

#[derive(Debug, Clone)]
pub struct SafetensorsIndex {
    pub header_bytes: usize,
    pub tensors: BTreeMap<String, TensorMeta>,
}

impl SafetensorsIndex {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open failed: {}", e))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf).map_err(|e| format!("read header len failed: {}", e))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        if header_len == 0 || header_len > 128 * 1024 * 1024 {
            return Err(format!("invalid safetensors header length: {}", header_len));
        }
        let mut header = vec![0u8; header_len];
        f.read_exact(&mut header).map_err(|e| format!("read header failed: {}", e))?;
        Self::from_header_bytes(&header, 8 + header_len)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < 8 {
            return Err("safetensors buffer too short".into());
        }
        let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        if raw.len() < 8 + header_len {
            return Err("safetensors truncated header".into());
        }
        Self::from_header_bytes(&raw[8..8 + header_len], 8 + header_len)
    }

    fn from_header_bytes(header: &[u8], data_base: usize) -> Result<Self, String> {
        let s = std::str::from_utf8(header).map_err(|e| format!("utf8 error: {}", e))?;
        let mut tensors = BTreeMap::new();
        let bytes = s.as_bytes();
        let mut i = 0usize;
        skip_ws(bytes, &mut i);
        if i >= bytes.len() || bytes[i] != b'{' {
            return Err("expected JSON object".into());
        }
        i += 1;
        loop {
            skip_ws(bytes, &mut i);
            if i >= bytes.len() { break; }
            if bytes[i] == b'}' { break; }
            let key = parse_json_str(bytes, &mut i)?;
            skip_ws(bytes, &mut i);
            expect_byte(bytes, &mut i, b':')?;
            skip_ws(bytes, &mut i);
            if key == "__metadata__" {
                skip_json_value(bytes, &mut i)?;
            } else {
                let meta = parse_tensor_obj(&key, bytes, &mut i, data_base)?;
                tensors.insert(key, meta);
            }
            skip_ws(bytes, &mut i);
            if i < bytes.len() && bytes[i] == b',' {
                i += 1;
            }
        }
        Ok(Self { header_bytes: data_base, tensors })
    }
}

fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\n' | b'\r' | b'\t') {
        *i += 1;
    }
}

fn expect_byte(b: &[u8], i: &mut usize, want: u8) -> Result<(), String> {
    if *i < b.len() && b[*i] == want {
        *i += 1;
        Ok(())
    } else {
        Err(format!("expected '{}' at {}", want as char, *i))
    }
}

fn parse_json_str(b: &[u8], i: &mut usize) -> Result<String, String> {
    expect_byte(b, i, b'"')?;
    let mut out = String::new();
    while *i < b.len() {
        let c = b[*i];
        *i += 1;
        if c == b'"' {
            return Ok(out);
        }
        if c == b'\\' && *i < b.len() {
            let esc = b[*i];
            *i += 1;
            out.push(esc as char);
        } else {
            out.push(c as char);
        }
    }
    Err("unterminated string".into())
}

fn parse_usize(b: &[u8], i: &mut usize) -> Result<usize, String> {
    skip_ws(b, i);
    let start = *i;
    while *i < b.len() && b[*i].is_ascii_digit() {
        *i += 1;
    }
    std::str::from_utf8(&b[start..*i])
        .map_err(|_| "bad int".to_string())?
        .parse::<usize>()
        .map_err(|_| format!("invalid int at {}", start))
}

fn parse_usize_array(b: &[u8], i: &mut usize) -> Result<Vec<usize>, String> {
    expect_byte(b, i, b'[')?;
    let mut v = Vec::new();
    loop {
        skip_ws(b, i);
        if *i < b.len() && b[*i] == b']' {
            *i += 1;
            return Ok(v);
        }
        v.push(parse_usize(b, i)?);
        skip_ws(b, i);
        if *i < b.len() && b[*i] == b',' {
            *i += 1;
        }
    }
}

fn skip_json_value(b: &[u8], i: &mut usize) -> Result<(), String> {
    skip_ws(b, i);
    if *i >= b.len() { return Err("unexpected EOF".into()); }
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
            while *i < b.len() && !matches!(b[*i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
                *i += 1;
            }
            Ok(())
        }
    }
}

fn parse_tensor_obj(name: &str, b: &[u8], i: &mut usize, data_base: usize) -> Result<TensorMeta, String> {
    expect_byte(b, i, b'{')?;
    let mut dtype = String::new();
    let mut shape = Vec::new();
    let mut offsets = Vec::new();
    loop {
        skip_ws(b, i);
        if *i < b.len() && b[*i] == b'}' {
            *i += 1;
            break;
        }
        let k = parse_json_str(b, i)?;
        skip_ws(b, i); expect_byte(b, i, b':')?; skip_ws(b, i);
        match k.as_str() {
            "dtype" => dtype = parse_json_str(b, i)?,
            "shape" => shape = parse_usize_array(b, i)?,
            "data_offsets" => offsets = parse_usize_array(b, i)?,
            _ => skip_json_value(b, i)?,
        }
        skip_ws(b, i);
        if *i < b.len() && b[*i] == b',' { *i += 1; }
    }
    if offsets.len() != 2 {
        return Err(format!("missing data_offsets for {}", name));
    }
    Ok(TensorMeta {
        name: name.to_string(),
        dtype,
        shape,
        data_start: data_base + offsets[0],
        data_end: data_base + offsets[1],
    })
}

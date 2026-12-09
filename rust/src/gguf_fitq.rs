use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub struct GgufTensorLoc {
    pub path: PathBuf,
    pub data_offset: u64,
    pub dims: Vec<u64>,
    pub ttype: u32,
}

pub struct GgufFitqIndex {
    pub tensors: HashMap<String, GgufTensorLoc>,
}

fn read_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64(r: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
fn read_str(r: &mut impl Read) -> Result<String, String> {
    let len = read_u64(r)? as usize;
    let mut b = vec![0u8; len];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}
fn skip_val(r: &mut File, vt: u32) -> Result<(), String> {
    let scalar = |t: u32| -> Option<i64> {
        match t { 0|1|7 => Some(1), 2|3 => Some(2), 4|5|6 => Some(4), 10|11|12 => Some(8), _ => None }
    };
    if let Some(sz) = scalar(vt) {
        r.seek(SeekFrom::Current(sz)).map_err(|e| e.to_string())?;
        return Ok(());
    }
    if vt == 8 {
        let len = read_u64(r)? as i64;
        r.seek(SeekFrom::Current(len)).map_err(|e| e.to_string())?;
        return Ok(());
    }
    if vt == 9 {
        let et = read_u32(r)?;
        let cnt = read_u64(r)?;
        if let Some(sz) = scalar(et) {
            r.seek(SeekFrom::Current(sz * cnt as i64)).map_err(|e| e.to_string())?;
        } else {
            for _ in 0..cnt { skip_val(r, et)?; }
        }
        return Ok(());
    }
    Err(format!("unknown gguf vtype {}", vt))
}

impl GgufFitqIndex {
    pub fn open<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let mut shards: Vec<PathBuf> = fs::read_dir(dir.as_ref()).map_err(|e| e.to_string())?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("gguf"))
            .collect();
        shards.sort();
        if shards.is_empty() {
            return Err(format!("no .gguf shards in {}", dir.as_ref().display()));
        }
        let mut tensors = HashMap::new();
        for sp in shards {
            let mut f = File::open(&sp).map_err(|e| format!("open {}: {}", sp.display(), e))?;
            let mut magic = [0u8; 4];
            f.read_exact(&mut magic).map_err(|e| e.to_string())?;
            if &magic != b"GGUF" { return Err(format!("bad GGUF magic in {}", sp.display())); }
            let _ver = read_u32(&mut f)?;
            let n_tensors = read_u64(&mut f)?;
            let n_kv = read_u64(&mut f)?;
            let mut align: u64 = 32;
            for _ in 0..n_kv {
                let k = read_str(&mut f)?;
                let vt = read_u32(&mut f)?;
                if k == "general.alignment" && vt == 4 {
                    align = read_u32(&mut f)? as u64;
                } else {
                    skip_val(&mut f, vt)?;
                }
            }
            let mut entries = Vec::with_capacity(n_tensors as usize);
            for _ in 0..n_tensors {
                let name = read_str(&mut f)?;
                let nd = read_u32(&mut f)? as usize;
                let mut dims = Vec::with_capacity(nd);
                for _ in 0..nd { dims.push(read_u64(&mut f)?); }
                let ttype = read_u32(&mut f)?;
                let toff = read_u64(&mut f)?;
                entries.push((name, dims, ttype, toff));
            }
            let pos = f.stream_position().map_err(|e| e.to_string())?;
            let data_start = ((pos + align - 1) / align) * align;
            for (name, dims, ttype, toff) in entries {
                tensors.insert(name, GgufTensorLoc {
                    path: sp.clone(),
                    data_offset: data_start + toff,
                    dims,
                    ttype,
                });
            }
        }
        Ok(Self { tensors })
    }

    pub fn read_fitq_t5_experts(&self, name: &str, e_start: usize, e_local: usize, n_dim: usize, k_dim: usize) -> Result<Vec<u8>, String> {
        let loc = self.tensors.get(name).ok_or_else(|| format!("missing GGUF tensor {}", name))?;
        if loc.ttype != 63 {
            return Err(format!("tensor {} has type {}, expected 63 (FITQ_T5)", name, loc.ttype));
        }
        let exp_bytes = n_dim * (k_dim / 128) * 82;
        let total_bytes = e_local * exp_bytes;
        let mut f = File::open(&loc.path).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(loc.data_offset + (e_start * exp_bytes) as u64)).map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; total_bytes];
        f.read_exact(&mut buf).map_err(|e| format!("read {}: {}", name, e))?;
        Ok(buf)
    }

    pub fn read_bf16_as_f16(&self, name: &str) -> Result<Vec<u16>, String> {
        let loc = self.tensors.get(name).ok_or_else(|| format!("missing GGUF tensor {}", name))?;
        let count: usize = loc.dims.iter().map(|&d| d as usize).product();
        let mut f = File::open(&loc.path).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(loc.data_offset)).map_err(|e| e.to_string())?;
        let mut raw = vec![0u8; count * 2];
        f.read_exact(&mut raw).map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(count);
        for ch in raw.chunks_exact(2) {
            let bf = u16::from_le_bytes([ch[0], ch[1]]);
            let fv = f32::from_bits((bf as u32) << 16);
            out.push(f32_to_f16_bits(fv));
        }
        Ok(out)
    }
}

#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = bits & 0x7FFFFF;
    if exp <= 0 {
        if exp < -10 { return sign; }
        let m = (frac | 0x800000) >> (14 - exp);
        sign | ((m + 1) >> 1) as u16
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        let r = frac + 0x1000;
        if (r & 0x800000) != 0 {
            sign | (((exp + 1) as u16) << 10)
        } else {
            sign | ((exp as u16) << 10) | ((r >> 13) as u16)
        }
    }

}

impl GgufFitqIndex {
    pub fn read_q8_0_as_f16(&self, name: &str) -> Result<Vec<u16>, String> {
        let loc = self.tensors.get(name).ok_or_else(|| format!("missing gguf tensor {}", name))?;
        if loc.ttype != 8 { return Err(format!("{} expected Q8_0(8), got {}", name, loc.ttype)); }
        let nelem: usize = loc.dims.iter().map(|&d| d as usize).product();
        let nblk = nelem / 32;
        let bytes = nblk * 34;
        let mut f = File::open(&loc.path).map_err(|e| format!("open {}: {}", loc.path.display(), e))?;
        f.seek(SeekFrom::Start(loc.data_offset)).map_err(|e| format!("seek {}: {}", name, e))?;
        let mut raw = vec![0u8; bytes];
        f.read_exact(&mut raw).map_err(|e| format!("read {}: {}", name, e))?;
        let f16_to_f32 = |h: u16| -> f32 {
            let s = ((h >> 15) & 1) as u32;
            let e = ((h >> 10) & 0x1F) as i32;
            let m = (h & 0x3FF) as u32;
            if e == 0 { return if m == 0 { f32::from_bits(s << 31) } else { (if s != 0 { -1.0f32 } else { 1.0f32 }) * (m as f32) * 2.0f32.powi(-24) }; }
            if e == 31 { return f32::from_bits((s << 31) | 0x7F80_0000 | (m << 13)); }
            f32::from_bits((s << 31) | (((e + 112) as u32) << 23) | (m << 13))
        };
        let f32_to_f16 = |x: f32| -> u16 {
            let b = x.to_bits();
            let s = ((b >> 16) & 0x8000) as u16;
            let e = ((b >> 23) & 0xFF) as i32 - 127 + 15;
            let m = (b >> 13) & 0x3FF;
            if e <= 0 { s } else if e >= 31 { s | 0x7C00 } else { s | ((e as u16) << 10) | (m as u16) }
        };
        let mut out = vec![0u16; nelem];
        for bi in 0..nblk {
            let off = bi * 34;
            let d = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
            let base = bi * 32;
            for j in 0..32 {
                let q = raw[off + 2 + j] as i8 as f32;
                out[base + j] = f32_to_f16(d * q);
            }
        }
        Ok(out)
    }

}

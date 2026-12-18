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

#[derive(Clone, Debug)]
pub struct GgufPleMeta {
    pub multipliers: [i64; 3],
    pub vocab_sizes: [i64; 16],
    pub offsets: [i64; 16],
}

pub struct GgufFitqIndex {
    pub tensors: HashMap<String, GgufTensorLoc>,
    pub ple_meta: Option<GgufPleMeta>,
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
fn read_i64(r: &mut impl Read) -> Result<i64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(i64::from_le_bytes(b))
}
fn read_str(r: &mut impl Read) -> Result<String, String> {
    let len = read_u64(r)? as usize;
    let mut b = vec![0u8; len];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}
fn read_i64_array(r: &mut File) -> Result<Vec<i64>, String> {
    let et = read_u32(r)?;
    let cnt = read_u64(r)? as usize;
    let mut out = Vec::with_capacity(cnt);
    for _ in 0..cnt {
        let v = match et {
            4 => read_u32(r)? as i64,
            5 => { let mut b = [0u8; 4]; r.read_exact(&mut b).map_err(|e| e.to_string())?; i32::from_le_bytes(b) as i64 }
            10 => read_u64(r)? as i64,
            11 => read_i64(r)?,
            _ => return Err(format!("unsupported int array et={}", et)),
        };
        out.push(v);
    }
    Ok(out)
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

#[inline]
pub fn f16_to_f32_bits(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as u32;
    if e == 0 {
        return if m == 0 {
            f32::from_bits(s << 31)
        } else {
            (if s != 0 { -1.0f32 } else { 1.0f32 }) * (m as f32) * 2.0f32.powi(-24)
        };
    }
    if e == 31 {
        return f32::from_bits((s << 31) | 0x7F80_0000 | (m << 13));
    }
    f32::from_bits((s << 31) | (((e + 112) as u32) << 23) | (m << 13))
}

#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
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

/// Un-permutes GGUF linear-attention output columns from (n_grp, n_kh, dv) to HF (n_kh, n_grp, dv).
pub fn unperm_gdn_v_cols_u16(
    src: &[u16],
    n_rows: usize,
    n_grp: usize,
    n_kh: usize,
    dv: usize,
) -> Vec<u16> {
    let d_cols = n_grp * n_kh * dv;
    assert_eq!(src.len(), n_rows * d_cols, "unperm_gdn_v_cols_u16 size mismatch");
    let mut out = vec![0u16; src.len()];
    for row in 0..n_rows {
        let row_base = row * d_cols;
        for kh in 0..n_kh {
            for g in 0..n_grp {
                let src_off = row_base + (g * n_kh + kh) * dv;
                let dst_off = row_base + (kh * n_grp + g) * dv;
                out[dst_off..dst_off + dv].copy_from_slice(&src[src_off..src_off + dv]);
            }
        }
    }
    out
}

/// Un-permutes GGUF linear-attention rows from (n_grp, n_kh, dv, cols) to HF (n_kh, n_grp, dv, cols).
pub fn unperm_gdn_v_rows_u16(
    src: &[u16],
    n_grp: usize,
    n_kh: usize,
    dv: usize,
    cols: usize,
) -> Vec<u16> {
    let n_rows = n_grp * n_kh * dv;
    assert_eq!(src.len(), n_rows * cols, "unperm_gdn_v_rows_u16 size mismatch");
    let mut out = vec![0u16; src.len()];
    let blk = dv * cols;
    for kh in 0..n_kh {
        for g in 0..n_grp {
            let src_off = (g * n_kh + kh) * blk;
            let dst_off = (kh * n_grp + g) * blk;
            out[dst_off..dst_off + blk].copy_from_slice(&src[src_off..src_off + blk]);
        }
    }
    out
}

/// Un-permutes GGUF 1D vector of length n_grp * n_kh from (n_grp, n_kh) to HF (n_kh, n_grp).
pub fn unperm_gdn_vec_f32(src: &[f32], n_grp: usize, n_kh: usize) -> Vec<f32> {
    assert_eq!(src.len(), n_grp * n_kh, "unperm_gdn_vec_f32 size mismatch");
    let mut out = vec![0.0f32; src.len()];
    for kh in 0..n_kh {
        for g in 0..n_grp {
            out[kh * n_grp + g] = src[g * n_kh + kh];
        }
    }
    out
}

/// Standard GGML IQ4_NL lookup table (16 non-linear 4-bit centroids).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Dequantizes a single GGML IQ4_NL row of `n_blocks * 32` elements (`n_blocks * 18` bytes) to FP16.
#[inline]
pub fn dequant_iq4_nl_row_to_f16(raw: &[u8], out: &mut [u16]) {
    let n_blocks = raw.len() / 18;
    debug_assert_eq!(out.len(), n_blocks * 32);
    for b in 0..n_blocks {
        let o = b * 18;
        let d = f16_to_f32_bits(u16::from_le_bytes([raw[o], raw[o + 1]]));
        let base = b * 32;
        for j in 0..16 {
            let byte = raw[o + 2 + j];
            let lo = KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32;
            let hi = KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
            out[base + j] = f32_to_f16_bits(d * lo);
            out[base + 16 + j] = f32_to_f16_bits(d * hi);
        }
    }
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
        let mut ple_mult: Option<Vec<i64>> = None;
        let mut ple_vs: Option<Vec<i64>> = None;
        let mut ple_off: Option<Vec<i64>> = None;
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
                } else if k == "qwen4exp.ple.layer_multipliers" && vt == 9 {
                    ple_mult = Some(read_i64_array(&mut f)?);
                } else if k == "qwen4exp.ple.head_vocab_sizes" && vt == 9 {
                    ple_vs = Some(read_i64_array(&mut f)?);
                } else if k == "qwen4exp.ple.head_offsets" && vt == 9 {
                    ple_off = Some(read_i64_array(&mut f)?);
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
        let ple_meta = match (ple_mult, ple_vs, ple_off) {
            (Some(m), Some(vs), Some(off)) if m.len() == 3 && vs.len() == 16 && off.len() == 16 => {
                let mut multipliers = [0i64; 3];
                let mut vocab_sizes = [0i64; 16];
                let mut offsets = [0i64; 16];
                multipliers.copy_from_slice(&m);
                vocab_sizes.copy_from_slice(&vs);
                offsets.copy_from_slice(&off);
                Some(GgufPleMeta { multipliers, vocab_sizes, offsets })
            }
            _ => None,
        };
        Ok(Self { tensors, ple_meta })
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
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
        let mut out = vec![0u16; nelem];
        for bi in 0..nblk {
            let off = bi * 34;
            let d = f16_to_f32_bits(u16::from_le_bytes([raw[off], raw[off + 1]]));
            let base = bi * 32;
            for j in 0..32 {
                let q = raw[off + 2 + j] as i8 as f32;
                out[base + j] = f32_to_f16_bits(d * q);
            }
        }
        Ok(out)
    }

    /// Reads any dense GGUF tensor (F32/F16/BF16/Q8_0) as F32.
    pub fn read_any_as_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let loc = self.tensors.get(name).ok_or_else(|| format!("missing gguf tensor {}", name))?;
        let nelem: usize = loc.dims.iter().map(|&d| d as usize).product();
        let mut f = File::open(&loc.path).map_err(|e| format!("open {}: {}", loc.path.display(), e))?;
        f.seek(SeekFrom::Start(loc.data_offset)).map_err(|e| format!("seek {}: {}", name, e))?;
        match loc.ttype {
            0 => {
                let mut raw = vec![0u8; nelem * 4];
                f.read_exact(&mut raw).map_err(|e| format!("read {}: {}", name, e))?;
                Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
            }
            1 => {
                let mut raw = vec![0u8; nelem * 2];
                f.read_exact(&mut raw).map_err(|e| format!("read {}: {}", name, e))?;
                Ok(raw.chunks_exact(2).map(|c| f16_to_f32_bits(u16::from_le_bytes([c[0], c[1]]))).collect())
            }
            30 => {
                let mut raw = vec![0u8; nelem * 2];
                f.read_exact(&mut raw).map_err(|e| format!("read {}: {}", name, e))?;
                Ok(raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect())
            }
            8 => {
                let nblk = nelem / 32;
                let mut raw = vec![0u8; nblk * 34];
                f.read_exact(&mut raw).map_err(|e| format!("read {}: {}", name, e))?;
                let mut out = vec![0.0f32; nelem];
                for bi in 0..nblk {
                    let off = bi * 34;
                    let d = f16_to_f32_bits(u16::from_le_bytes([raw[off], raw[off + 1]]));
                    let base = bi * 32;
                    for j in 0..32 {
                        out[base + j] = d * (raw[off + 2 + j] as i8 as f32);
                    }
                }
                Ok(out)
            }
            t => Err(format!("unsupported gguf dtype {} for {}", t, name)),
        }
    }

    /// Reads any dense GGUF tensor (F32/F16/BF16/Q8_0) as FP16 bits.
    pub fn read_any_as_f16(&self, name: &str) -> Result<Vec<u16>, String> {
        let loc = self.tensors.get(name).ok_or_else(|| format!("missing gguf tensor {}", name))?;
        match loc.ttype {
            1 => {
                let nelem: usize = loc.dims.iter().map(|&d| d as usize).product();
                let mut f = File::open(&loc.path).map_err(|e| format!("open {}: {}", loc.path.display(), e))?;
                f.seek(SeekFrom::Start(loc.data_offset)).map_err(|e| format!("seek {}: {}", name, e))?;
                let mut raw = vec![0u8; nelem * 2];
                f.read_exact(&mut raw).map_err(|e| format!("read {}: {}", name, e))?;
                Ok(raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
            }
            8 => self.read_q8_0_as_f16(name),
            30 => self.read_bf16_as_f16(name),
            0 => Ok(self.read_any_as_f32(name)?.into_iter().map(f32_to_f16_bits).collect()),
            t => Err(format!("unsupported gguf dtype {} for {}", t, name)),
        }
    }

    /// Reads a GGUF +1.0-baked RMSNorm weight and converts back to HF zero-centered (w - 1.0) FP16.
    pub fn read_norm_minus1_as_f16(&self, name: &str) -> Result<Vec<u16>, String> {
        Ok(self.read_any_as_f32(name)?.into_iter().map(|v| f32_to_f16_bits(v - 1.0f32)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unperm_gdn_roundtrip() {
        let n_grp = 3;
        let n_kh = 16;
        let dv = 2;
        let cols = 4;
        let mut src = vec![0u16; n_grp * n_kh * dv * cols];
        for g in 0..n_grp {
            for kh in 0..n_kh {
                let tag = ((kh * 10 + g) as u16) + 1;
                let base = (g * n_kh + kh) * dv * cols;
                for i in 0..dv * cols { src[base + i] = tag; }
            }
        }
        let dst = unperm_gdn_v_rows_u16(&src, n_grp, n_kh, dv, cols);
        for kh in 0..n_kh {
            for g in 0..n_grp {
                let base = (kh * n_grp + g) * dv * cols;
                assert_eq!(dst[base], ((kh * 10 + g) as u16) + 1);
            }
        }
        let v_src: Vec<f32> = (0..n_grp).flat_map(|g| (0..n_kh).map(move |kh| (kh * 10 + g) as f32)).collect();
        let v_dst = unperm_gdn_vec_f32(&v_src, n_grp, n_kh);
        assert_eq!(v_dst[0], 0.0);
        assert_eq!(v_dst[1], 1.0);
        assert_eq!(v_dst[3], 10.0);
    }

    #[test]
    fn test_iq4_nl_dequant_exact() {
        let mut raw = [0u8; 18];
        let one_f16 = f32_to_f16_bits(1.0).to_le_bytes();
        raw[0] = one_f16[0];
        raw[1] = one_f16[1];
        // byte j=0: lo=0 (-127), hi=15 (+113)
        raw[2] = (15 << 4) | 0;
        let mut out = [0u16; 32];
        dequant_iq4_nl_row_to_f16(&raw, &mut out);
        assert!((f16_to_f32_bits(out[0]) - (-127.0)).abs() < 1e-3);
        assert!((f16_to_f32_bits(out[16]) - 113.0).abs() < 1e-3);
    }
}

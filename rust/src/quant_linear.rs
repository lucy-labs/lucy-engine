//! Unified Quantization Layer (Tier-1: FP16 / W8A16 / Int4Affine / Mxfp4E8m0).
//!
//! Pure Rust stdlib only (zero external crates). Static enum dispatch (`LinearWeight`)
//! ensures zero vtable overhead. W8A16 and zero-scratch Int4Affine paths perform zero
//! lazy allocations and are directly CUDA Graph capture-safe; FP16 (`M > 4`) and
//! workspace-backed large-`M` Int4Affine (`M >= 128`) require cuBLAS handle warmup on
//! the same device/thread prior to graph capture.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum LayerRole {
    AttentionQkv = 0,
    AttentionOut = 1,
    MlpGateUp = 2,
    MlpDown = 3,
    SharedExpert = 4,
    RouterGate = 5,
    MtpLinear = 6,
    LmHead = 7,
    VisionProj = 8,
}

impl LayerRole {
    #[inline]
    pub const fn bit(self) -> u32 {
        1u32 << (self as u32)
    }
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp8ScaleMode {
    PerTensorF32 = 0,
    PerRowF32 = 1,
    Block128x128F32 = 2,
    Block128x128E8m0 = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantKind {
    Fp16,
    W8A16,
    Int4Affine { group_size: i32 },
    Mxfp4E8m0,
    Fp8E4m3(Fp8ScaleMode),
    Nvfp4E2m1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantPolicy {
    pub w8a16_dense: bool,
    pub w8a16_lmhead: bool,
    /// Bitmask of `LayerRole::bit()` forced to stay FP16 regardless of global W8A16 flags.
    /// Default protects `RouterGate` and `MtpLinear` (19.09 dB sensitive).
    pub force_fp16_roles: u32,
}

impl Default for QuantPolicy {
    fn default() -> Self {
        Self {
            w8a16_dense: false,
            w8a16_lmhead: false,
            force_fp16_roles: LayerRole::RouterGate.bit() | LayerRole::MtpLinear.bit(),
        }
    }
}

fn parse_env_bool(name: &str) -> Option<bool> {
    std::env::var(name).ok().and_then(|v| {
        match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" => Some(true),
            "0" | "false" | "off" | "no" => Some(false),
            _ => None,
        }
    })
}

impl QuantPolicy {
    /// Load policy from environment (`LUCY_NEMOCHONK_W8A16`, `LUCY_QUANT_W8A16_DENSE`,
    /// `LUCY_QUANT_W8A16_LMHEAD`, `LUCY_QUANT_FORCE_FP16_ROLES`).
    pub fn from_env() -> Self {
        let mut p = Self::default();
        if let Some(en) = parse_env_bool("LUCY_NEMOCHONK_W8A16") {
            p.w8a16_dense = en;
            p.w8a16_lmhead = en;
        }
        if let Some(en) = parse_env_bool("LUCY_QUANT_W8A16_DENSE") {
            p.w8a16_dense = en;
        }
        if let Some(en) = parse_env_bool("LUCY_QUANT_W8A16_LMHEAD") {
            p.w8a16_lmhead = en;
        }
        if let Ok(raw) = std::env::var("LUCY_QUANT_FORCE_FP16_ROLES") {
            let t = raw.trim();
            let parsed = if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                u32::from_str_radix(hex, 16).ok()
            } else {
                t.parse::<u32>().ok()
            };
            if let Some(mask) = parsed {
                p.force_fp16_roles = mask;
            }
        }
        p
    }

    /// Convenience constructor for Mistral 5 26/27 W8A16 mode (protects RouterGate & MtpLinear).
    /// GB10 Unified Memory (128 GiB UMA) loader hint: call posix_fadvise(DONTNEED) to prevent page-cache double residency.
    pub fn gb10_unified_fadvise_enabled() -> bool {
        parse_env_bool("LUCY_GB10_FADVISE_DONTNEED").unwrap_or(true)
    }

    pub const fn nemochonk_w8a16() -> Self {
        Self {
            w8a16_dense: true,
            w8a16_lmhead: true,
            force_fp16_roles: LayerRole::RouterGate.bit() | LayerRole::MtpLinear.bit(),
        }
    }

    #[inline]
    pub const fn want_w8a16(&self, role: LayerRole) -> bool {
        if (self.force_fp16_roles & role.bit()) != 0 {
            return false;
        }
        match role {
            LayerRole::LmHead => self.w8a16_lmhead,
            LayerRole::RouterGate | LayerRole::MtpLinear | LayerRole::VisionProj => false,
            _ => self.w8a16_dense,
        }
    }
}

// ---- Pure-Rust IEEE-754 FP16 <-> FP32 helpers (RNE) & Load-time Per-Row W8A16 Packer ----

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[inline]
pub fn f32_to_f16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return if mant != 0 { sign | 0x7E00 } else { sign | 0x7C00 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -14 {
        if unbiased < -25 {
            return sign;
        }
        let full_m = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half = 1u32 << (shift - 1);
        let rem = full_m & ((1u32 << shift) - 1);
        let mut q = full_m >> shift;
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let h_exp = (unbiased + 15) as u32;
    let round_bit = 0x0000_1000u32;
    let rem = mant & 0x0000_1FFF;
    let mut q = mant >> 13;
    if rem > round_bit || (rem == round_bit && (q & 1) != 0) {
        q += 1;
        if q == 0x0400 {
            let ne = h_exp + 1;
            if ne >= 31 {
                return sign | 0x7C00;
            }
            return sign | ((ne as u16) << 10);
        }
    }
    sign | ((h_exp as u16) << 10) | (q as u16)
}

/// Load-time per-row symmetric INT8 quantization from FP16 row-major weights `[N, K]`.
/// Quantizes each row against its actual FP16-rounded scale (`amax / 127.0`) to eliminate
/// scale rounding bias; zero/non-finite rows safely emit zero weights and zero scale.
pub fn quantize_f16_rows_to_w8a16(w_f16: &[u16], n: usize, k: usize) -> (Vec<i8>, Vec<u16>) {
    let total = n.checked_mul(k).expect("quantize_f16_rows_to_w8a16: n * k overflow");
    assert_eq!(w_f16.len(), total, "quantize_f16_rows_to_w8a16: shape mismatch");
    let mut w_i8 = vec![0i8; n * k];
    let mut w_sc = vec![0u16; n];
    for r in 0..n {
        let row = &w_f16[r * k..(r + 1) * k];
        let mut amax = 0.0f32;
        for &hb in row {
            let v = f16_to_f32(hb);
            if v.is_finite() {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
        }
        if amax <= 0.0f32 {
            w_sc[r] = 0u16;
            continue;
        }
        let raw_sc = amax / 127.0f32;
        // Ensure non-zero FP16 scale (min positive FP16 subnormal = 2^-24) so small rows don't vanish
        let sc_h = f32_to_f16_rne(raw_sc).max(1u16);
        let sc_f = f16_to_f32(sc_h);
        let inv_sc = if sc_f > 0.0f32 { 1.0f32 / sc_f } else { 0.0f32 };
        w_sc[r] = sc_h;
        let dst = &mut w_i8[r * k..(r + 1) * k];
        for c in 0..k {
            let v = f16_to_f32(row[c]);
            let q = if v.is_finite() {
                (v * inv_sc).round().clamp(-127.0f32, 127.0f32) as i8
            } else {
                0i8
            };
            dst[c] = q;
        }
    }
    (w_i8, w_sc)
}


/// Single canonical pure-Rust codec module (Report #109): FP16/BF16, FP8 E4M3FN (256-const LUT + 252/252 RNE),
/// FP4 E2M1 (7/7 RNE + NaN->0 guard), and SM121 128x4 NVFP4 scale-factor swizzle.
pub mod codecs {
    pub use super::{f16_to_f32, f32_to_f16_rne};

    #[inline]
    pub const fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    #[inline]
    pub fn bf16_to_f16_u16(b: u16) -> u16 {
        f32_to_f16_rne(bf16_to_f32(b))
    }

    const fn build_fp8_e4m3_lut() -> [f32; 256] {
        let mut lut = [0.0f32; 256];
        let mut i = 0usize;
        while i < 256 {
            let sign = ((i as u32) & 0x80) << 24;
            let exp = ((i as u32) >> 3) & 0x0F;
            let mant = (i as u32) & 0x07;
            if exp == 15 && mant == 7 {
                lut[i] = f32::NAN;
            } else if exp == 0 {
                if mant == 0 {
                    lut[i] = f32::from_bits(sign);
                } else {
                    // mant * 2^-9 -> normalize
                    let mut m = mant;
                    let mut e: i32 = -9;
                    while (m & 0x08) == 0 {
                        m <<= 1;
                        e -= 1;
                    }
                    // m now has bit 3 set (value = (1 + (m&7)/8) * 2^(e+3))
                    let f_exp = ((e + 3 + 127) as u32) << 23;
                    let f_mant = (m & 0x07) << 20;
                    lut[i] = f32::from_bits(sign | f_exp | f_mant);
                }
            } else {
                let f_exp = ((exp + 120) as u32) << 23;
                let f_mant = mant << 20;
                lut[i] = f32::from_bits(sign | f_exp | f_mant);
            }
            i += 1;
        }
        lut
    }

    pub const FP8_E4M3_LUT: [f32; 256] = build_fp8_e4m3_lut();

    /// Exact FP8 E4M3FN -> f32 via 256-entry const LUT (`0x7F`/`0xFF` return `f32::NAN`).
    #[inline]
    pub const fn fp8_e4m3_to_f32(b: u8) -> f32 {
        FP8_E4M3_LUT[b as usize]
    }

    /// Exact f32 -> FP8 E4M3FN (252/252 midpoints RNE, saturates to +/-448.0, NaN -> 0x7F).
    #[inline]
    pub fn f32_to_fp8_e4m3_rne(x: f32) -> u8 {
        if x.is_nan() {
            return 0x7F;
        }
        let bits = x.to_bits();
        let sign = ((bits >> 24) & 0x80) as u8;
        let a = x.abs();
        if a >= 448.0 {
            return sign | 0x7E;
        }
        if a < 0.0009765625 {
            return sign;
        }
        if a < 0.015625 {
            let scaled = a * 512.0;
            let fl = scaled.floor();
            let frac = scaled - fl;
            let mut q = fl as u32;
            if frac > 0.5 || (frac == 0.5 && (q & 1) != 0) {
                q += 1;
            }
            return if q >= 8 { sign | 0x08 } else { sign | (q as u8) };
        }
        let mut exp = ((bits >> 23) & 0xFF) as i32 - 127;
        let mant = bits & 0x007F_FFFF;
        let mut q = mant >> 20;
        let rem = mant & 0x000F_FFFF;
        if rem > 0x0008_0000 || (rem == 0x0008_0000 && (q & 1) != 0) {
            q += 1;
            if q == 8 {
                q = 0;
                exp += 1;
            }
        }
        let e4 = exp + 7;
        if e4 > 15 || (e4 == 15 && q >= 7) {
            return sign | 0x7E;
        }
        sign | ((e4 as u8) << 3) | (q as u8)
    }

    /// Exact f32 -> FP4 E2M1 RNE (7/7 midpoints exact, NaN -> 0 safe guard).
    #[inline]
    pub fn f32_to_fp4_e2m1_rne(x: f32) -> u8 {
        if x.is_nan() {
            return 0;
        }
        let sign = if x.is_sign_negative() { 8u8 } else { 0u8 };
        let a = x.abs();
        let mag = if a <= 0.25 {
            0
        } else if a < 0.75 {
            1
        } else if a <= 1.25 {
            2
        } else if a < 1.75 {
            3
        } else if a <= 2.50 {
            4
        } else if a < 3.50 {
            5
        } else if a <= 5.00 {
            6
        } else {
            7
        };
        sign | mag
    }

    /// Load-time 1-shot bijective 128x4 NVFP4 scale-factor swizzle for SM121 Blackwell MMA.
    /// Input `sf_rowmajor`: `[rows, k_groups]` (`k_groups = k / 16`).
    /// Output: `[ceil(rows/128), ceil(k_groups/4), 32, 4, 4]` flattened bytes.
    pub fn swizzle_nvfp4_sf_128x4(sf_rowmajor: &[u8], rows: usize, k_groups: usize) -> Vec<u8> {
        assert_eq!(sf_rowmajor.len(), rows * k_groups, "swizzle_nvfp4_sf_128x4: shape mismatch");
        let row_tiles = (rows + 127) / 128;
        let k_tiles = (k_groups + 3) / 4;
        let mut out = vec![0u8; row_tiles * k_tiles * 32 * 4 * 4];
        for m in 0..rows {
            let row_tile = m >> 7;
            let r = m & 127;
            let sub = r >> 5;
            let lane_r = r & 31;
            for g in 0..k_groups {
                let k_tile = g >> 2;
                let k_sub = g & 3;
                let dst_idx = (((row_tile * k_tiles + k_tile) * 32 + lane_r) * 16) + (sub * 4 + k_sub);
                out[dst_idx] = sf_rowmajor[m * k_groups + g];
            }
        }
        out
    }

    /// Inverse of `swizzle_nvfp4_sf_128x4` (used for verification & bijection tests).
    pub fn unswizzle_nvfp4_sf_128x4(swizzled: &[u8], rows: usize, k_groups: usize) -> Vec<u8> {
        let k_tiles = (k_groups + 3) / 4;
        let mut out = vec![0u8; rows * k_groups];
        for m in 0..rows {
            let row_tile = m >> 7;
            let r = m & 127;
            let sub = r >> 5;
            let lane_r = r & 31;
            for g in 0..k_groups {
                let k_tile = g >> 2;
                let k_sub = g & 3;
                let src_idx = (((row_tile * k_tiles + k_tile) * 32 + lane_r) * 16) + (sub * 4 + k_sub);
                out[m * k_groups + g] = swizzled[src_idx];
            }
        }
        out
    }
}

/// Auto-detect quantization family for a layer `prefix` from Safetensors `(tensor_name, dtype, shape)` metadata
/// (Report #109 6/6 checkpoint families: MXFP4, Int4Affine, NVFP4, FP8 Block128x128F32, FP8 PerTensor/PerRow, FP16/W8A16).
pub fn detect_quant_kind_from_meta(
    prefix: &str,
    tensors: &[(&str, &str, &[usize])],
    role: LayerRole,
    policy: &QuantPolicy,
) -> QuantKind {
    let has = |suffix: &str| -> Option<(&str, &[usize])> {
        let full = format!("{}.{}", prefix, suffix);
        tensors.iter().find(|(n, _, _)| *n == full).map(|(_, dt, sh)| (*dt, *sh))
    };
    if has("blocks").is_some() && has("scales").is_some() {
        return QuantKind::Mxfp4E8m0;
    }
    let infer_i4_gs = |w_sh: &[usize], s_sh: &[usize], transposed: bool| -> i32 {
        if w_sh.len() == 2 && s_sh.len() == 2 {
            let (k_pack, n_grp) = if transposed { (w_sh[0], s_sh[0]) } else { (w_sh[1], s_sh[1]) };
            if n_grp > 0 {
                let k_elems = k_pack.saturating_mul(8);
                if k_elems % n_grp == 0 {
                    let gs = (k_elems / n_grp) as i32;
                    if matches!(gs, 32 | 64 | 128) {
                        return gs;
                    }
                }
            }
        }
        128
    };
    if let Some((_, wsh)) = has("weight_packed") {
        if let Some((_, ssh)) = has("weight_scale").or_else(|| has("weight_offset")) {
            return QuantKind::Int4Affine { group_size: infer_i4_gs(wsh, ssh, false) };
        }
    }
    if let Some((_, wsh)) = has("qweight") {
        if let Some((_, ssh)) = has("scales") {
            let tr = wsh.len() == 2 && ssh.len() == 2 && wsh[1] == ssh[1] && wsh[0] != ssh[0];
            return QuantKind::Int4Affine { group_size: infer_i4_gs(wsh, ssh, tr) };
        }
    }
    if has("weight").is_some() && has("weight_scale").is_some() && has("weight_scale_2").is_some() {
        return QuantKind::Nvfp4E2m1;
    }
    if let Some((dt, _)) = has("weight") {
        if dt == "F8_E4M3" || dt == "FP8_E4M3" {
            if let Some((sdt, _)) = has("weight_scale_inv") {
                return if sdt == "U8" {
                    QuantKind::Fp8E4m3(Fp8ScaleMode::Block128x128E8m0)
                } else {
                    QuantKind::Fp8E4m3(Fp8ScaleMode::Block128x128F32)
                };
            }
            if let Some((_, ssh)) = has("weight_scale") {
                let elems: usize = ssh.iter().product();
                return if elems <= 1 {
                    QuantKind::Fp8E4m3(Fp8ScaleMode::PerTensorF32)
                } else {
                    QuantKind::Fp8E4m3(Fp8ScaleMode::PerRowF32)
                };
            }
            return QuantKind::Fp8E4m3(Fp8ScaleMode::PerTensorF32);
        }
    }
    if policy.want_w8a16(role) {
        QuantKind::W8A16
    } else {
        QuantKind::Fp16
    }
}

/// Validate FP8 E4M3 weight & scale buffer layout (checked arithmetic, available on CPU & CUDA).
pub fn validate_fp8_layout(
    w_bytes: usize,
    scale_bytes: Option<usize>,
    scale_scalar: f32,
    scale_mode: Fp8ScaleMode,
    blk_n: i32,
    blk_k: i32,
    n: usize,
    k: usize,
) -> Result<(i32, i32), String> {
    const MAX_DIM: usize = 1 << 29;
    if n == 0 || k == 0 || n > MAX_DIM || k > MAX_DIM {
        return Err(format!("LinearWeight::Fp8E4m3 invalid dims N={} K={}", n, k));
    }
    if !scale_scalar.is_finite() {
        return Err(format!("LinearWeight::Fp8E4m3 non-finite scale_scalar={}", scale_scalar));
    }
    let elems = n.checked_mul(k).ok_or_else(|| "LinearWeight::Fp8E4m3 N*K overflow".to_string())?;
    if w_bytes < elems {
        return Err(format!("LinearWeight::Fp8E4m3 w_fp8 too small: {} < {}", w_bytes, elems));
    }
    match scale_mode {
        Fp8ScaleMode::PerTensorF32 => {}
        Fp8ScaleMode::PerRowF32 => {
            let need = n.checked_mul(4).ok_or_else(|| "PerRowF32 scale bytes overflow".to_string())?;
            let got = scale_bytes.ok_or_else(|| "PerRowF32 requires scale_buf".to_string())?;
            if got < need {
                return Err(format!("PerRowF32 scale_buf too small: {} < {}", got, need));
            }
        }
        Fp8ScaleMode::Block128x128F32 | Fp8ScaleMode::Block128x128E8m0 => {
            if blk_n <= 0 || blk_k <= 0 {
                return Err(format!("FP8 block mode requires positive blk_n/blk_k (got {}x{})", blk_n, blk_k));
            }
            let bn = n.div_ceil(blk_n as usize);
            let bk = k.div_ceil(blk_k as usize);
            let elem_sz = if scale_mode == Fp8ScaleMode::Block128x128F32 { 4usize } else { 1usize };
            let need = bn.checked_mul(bk).and_then(|x| x.checked_mul(elem_sz))
                .ok_or_else(|| "FP8 block scale bytes overflow".to_string())?;
            let got = scale_bytes.ok_or_else(|| format!("{:?} requires scale_buf", scale_mode))?;
            if got < need {
                return Err(format!("{:?} scale_buf too small: {} < {}", scale_mode, got, need));
            }
        }
    }
    Ok((n as i32, k as i32))
}

/// Validate NVFP4 E2M1 weight, E4M3 scale, and optional SM121 128x4 swizzled SF buffer layout.
pub fn validate_nvfp4_layout(
    w_bytes: usize,
    s8_bytes: usize,
    scale_2: f32,
    sf_swizzled_bytes: Option<usize>,
    n: usize,
    k: usize,
) -> Result<(i32, i32), String> {
    const MAX_DIM: usize = 1 << 29;
    if n == 0 || k == 0 || n > MAX_DIM || k > MAX_DIM {
        return Err(format!("LinearWeight::Nvfp4E2m1 invalid dims N={} K={}", n, k));
    }
    if (k & 15) != 0 {
        return Err(format!("LinearWeight::Nvfp4E2m1 requires K % 16 == 0 (got {})", k));
    }
    if !scale_2.is_finite() {
        return Err(format!("LinearWeight::Nvfp4E2m1 non-finite scale_2={}", scale_2));
    }
    let elems = n.checked_mul(k).ok_or_else(|| "LinearWeight::Nvfp4E2m1 N*K overflow".to_string())?;
    if w_bytes < elems / 2 || s8_bytes < elems / 16 {
        return Err(format!(
            "LinearWeight::Nvfp4E2m1 buffer too small: w={} (need {}), s8={} (need {})",
            w_bytes, elems / 2, s8_bytes, elems / 16
        ));
    }
    if let Some(sw_b) = sf_swizzled_bytes {
        let n_tiles = n.div_ceil(128);
        let k_tiles = k.div_ceil(64);
        let need_sw = n_tiles.checked_mul(k_tiles).and_then(|x| x.checked_mul(512))
            .ok_or_else(|| "NVFP4 swizzle bytes overflow".to_string())?;
        if sw_b < need_sw {
            return Err(format!("NVFP4 sf_swizzled too small: {} < {}", sw_b, need_sw));
        }
    }
    Ok((n as i32, k as i32))
}

// ---- CUDA Static LinearWeight Abstraction (Zero vtable overhead; encapsulated GPU ownership) ----

#[cfg(feature = "cuda")]
pub mod cuda_ops {
    use super::*;
    use crate::cuda_ffi::*;
    use std::ffi::c_void;

    const MAX_LINEAR_DIM: usize = 1 << 29;

    #[inline]
    fn ck(rc: i32, ctx: &str) -> Result<(), String> {
        if rc == 0 { Ok(()) } else { Err(format!("CUDA 오류 rc={} ({})", rc, ctx)) }
    }

    fn validate_dims(n: usize, k: usize) -> Result<(i32, i32, usize), String> {
        if n == 0 || k == 0 || n > MAX_LINEAR_DIM || k > MAX_LINEAR_DIM {
            return Err(format!("LinearWeight invalid dims: n={} k={}", n, k));
        }
        let n_i32 = i32::try_from(n).map_err(|_| format!("LinearWeight n={} exceeds i32", n))?;
        let k_i32 = i32::try_from(k).map_err(|_| format!("LinearWeight k={} exceeds i32", k))?;
        let elems = n.checked_mul(k).ok_or_else(|| format!("LinearWeight n*k overflow: {}*{}", n, k))?;
        Ok((n_i32, k_i32, elems))
    }

    /// Exclusively-owned CUDA device buffer. Fields are private to prevent safe aliasing or double-free.
    pub struct QDevBuf {
        dev_id: i32,
        ptr: *mut c_void,
        bytes: usize,
    }
    unsafe impl Send for QDevBuf {}
    unsafe impl Sync for QDevBuf {}

    impl QDevBuf {
        pub fn alloc(dev_id: i32, bytes: usize) -> Result<Self, String> {
            let alloc_b = bytes.max(16);
            let mut ptr: *mut c_void = std::ptr::null_mut();
            unsafe {
                ck(v100_sm70_set_device(dev_id), "q_set_dev")?;
                ck(v100_sm70_malloc(&mut ptr, alloc_b), "q_malloc")?;
            }
            Ok(Self { dev_id, ptr, bytes: alloc_b })
        }
        pub fn from_bytes(dev_id: i32, data: &[u8], st: *mut c_void) -> Result<Self, String> {
            let buf = Self::alloc(dev_id, data.len())?;
            if !data.is_empty() {
                unsafe {
                    ck(v100_sm70_memcpy_h2d(buf.ptr, data.as_ptr() as *const c_void, data.len(), st), "q_h2d")?;
                    ck(v100_sm70_stream_sync(st), "q_h2d_sync")?;
                }
            }
            Ok(buf)
        }
        pub fn from_u16(dev_id: i32, data: &[u16], st: *mut c_void) -> Result<Self, String> {
            let byte_len = data.len().checked_mul(2).ok_or_else(|| "QDevBuf::from_u16 overflow".to_string())?;
            let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, byte_len) };
            Self::from_bytes(dev_id, bytes, st)
        }
        pub fn from_i8(dev_id: i32, data: &[i8], st: *mut c_void) -> Result<Self, String> {
            let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len()) };
            Self::from_bytes(dev_id, bytes, st)
        }
        pub fn from_u32(dev_id: i32, data: &[u32], st: *mut c_void) -> Result<Self, String> {
            let byte_len = data.len().checked_mul(4).ok_or_else(|| "QDevBuf::from_u32 overflow".to_string())?;
            let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, byte_len) };
            Self::from_bytes(dev_id, bytes, st)
        }

        /// Adopt exclusive ownership of a raw `cudaMalloc` pointer.
        /// # Safety
        /// `ptr` must be a valid `cudaMalloc` allocation on `dev_id` of at least `bytes` bytes,
        /// not aliased by any other owner that will free it.
        pub unsafe fn from_raw(dev_id: i32, ptr: *mut c_void, bytes: usize) -> Result<Self, String> {
            if ptr.is_null() || bytes == 0 {
                return Err("QDevBuf::from_raw null or zero bytes".to_string());
            }
            Ok(Self { dev_id, ptr, bytes })
        }

        #[inline]
        pub fn dev_id(&self) -> i32 { self.dev_id }
        #[inline]
        pub fn as_ptr(&self) -> *const c_void { self.ptr as *const c_void }
        #[inline]
        pub fn as_mut_ptr(&self) -> *mut c_void { self.ptr }
        #[inline]
        pub fn bytes(&self) -> usize { self.bytes }
    }

    impl Drop for QDevBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = v100_sm70_set_device(self.dev_id);
                    let _ = v100_sm70_free(self.ptr);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    enum LinearWeightInner {
        Fp16 {
            w: QDevBuf,
            n: i32,
            k: i32,
        },
        W8A16 {
            w_i8: QDevBuf,
            w_sc: QDevBuf,
            n: i32,
            k: i32,
        },
        Int4Affine {
            qw: QDevBuf,
            wmeta: QDevBuf,
            n: i32,
            k: i32,
            group_size: i32,
        },
        Fp8E4m3 {
            w_fp8: QDevBuf,
            scale_buf: Option<QDevBuf>,
            scale_scalar: f32,
            scale_mode: Fp8ScaleMode,
            blk_n: i32,
            blk_k: i32,
            n: i32,
            k: i32,
        },
        Nvfp4E2m1 {
            w_u8: QDevBuf,
            s8_e4m3: QDevBuf,
            scale_2: f32,
            sf_swizzled: Option<QDevBuf>,
            n: i32,
            k: i32,
        },
    }

    /// Static-dispatch quantized linear weight with validated dimensions and buffer capacities.
    pub struct LinearWeight {
        inner: LinearWeightInner,
    }

    impl LinearWeight {
        /// Load FP16 host rows `[n, k]` into VRAM either as FP16 or on-the-fly per-row W8A16
        /// according to `policy.want_w8a16(role)`.
        pub fn from_f16_host(
            dev_id: i32,
            w_f16: &[u16],
            n: usize,
            k: usize,
            role: LayerRole,
            policy: &QuantPolicy,
            st: *mut c_void,
        ) -> Result<Self, String> {
            let (n_i32, k_i32, elems) = validate_dims(n, k)?;
            if w_f16.len() != elems {
                return Err(format!("LinearWeight shape mismatch: len={} != {}*{}", w_f16.len(), n, k));
            }
            if policy.want_w8a16(role) && (k & 7) == 0 {
                let (wi8, wsc) = quantize_f16_rows_to_w8a16(w_f16, n, k);
                let w_i8 = QDevBuf::from_i8(dev_id, &wi8, st)?;
                let w_sc = QDevBuf::from_u16(dev_id, &wsc, st)?;
                Ok(Self { inner: LinearWeightInner::W8A16 { w_i8, w_sc, n: n_i32, k: k_i32 } })
            } else {
                let w = QDevBuf::from_u16(dev_id, w_f16, st)?;
                Ok(Self { inner: LinearWeightInner::Fp16 { w, n: n_i32, k: k_i32 } })
            }
        }

        /// Construct a validated Int4Affine (`group_size` in `{32, 64, 128}`) weight from device buffers.
        pub fn from_int4_affine_parts(
            qw: QDevBuf,
            wmeta: QDevBuf,
            n: usize,
            k: usize,
            group_size: i32,
        ) -> Result<Self, String> {
            let (n_i32, k_i32, elems) = validate_dims(n, k)?;
            if !matches!(group_size, 32 | 64 | 128) || (k % (group_size as usize)) != 0 {
                return Err(format!("LinearWeight::Int4Affine invalid gs={} for k={}", group_size, k));
            }
            if qw.dev_id() != wmeta.dev_id() {
                return Err("LinearWeight::Int4Affine device mismatch between qw and wmeta".to_string());
            }
            let need_qw = elems / 2;
            let need_wm = n.checked_mul(k / (group_size as usize))
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| "LinearWeight::Int4Affine metadata size overflow".to_string())?;
            if qw.bytes() < need_qw || wmeta.bytes() < need_wm {
                return Err(format!(
                    "LinearWeight::Int4Affine buffer too small: qw={} (need {}), wmeta={} (need {})",
                    qw.bytes(), need_qw, wmeta.bytes(), need_wm
                ));
            }
            Ok(Self { inner: LinearWeightInner::Int4Affine { qw, wmeta, n: n_i32, k: k_i32, group_size } })
        }

        /// Construct a validated Tier-2 Fp8E4m3 weight (all 4 scale modes).
        pub fn from_fp8_parts(
            w_fp8: QDevBuf,
            scale_buf: Option<QDevBuf>,
            scale_scalar: f32,
            scale_mode: Fp8ScaleMode,
            blk_n: i32,
            blk_k: i32,
            n: usize,
            k: usize,
        ) -> Result<Self, String> {
            let (n_i32, k_i32) = validate_fp8_layout(
                w_fp8.bytes(), scale_buf.as_ref().map(|b| b.bytes()),
                scale_scalar, scale_mode, blk_n, blk_k, n, k,
            )?;
            Ok(Self { inner: LinearWeightInner::Fp8E4m3 { w_fp8, scale_buf, scale_scalar, scale_mode, blk_n, blk_k, n: n_i32, k: k_i32 } })
        }

        /// Construct a validated Tier-2 Nvfp4E2m1 weight (with optional SM121 128x4 swizzled SF buffer).
        pub fn from_nvfp4_parts(
            w_u8: QDevBuf,
            s8_e4m3: QDevBuf,
            scale_2: f32,
            sf_swizzled: Option<QDevBuf>,
            n: usize,
            k: usize,
        ) -> Result<Self, String> {
            let (n_i32, k_i32) = validate_nvfp4_layout(
                w_u8.bytes(), s8_e4m3.bytes(), scale_2,
                sf_swizzled.as_ref().map(|b| b.bytes()), n, k,
            )?;
            Ok(Self { inner: LinearWeightInner::Nvfp4E2m1 { w_u8, s8_e4m3, scale_2, sf_swizzled, n: n_i32, k: k_i32 } })
        }

        #[inline]
        pub fn shape(&self) -> (i32, i32) {
            match &self.inner {
                LinearWeightInner::Fp16 { n, k, .. }
                | LinearWeightInner::W8A16 { n, k, .. }
                | LinearWeightInner::Int4Affine { n, k, .. }
                | LinearWeightInner::Fp8E4m3 { n, k, .. }
                | LinearWeightInner::Nvfp4E2m1 { n, k, .. } => (*n, *k),
            }
        }

        #[inline]
        pub fn fp16_ptr(&self) -> Option<*const c_void> {
            match &self.inner {
                LinearWeightInner::Fp16 { w, .. } => Some(w.as_ptr()),
                _ => None,
            }
        }

        #[inline]
        pub fn kind(&self) -> QuantKind {
            match &self.inner {
                LinearWeightInner::Fp16 { .. } => QuantKind::Fp16,
                LinearWeightInner::W8A16 { .. } => QuantKind::W8A16,
                LinearWeightInner::Int4Affine { group_size, .. } => QuantKind::Int4Affine { group_size: *group_size },
                LinearWeightInner::Fp8E4m3 { scale_mode, .. } => QuantKind::Fp8E4m3(*scale_mode),
                LinearWeightInner::Nvfp4E2m1 { .. } => QuantKind::Nvfp4E2m1,
            }
        }

        #[inline]
        pub fn vram_bytes(&self) -> usize {
            match &self.inner {
                LinearWeightInner::Fp16 { w, .. } => w.bytes(),
                LinearWeightInner::W8A16 { w_i8, w_sc, .. } => w_i8.bytes() + w_sc.bytes(),
                LinearWeightInner::Int4Affine { qw, wmeta, .. } => qw.bytes() + wmeta.bytes(),
                LinearWeightInner::Fp8E4m3 { w_fp8, scale_buf, .. } => w_fp8.bytes() + scale_buf.as_ref().map(|b| b.bytes()).unwrap_or(0),
                LinearWeightInner::Nvfp4E2m1 { w_u8, s8_e4m3, sf_swizzled, .. } => w_u8.bytes() + s8_e4m3.bytes() + sf_swizzled.as_ref().map(|b| b.bytes()).unwrap_or(0),
            }
        }

        #[inline]
        pub fn fp16_equiv_bytes(&self) -> usize {
            let (n, k) = self.shape();
            (n as usize).saturating_mul(k as usize).saturating_mul(2)
        }

        /// Execute `Y[m, n_sub] = X[m, k] @ W[row_start..row_start+n_sub, k]^T` (FP16 output).
        ///
        /// # Safety
        /// - `x_f16` must point to at least `m * k` FP16 elements on this weight's CUDA device.
        /// - `y_f16` must point to at least `m * n_sub` writable FP16 elements on the same device,
        ///   non-overlapping with `x_f16`, weight buffers, and `ws_f16`.
        /// - `st` must be a valid CUDA stream on the same device; `self` and all buffers must remain
        ///   alive until stream completion (or all CUDA Graph replays finish).
        /// - For `Fp16` (`m > 4`) and workspace-backed large-`m` `Int4Affine`, warm cuBLAS before graph capture.
        #[inline]
        pub unsafe fn forward_f16_rows(
            &self,
            x_f16: *const c_void,
            y_f16: *mut c_void,
            m: i32,
            row_start: usize,
            n_sub: i32,
            ws_f16: *mut c_void,
            ws_bytes: usize,
            st: *mut c_void,
            ctx: &str,
        ) -> Result<(), String> {
            if m <= 0 || n_sub <= 0 {
                return Err(format!("LinearWeight invalid m={} n_sub={} ({})", m, n_sub, ctx));
            }
            match &self.inner {
                LinearWeightInner::Fp16 { w, n, k } => {
                    if row_start.checked_add(n_sub as usize).map_or(true, |e| e > (*n as usize)) {
                        return Err(format!("LinearWeight::Fp16 row OOB ({})", ctx));
                    }
                    let byte_off = row_start.checked_mul(*k as usize).and_then(|v| v.checked_mul(2))
                        .ok_or_else(|| format!("LinearWeight::Fp16 offset overflow ({})", ctx))?;
                    let wp = (w.as_ptr() as *const u8).add(byte_off) as *const c_void;
                    if m <= 4 {
                        ck(v100_sm70_ds41_f16_gemv_f16(x_f16, wp, y_f16, m, n_sub, *k, st), ctx)
                    } else {
                        ck(v100_sm70_ds41_f16_gemm_tc_f16(x_f16, wp, y_f16, m, n_sub, *k, st), ctx)
                    }
                }
                LinearWeightInner::W8A16 { w_i8, w_sc, n, k } => {
                    if row_start.checked_add(n_sub as usize).map_or(true, |e| e > (*n as usize)) {
                        return Err(format!("LinearWeight::W8A16 row OOB ({})", ctx));
                    }
                    let w_off = row_start.checked_mul(*k as usize)
                        .ok_or_else(|| format!("LinearWeight::W8A16 offset overflow ({})", ctx))?;
                    let wi = (w_i8.as_ptr() as *const i8).add(w_off);
                    let ws = (w_sc.as_ptr() as *const u8).add(row_start * 2) as *const c_void;
                    ck(v100_sm70_q_linear_w8a16_f16(x_f16, wi, ws, y_f16, m, n_sub, *k, st), ctx)
                }
                LinearWeightInner::Int4Affine { qw, wmeta, n, k, group_size } => {
                    if row_start.checked_add(n_sub as usize).map_or(true, |e| e > (*n as usize)) {
                        return Err(format!("LinearWeight::Int4Affine row OOB ({})", ctx));
                    }
                    let qp = (qw.as_ptr() as *const u32).add(row_start * ((*k as usize) >> 3));
                    let mp = (wmeta.as_ptr() as *const u8).add(row_start * ((*k as usize) / (*group_size as usize)) * 4) as *const c_void;
                    ck(v100_sm70_q_linear_int4_affine_f16(x_f16, qp, mp, y_f16, ws_f16, ws_bytes, m, n_sub, *k, *group_size, st), ctx)
                }
                LinearWeightInner::Fp8E4m3 { w_fp8, scale_buf, scale_scalar, scale_mode, blk_n, blk_k, n, k } => {
                    if row_start.checked_add(n_sub as usize).map_or(true, |e| e > (*n as usize)) {
                        return Err(format!("LinearWeight::Fp8E4m3 row OOB ({})", ctx));
                    }
                    if row_start != 0 && matches!(scale_mode, Fp8ScaleMode::Block128x128F32 | Fp8ScaleMode::Block128x128E8m0) && (row_start % (*blk_n as usize)) != 0 {
                        return Err(format!("LinearWeight::Fp8E4m3 block row_start misaligned ({})", ctx));
                    }
                    let wp = (w_fp8.as_ptr() as *const u8).add(row_start * (*k as usize));
                    let sp = match (scale_buf, scale_mode) {
                        (Some(sb), Fp8ScaleMode::PerRowF32) => (sb.as_ptr() as *const f32).add(row_start) as *const c_void,
                        (Some(sb), Fp8ScaleMode::Block128x128F32) => {
                            let nk = ((*k as usize) + (*blk_k as usize) - 1) / (*blk_k as usize);
                            (sb.as_ptr() as *const f32).add((row_start / (*blk_n as usize)) * nk) as *const c_void
                        }
                        (Some(sb), Fp8ScaleMode::Block128x128E8m0) => {
                            let nk = ((*k as usize) + (*blk_k as usize) - 1) / (*blk_k as usize);
                            (sb.as_ptr() as *const u8).add((row_start / (*blk_n as usize)) * nk) as *const c_void
                        }
                        (Some(sb), Fp8ScaleMode::PerTensorF32) => sb.as_ptr(),
                        (None, _) => std::ptr::null(),
                    };
                    ck(v100_sm70_q_linear_fp8_f16(
                        x_f16, wp, sp, *scale_scalar, *scale_mode as i32, *blk_n, *blk_k,
                        y_f16, ws_f16, ws_bytes, m, n_sub, *k, st,
                    ), ctx)
                }
                LinearWeightInner::Nvfp4E2m1 { w_u8, s8_e4m3, scale_2, sf_swizzled, n, k } => {
                    if row_start.checked_add(n_sub as usize).map_or(true, |e| e > (*n as usize)) {
                        return Err(format!("LinearWeight::Nvfp4E2m1 row OOB ({})", ctx));
                    }
                    let wp = (w_u8.as_ptr() as *const u8).add(row_start * ((*k as usize) >> 1));
                    let sp = (s8_e4m3.as_ptr() as *const u8).add(row_start * ((*k as usize) >> 4));
                    let swz = if row_start == 0 {
                        sf_swizzled.as_ref().map(|b| b.as_ptr() as *const u8).unwrap_or(std::ptr::null())
                    } else {
                        std::ptr::null()
                    };
                    ck(v100_sm70_q_linear_nvfp4_f16(
                        x_f16, wp, sp, *scale_2, swz, y_f16, ws_f16, ws_bytes, m, n_sub, *k, st,
                    ), ctx)
                }
            }
        }

        /// Execute full `Y[m, n] = X[m, k] @ W^T` (FP16 output). See `forward_f16_rows` for safety contract.
        #[inline]
        pub unsafe fn forward_f16(
            &self,
            x_f16: *const c_void,
            y_f16: *mut c_void,
            m: i32,
            st: *mut c_void,
            ctx: &str,
        ) -> Result<(), String> {
            let (n, _) = self.shape();
            self.forward_f16_rows(x_f16, y_f16, m, 0, n, std::ptr::null_mut(), 0, st, ctx)
        }

        /// Execute `Y_f32[m, n] = softcap(out_scale * (X[m, k] @ W^T))` (FP32 output).
        ///
        /// # Safety
        /// Same device, non-overlap, stream, and lifetime preconditions as `forward_f16_rows`,
        /// with `y_f32` pointing to at least `m * n` writable 4-byte-aligned `f32` elements.
        #[inline]
        pub unsafe fn forward_f32(
            &self,
            x_f16: *const c_void,
            y_f32: *mut f32,
            m: i32,
            out_scale: f32,
            softcap: f32,
            st: *mut c_void,
            ctx: &str,
        ) -> Result<(), String> {
            if m <= 0 {
                return Err(format!("LinearWeight::forward_f32 invalid m={} ({})", m, ctx));
            }
            match &self.inner {
                LinearWeightInner::Fp16 { w, n, k } => {
                    if softcap > 0.0f32 || (m > 4 && out_scale != 1.0f32) {
                        return Err(format!(
                            "LinearWeight::Fp16::forward_f32 unsupported epilogue (m={}, scale={}, softcap={}) ({})",
                            m, out_scale, softcap, ctx
                        ));
                    }
                    if m <= 4 {
                        ck(v100_sm70_ds41_f16_gemv_f32out(x_f16, w.as_ptr(), y_f32, m, *n, *k, out_scale, st), ctx)
                    } else {
                        ck(v100_sm70_ds41_f16_gemm_tc_f32out(x_f16, w.as_ptr(), y_f32, m, *n, *k, st), ctx)
                    }
                }
                LinearWeightInner::W8A16 { w_i8, w_sc, n, k } => {
                    ck(v100_sm70_q_linear_w8a16_f32(
                        x_f16, w_i8.as_ptr() as *const i8, w_sc.as_ptr(), y_f32, m, *n, *k, out_scale, softcap, st,
                    ), ctx)
                }
                LinearWeightInner::Int4Affine { qw, wmeta, n, k, group_size } => {
                    ck(v100_sm70_q_linear_int4_affine_f32(
                        x_f16, qw.as_ptr() as *const u32, wmeta.as_ptr(), y_f32,
                        std::ptr::null_mut(), 0, m, *n, *k, *group_size, out_scale, softcap, st,
                    ), ctx)
                }
                LinearWeightInner::Fp8E4m3 { w_fp8, scale_buf, scale_scalar, scale_mode, blk_n, blk_k, n, k } => {
                    let sp = scale_buf.as_ref().map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
                    ck(v100_sm70_q_linear_fp8_f32(
                        x_f16, w_fp8.as_ptr() as *const u8, sp, *scale_scalar, *scale_mode as i32, *blk_n, *blk_k,
                        y_f32, std::ptr::null_mut(), 0, m, *n, *k, out_scale, softcap, st,
                    ), ctx)
                }
                LinearWeightInner::Nvfp4E2m1 { w_u8, s8_e4m3, scale_2, sf_swizzled, n, k } => {
                    let swz = sf_swizzled.as_ref().map(|b| b.as_ptr() as *const u8).unwrap_or(std::ptr::null());
                    ck(v100_sm70_q_linear_nvfp4_f32(
                        x_f16, w_u8.as_ptr() as *const u8, s8_e4m3.as_ptr() as *const u8, *scale_2, swz,
                        y_f32, std::ptr::null_mut(), 0, m, *n, *k, out_scale, softcap, st,
                    ), ctx)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quant_policy_26_of_27_protection() {
        let def = QuantPolicy::default();
        assert!(!def.want_w8a16(LayerRole::AttentionQkv));
        assert!(!def.want_w8a16(LayerRole::LmHead));

        let p = QuantPolicy::nemochonk_w8a16();
        assert!(p.want_w8a16(LayerRole::AttentionQkv));
        assert!(p.want_w8a16(LayerRole::AttentionOut));
        assert!(p.want_w8a16(LayerRole::MlpGateUp));
        assert!(p.want_w8a16(LayerRole::MlpDown));
        assert!(p.want_w8a16(LayerRole::SharedExpert));
        assert!(p.want_w8a16(LayerRole::LmHead));
        // Protected roles MUST remain FP16
        assert!(!p.want_w8a16(LayerRole::RouterGate));
        assert!(!p.want_w8a16(LayerRole::MtpLinear));
        assert!(!p.want_w8a16(LayerRole::VisionProj));
    }

    #[test]
    fn test_w8a16_quantize_sqnr_and_zero_row() {
        let (n, k) = (16usize, 256usize);
        let mut w_f16 = vec![0u16; n * k];
        let mut s = 0x1234_5678u32;
        for r in 0..n {
            if r == 3 {
                continue; // all-zero row
            }
            for c in 0..k {
                s ^= s << 13; s ^= s >> 17; s ^= s << 5;
                let u = ((s & 0xFFFF) as f32 / 32768.0f32 - 1.0f32) * 0.08f32;
                w_f16[r * k + c] = f32_to_f16_rne(u);
            }
        }
        let (wi8, wsc) = quantize_f16_rows_to_w8a16(&w_f16, n, k);
        assert_eq!(wsc[3], 0);
        assert!(wi8[3 * k..4 * k].iter().all(|&v| v == 0));
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for r in 0..n {
            let sc = f16_to_f32(wsc[r]) as f64;
            for c in 0..k {
                let orig = f16_to_f32(w_f16[r * k + c]) as f64;
                let rec = (wi8[r * k + c] as f64) * sc;
                sig += orig * orig;
                let d = orig - rec;
                err += d * d;
            }
        }
        let sqnr = 10.0 * (sig / err).log10();
        assert!(sqnr > 40.0, "W8A16 SQNR too low: {:.2} dB", sqnr);
    }

    #[test]
    fn test_tier2_codecs_fp8_fp4_swizzle_and_detect() {
        // 1. FP8 E4M3 LUT: 0x7F and 0xFF are NaN, 0x7E is +448.0, 0xFE is -448.0, 0x01 is 2^-9
        assert!(codecs::fp8_e4m3_to_f32(0x7F).is_nan());
        assert!(codecs::fp8_e4m3_to_f32(0xFF).is_nan());
        assert_eq!(codecs::fp8_e4m3_to_f32(0x7E), 448.0);
        assert_eq!(codecs::fp8_e4m3_to_f32(0xFE), -448.0);
        assert_eq!(codecs::fp8_e4m3_to_f32(0x01), 1.0 / 512.0);
        // Round-trip all 254 finite E4M3 codes
        for b in 0u16..=255 {
            let bu = b as u8;
            if (bu & 0x7F) == 0x7F { continue; }
            let f = codecs::fp8_e4m3_to_f32(bu);
            assert_eq!(codecs::f32_to_fp8_e4m3_rne(f), bu, "roundtrip failed for 0x{:02X}", bu);
        }
        assert_eq!(codecs::f32_to_fp8_e4m3_rne(f32::NAN), 0x7F);
        assert_eq!(codecs::f32_to_fp8_e4m3_rne(1000.0), 0x7E);
        // 2. FP4 E2M1 RNE midpoints + NaN -> 0
        assert_eq!(codecs::f32_to_fp4_e2m1_rne(f32::NAN), 0);
        assert_eq!(codecs::f32_to_fp4_e2m1_rne(0.25), 0); // tie to even 0.0
        assert_eq!(codecs::f32_to_fp4_e2m1_rne(0.75), 2); // tie to even 1.0
        assert_eq!(codecs::f32_to_fp4_e2m1_rne(1.25), 2); // tie to even 1.0
        assert_eq!(codecs::f32_to_fp4_e2m1_rne(1.75), 4); // tie to even 2.0
        assert_eq!(codecs::f32_to_fp4_e2m1_rne(2.50), 4); // tie to even 2.0
        assert_eq!(codecs::f32_to_fp4_e2m1_rne(3.50), 6); // tie to even 4.0
        assert_eq!(codecs::f32_to_fp4_e2m1_rne(5.00), 6); // tie to even 4.0
        // 3. 128x4 NVFP4 SF swizzle bijection
        let (rows, kg) = (192usize, 12usize);
        let src: Vec<u8> = (0..(rows * kg)).map(|i| ((i * 37 + 11) % 251) as u8).collect();
        let swz = codecs::swizzle_nvfp4_sf_128x4(&src, rows, kg);
        let rec = codecs::unswizzle_nvfp4_sf_128x4(&swz, rows, kg);
        assert_eq!(src, rec);
        // 4. 6/6 checkpoint family auto-detection
        let pol = QuantPolicy::default();
        assert_eq!(detect_quant_kind_from_meta("l.0", &[("l.0.blocks", "U8", &[4, 4]), ("l.0.scales", "U8", &[4, 1])], LayerRole::MlpGateUp, &pol), QuantKind::Mxfp4E8m0);
        assert_eq!(detect_quant_kind_from_meta("l.0", &[("l.0.weight_packed", "U32", &[4, 16]), ("l.0.weight_offset", "F16", &[4, 1])], LayerRole::MlpGateUp, &pol), QuantKind::Int4Affine { group_size: 128 });
        assert_eq!(detect_quant_kind_from_meta("l.0", &[("l.0.weight_packed", "U32", &[4, 4]), ("l.0.weight_offset", "F16", &[4, 1])], LayerRole::MlpGateUp, &pol), QuantKind::Int4Affine { group_size: 32 });
        assert_eq!(detect_quant_kind_from_meta("l.0", &[("l.0.qweight", "I32", &[16, 4]), ("l.0.scales", "F16", &[2, 4])], LayerRole::MlpGateUp, &pol), QuantKind::Int4Affine { group_size: 64 });
        assert_eq!(detect_quant_kind_from_meta("l.0", &[("l.0.weight", "U8", &[4, 4]), ("l.0.weight_scale", "F8_E4M3", &[4, 1]), ("l.0.weight_scale_2", "F32", &[1])], LayerRole::MlpGateUp, &pol), QuantKind::Nvfp4E2m1);
        assert_eq!(detect_quant_kind_from_meta("l.0", &[("l.0.weight", "F8_E4M3", &[128, 128]), ("l.0.weight_scale_inv", "F32", &[1, 1])], LayerRole::MlpGateUp, &pol), QuantKind::Fp8E4m3(Fp8ScaleMode::Block128x128F32));
        assert_eq!(detect_quant_kind_from_meta("l.0", &[("l.0.weight", "F8_E4M3", &[128, 128]), ("l.0.weight_scale", "F32", &[1])], LayerRole::MlpGateUp, &pol), QuantKind::Fp8E4m3(Fp8ScaleMode::PerTensorF32));
        assert_eq!(detect_quant_kind_from_meta("l.0", &[("l.0.weight", "BF16", &[128, 128])], LayerRole::MlpGateUp, &pol), QuantKind::Fp16);
        // 5. P1-4 strict FP8 & NVFP4 layout validation
        assert!(validate_fp8_layout(256, Some(4), 1.0, Fp8ScaleMode::Block128x128F32, 0, 128, 16, 16).is_err());
        assert!(validate_fp8_layout(256, Some(4), 1.0, Fp8ScaleMode::Block128x128F32, 128, 0, 16, 16).is_err());
        assert!(validate_fp8_layout(256, Some(4), 1.0, Fp8ScaleMode::PerRowF32, 0, 0, 2, 128).is_err());
        assert!(validate_fp8_layout(256, Some(8), 1.0, Fp8ScaleMode::PerRowF32, 0, 0, 2, 128).is_ok());
        assert!(validate_fp8_layout(256, None, f32::NAN, Fp8ScaleMode::PerTensorF32, 0, 0, 16, 16).is_err());
        assert!(validate_nvfp4_layout(128 * 64 / 2, 128 * 64 / 16, 1.0, Some(511), 128, 64).is_err());
        assert!(validate_nvfp4_layout(128 * 64 / 2, 128 * 64 / 16, 1.0, Some(512), 128, 64).is_ok());
        assert!(validate_nvfp4_layout(128 * 64 / 2, 128 * 64 / 16, f32::INFINITY, None, 128, 64).is_err());
    }
}


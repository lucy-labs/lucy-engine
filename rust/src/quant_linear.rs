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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantKind {
    Fp16,
    W8A16,
    Int4Affine { group_size: i32 },
    Mxfp4E8m0,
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
            q = 0;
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

        #[inline]
        pub fn shape(&self) -> (i32, i32) {
            match &self.inner {
                LinearWeightInner::Fp16 { n, k, .. }
                | LinearWeightInner::W8A16 { n, k, .. }
                | LinearWeightInner::Int4Affine { n, k, .. } => (*n, *k),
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
            }
        }

        #[inline]
        pub fn vram_bytes(&self) -> usize {
            match &self.inner {
                LinearWeightInner::Fp16 { w, .. } => w.bytes(),
                LinearWeightInner::W8A16 { w_i8, w_sc, .. } => w_i8.bytes() + w_sc.bytes(),
                LinearWeightInner::Int4Affine { qw, wmeta, .. } => qw.bytes() + wmeta.bytes(),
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
}

//! Stage 2 CPU SIMD cold-expert execution engine for MoE offload.
//!
//! Pure Rust stdlib + `std::arch::x86_64` (zero external crates). Executes
//! cache-miss (cold) FITQ T5 (`5.125 bpw`, `82B/128-elem`) experts directly
//! from pinned host DDR5 RAM in parallel with GPU hot-expert execution:
//! - Runtime CPUID multi-tier dispatch:
//!   1. `AVX-512 VNNI` (`vpdpbusd zmm`, 2 blocks / 256 weights per step)
//!   2. `AVX-512 BW` (`vpmaddwd zmm`, zero-saturation 2-block path for Skylake-SP)
//!   3. `AVX2 + AVX-VNNI` (`vpdpbusd ymm`, bit-exact to GPU `dp4a.u32.s32`)
//!   4. `Plain AVX2` (`vpmaddwd ymm`, zero-saturation exact fallback)
//!   5. `Scalar` (portable fallback for ARM64 / non-x86)
//! - Bit-exact CPU FWHT-128 + INT8 activation quantizer matching
//!   `sm70_fitq_fwht128_q8_rows_kernel` (`max_q_diff == 0`).
//! - Persistent lock-free spin-pool with atomic tile work-stealing and
//!   hybrid-idle Condvar parking (0% idle CPU, <1 us active wake).

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

pub const FITQ_BLK_BYTES: usize = 82;
pub const FITQ_CENTRE: f32 = 114.5;
pub const FITQ_INV_SQRT128: f32 = 0.08838834764831844;

const SIGN128: [u32; 4] = [0xD4B26E19, 0x71E8A34D, 0x2B95C6E4, 0x8F4359B2];
const K0_ARR: [u32; 4] = [0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423];
const K1_ARR: [u32; 4] = [0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37];

const MAX_SUB_M: usize = 16;
const MAX_TOP_K: usize = 8;
const MAX_PAIRS: usize = MAX_SUB_M * MAX_TOP_K;
const MAX_COLD_EXPERTS: usize = MAX_PAIRS;
const MAX_H: usize = 4096;
const MAX_I: usize = 2048;
const MAX_NB_H: usize = MAX_H / 128;
const MAX_NB_I: usize = MAX_I / 128;
const GU_TILE_ROWS: usize = 16;
const DN_TILE_ROWS: usize = 32;
const SPIN_BEFORE_PARK: usize = 40_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuSimdTier {
    Avx512Vnni,
    Avx512Bw,
    Avx2Vnni,
    Avx2Plain,
    Scalar,
}

impl CpuSimdTier {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("avx512vnni")
                && std::is_x86_feature_detected!("f16c")
            {
                return Self::Avx512Vnni;
            }
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("f16c")
            {
                return Self::Avx512Bw;
            }
            if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
                && std::is_x86_feature_detected!("avxvnni")
            {
                return Self::Avx2Vnni;
            }
            if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
            {
                return Self::Avx2Plain;
            }
        }
        Self::Scalar
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Avx512Vnni => "avx512-vnni",
            Self::Avx512Bw => "avx512-bw",
            Self::Avx2Vnni => "avx2-vnni",
            Self::Avx2Plain => "avx2",
            Self::Scalar => "scalar",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuColdMode {
    Auto,
    On,
    Off,
}

impl CpuColdMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(Self::Auto),
            "1" | "on" | "true" | "yes" => Ok(Self::On),
            "0" | "off" | "false" | "no" => Ok(Self::Off),
            other => Err(format!(
                "invalid LUCY_CPU_COLD_MOE '{}' (expected: auto, on/1, off/0)",
                other
            )),
        }
    }

    pub fn from_env() -> Self {
        match std::env::var("LUCY_CPU_COLD_MOE") {
            Ok(v) => Self::parse(&v).unwrap_or(Self::Auto),
            Err(_) => Self::Auto,
        }
    }

    pub fn is_enabled(&self, vram_gb: Option<f64>, offload_moe_layers: usize) -> bool {
        if offload_moe_layers == 0 {
            return false;
        }
        match self {
            Self::On => true,
            Self::Off => false,
            Self::Auto => vram_gb.map(|v| v <= 16.5).unwrap_or(false),
        }
    }
}

/// Resolves optimal CPU worker thread count for cold-expert DDR5 execution.
///
/// On hybrid P+E CPUs (e.g. Arrow Lake 8P+16E), avoids saturating spin barriers
/// with all 24 threads; caps to `p_cores + 4` (max 12) where DDR5 peaks.
/// On dual-socket server CPUs, caps to `<= 16` to minimize cross-NUMA traffic.
pub fn resolve_cpu_moe_threads() -> usize {
    if let Ok(v) = std::env::var("LUCY_CPU_MOE_THREADS") {
        let t = v.trim();
        if !t.is_empty() && !t.eq_ignore_ascii_case("auto") {
            if let Ok(n) = t.parse::<usize>() {
                return n.clamp(1, 64);
            }
        }
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    #[cfg(target_os = "linux")]
    {
        if let Some(p_cores) = detect_linux_p_core_count(avail) {
            if p_cores < avail {
                return (p_cores + 4).min(12).min(avail).max(1);
            }
        }
    }
    if avail >= 32 {
        16
    } else if avail >= 16 {
        12
    } else {
        avail.clamp(1, 12)
    }
}

#[cfg(target_os = "linux")]
fn detect_linux_p_core_count(avail: usize) -> Option<usize> {
    let mut freqs = Vec::with_capacity(avail);
    for cpu in 0..avail {
        let p = format!("/sys/devices/system/cpu/cpu{}/cpufreq/cpuinfo_max_freq", cpu);
        let Ok(s) = std::fs::read_to_string(p) else {
            return None;
        };
        let Ok(f) = s.trim().parse::<u64>() else {
            return None;
        };
        freqs.push(f);
    }
    let max_f = *freqs.iter().max()?;
    let min_f = *freqs.iter().min()?;
    if max_f > min_f + (min_f / 10) {
        let thresh = max_f - (max_f / 20);
        Some(freqs.iter().filter(|&&f| f >= thresh).count())
    } else {
        None
    }
}

pub fn resolve_cpu_min_cold(vram_gb: Option<f64>) -> usize {
    if let Ok(v) = std::env::var("LUCY_CPU_MOE_MIN_COLD") {
        let t = v.trim();
        if !t.is_empty() && !t.eq_ignore_ascii_case("auto") {
            if let Ok(n) = t.parse::<usize>() {
                return n.max(1);
            }
        }
    }
    if vram_gb.map(|v| v <= 12.5).unwrap_or(true) {
        1
    } else {
        2
    }
}

pub fn resolve_cpu_promote_hits() -> u8 {
    std::env::var("LUCY_CPU_PROMOTE_HITS")
        .ok()
        .and_then(|v| v.trim().parse::<u8>().ok())
        .unwrap_or(2)
}

/// Pre-transposed 128-element FWHT+INT8 activation block for direct 256-bit SIMD loads.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct FitqAct128T {
    pub scale: f32,
    pub sum_a: f32,
    pub _pad: [f32; 6],
    /// `[st=0..3][sub=0..7]` — each `qs_t[st]` is 32 contiguous bytes ready for `vpdpbusd`.
    pub qs_t: [[u32; 8]; 4],
}

impl Default for FitqAct128T {
    fn default() -> Self {
        Self {
            scale: 0.0,
            sum_a: 0.0,
            _pad: [0.0; 6],
            qs_t: [[0; 8]; 4],
        }
    }
}

/// Exact IEEE-754 binary16 -> binary32 conversion (scalar portable reference).
#[inline(always)]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline(always)]
fn load_u16_le(p: *const u8) -> u16 {
    unsafe { u16::from_le_bytes([*p, *p.add(1)]) }
}

#[inline(always)]
fn load_u32_le(p: *const u8) -> u32 {
    unsafe { u32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)]) }
}

#[inline(always)]
fn silu_f32(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[inline(always)]
fn byte_perm_cuda(lo: u32, hi: u32, s0: usize, s1: usize, s2: usize, s3: usize) -> u32 {
    let lb = lo.to_le_bytes();
    let hb = hi.to_le_bytes();
    let b = [lb[0], lb[1], lb[2], lb[3], hb[0], hb[1], hb[2], hb[3]];
    u32::from_le_bytes([b[s0], b[s1], b[s2], b[s3]])
}

/// Bit-exact scalar FWHT-128 + INT8 activation quantizer matching GPU
/// `fitq_fwht128_sign_in_reg` + `fitq_quant_warp_to_blk`.
pub fn fwht128_q8_scalar_t(x: &[f32; 128], dst: &mut FitqAct128T) {
    let mut v = [0.0f32; 128];
    for i in 0..128 {
        let mut val = x[i];
        if ((SIGN128[i >> 5] >> (i & 31)) & 1) != 0 {
            val = -val;
        }
        v[i] = val;
    }
    let mut stride = 1usize;
    while stride <= 64 {
        let mut i = 0usize;
        while i < 128 {
            for j in 0..stride {
                let a = v[i + j];
                let b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
            i += stride * 2;
        }
        stride <<= 1;
    }
    let mut mx = 0.0f32;
    for val in &mut v {
        *val *= FITQ_INV_SQRT128;
        let av = val.abs();
        if av > mx {
            mx = av;
        }
    }
    let sc = if mx > 1e-8f32 { mx / 127.0f32 } else { 0.0f32 };
    let inv = if mx > 1e-8f32 { 127.0f32 / mx } else { 0.0f32 };
    let mut qs = [0u8; 128];
    let mut sa = 0i32;
    for i in 0..128 {
        let q = (v[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
        qs[i] = (q as i8) as u8;
        sa += q;
    }
    for sub in 0..8 {
        for st in 0..4 {
            let off = sub * 16 + st * 4;
            dst.qs_t[st][sub] = u32::from_le_bytes([qs[off], qs[off + 1], qs[off + 2], qs[off + 3]]);
        }
    }
    dst.scale = sc;
    dst.sum_a = sa as f32;
}

/// Bit-exact scalar FITQ T5 dot-product reference matching GPU `qwen4_moe_fitq_t5.cuh`.
pub unsafe fn dot_row_scalar_batch(
    wrow: *const u8,
    acts: &[*const FitqAct128T],
    nb: usize,
    out: &mut [f32],
) {
    let cnt = acts.len();
    for v in &mut out[..cnt] {
        *v = 0.0;
    }
    for b in 0..nb {
        let blk = wrow.add(b * FITQ_BLK_BYTES);
        let sc = f16_bits_to_f32(load_u16_le(blk));
        let mut w = [0u32; 8];
        for i in 0..8 {
            w[i] = load_u32_le(blk.add(2 + i * 4));
        }
        let mut f = [0u32; 12];
        for i in 0..12 {
            f[i] = load_u32_le(blk.add(34 + i * 4));
        }
        let mut qs = [[0u32; 8]; 4];
        for sub in 0..8 {
            let w_prev = w[(sub + 7) & 7];
            let w_cur = w[sub];
            let wf0 = 3 * (sub >> 1);
            let f0 = f[wf0];
            let f1 = f[wf0 + 1];
            let fv = if (sub & 1) == 0 {
                [
                    f0 & 0x07070707,
                    (f0 >> 3) & 0x07070707,
                    f1 & 0x07070707,
                    (f1 >> 3) & 0x07070707,
                ]
            } else {
                let f2 = f[wf0 + 2];
                [
                    f2 & 0x07070707,
                    (f2 >> 3) & 0x07070707,
                    ((f0 >> 6) & 0x03030303) | ((f1 >> 4) & 0x04040404),
                    ((f1 >> 7) & 0x01010101) | ((f2 >> 5) & 0x06060606),
                ]
            };
            let xs = [
                byte_perm_cuda(w_cur, w_prev, 3, 4, 5, 6),
                byte_perm_cuda(w_cur, w_prev, 2, 3, 4, 5),
                byte_perm_cuda(w_cur, w_prev, 1, 2, 3, 4),
                w_cur,
            ];
            for st in 0..4 {
                let a = xs[st].wrapping_mul(K0_ARR[st]);
                let bv = xs[st].wrapping_mul(K1_ARR[st]);
                let cv = a
                    .wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F0F0F))
                    .wrapping_add(bv & 0x0F0F0F0F);
                qs[st][sub] = (cv << 2).wrapping_add(7u32.wrapping_mul(fv[st]));
            }
        }
        for c in 0..cnt {
            let act = &*acts[c].add(b);
            let mut s = 0i32;
            for st in 0..4 {
                for sub in 0..8 {
                    let qw = qs[st][sub];
                    let xv = act.qs_t[st][sub];
                    for k in 0..4 {
                        let wu = ((qw >> (k * 8)) & 0xFF) as i32;
                        let xa = (((xv >> (k * 8)) & 0xFF) as u8 as i8) as i32;
                        s += wu * xa;
                    }
                }
            }
            out[c] += ((s as f32) - FITQ_CENTRE * act.sum_a) * (sc * act.scale);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_kernels {
    use super::*;
    use std::arch::x86_64::*;

    #[repr(align(32))]
    struct SignXorTable([u32; 128]);

    const fn build_sign_xor_table() -> SignXorTable {
        let mut arr = [0u32; 128];
        let mut i = 0usize;
        while i < 128 {
            if ((SIGN128[i >> 5] >> (i & 31)) & 1) != 0 {
                arr[i] = 0x8000_0000;
            }
            i += 1;
        }
        SignXorTable(arr)
    }

    static SIGN128_XOR: SignXorTable = build_sign_xor_table();

    #[inline(always)]
    unsafe fn f16_to_f32_f16c(h: u16) -> f32 {
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
    }

    #[inline(always)]
    unsafe fn hsum_epi32_avx2(v: __m256i) -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0x4E>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0xB1>(s));
        _mm_cvtsi128_si32(s)
    }

    #[target_feature(enable = "avx2", enable = "f16c")]
    pub unsafe fn fwht128_q8_avx2_f32_t(x: *const f32, dst: &mut FitqAct128T) {
        let neg_odd = _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
        let neg_hi2 = _mm256_setr_ps(0.0, 0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0);
        let neg_hi4 = _mm256_setr_ps(0.0, 0.0, 0.0, 0.0, -0.0, -0.0, -0.0, -0.0);
        let inv_sq = _mm256_set1_ps(FITQ_INV_SQRT128);
        let signbit = _mm256_set1_ps(-0.0);
        let mut v = [_mm256_setzero_ps(); 16];
        for i in 0..16 {
            let sm = _mm256_load_ps(SIGN128_XOR.0.as_ptr().add(i * 8).cast());
            let mut a = _mm256_xor_ps(_mm256_loadu_ps(x.add(i * 8)), sm);
            a = _mm256_add_ps(_mm256_shuffle_ps::<0xB1>(a, a), _mm256_xor_ps(a, neg_odd));
            a = _mm256_add_ps(_mm256_shuffle_ps::<0x4E>(a, a), _mm256_xor_ps(a, neg_hi2));
            a = _mm256_add_ps(
                _mm256_permute2f128_ps::<0x01>(a, a),
                _mm256_xor_ps(a, neg_hi4),
            );
            v[i] = a;
        }
        fwht128_finish_avx2(v, inv_sq, signbit, dst);
    }

    #[target_feature(enable = "avx2", enable = "f16c")]
    pub unsafe fn fwht128_q8_avx2_f16_t(x_f16: *const u16, dst: &mut FitqAct128T) {
        let neg_odd = _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
        let neg_hi2 = _mm256_setr_ps(0.0, 0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0);
        let neg_hi4 = _mm256_setr_ps(0.0, 0.0, 0.0, 0.0, -0.0, -0.0, -0.0, -0.0);
        let inv_sq = _mm256_set1_ps(FITQ_INV_SQRT128);
        let signbit = _mm256_set1_ps(-0.0);
        let mut v = [_mm256_setzero_ps(); 16];
        for i in 0..16 {
            let h8 = _mm_loadu_si128(x_f16.add(i * 8).cast());
            let f8 = _mm256_cvtph_ps(h8);
            let sm = _mm256_load_ps(SIGN128_XOR.0.as_ptr().add(i * 8).cast());
            let mut a = _mm256_xor_ps(f8, sm);
            a = _mm256_add_ps(_mm256_shuffle_ps::<0xB1>(a, a), _mm256_xor_ps(a, neg_odd));
            a = _mm256_add_ps(_mm256_shuffle_ps::<0x4E>(a, a), _mm256_xor_ps(a, neg_hi2));
            a = _mm256_add_ps(
                _mm256_permute2f128_ps::<0x01>(a, a),
                _mm256_xor_ps(a, neg_hi4),
            );
            v[i] = a;
        }
        fwht128_finish_avx2(v, inv_sq, signbit, dst);
    }

    #[inline(always)]
    unsafe fn fwht128_finish_avx2(
        mut v: [__m256; 16],
        inv_sq: __m256,
        signbit: __m256,
        dst: &mut FitqAct128T,
    ) {
        let mut step = 1usize;
        while step <= 8 {
            let mut i = 0usize;
            while i < 16 {
                for j in 0..step {
                    let a = v[i + j];
                    let b = v[i + j + step];
                    v[i + j] = _mm256_add_ps(a, b);
                    v[i + j + step] = _mm256_sub_ps(a, b);
                }
                i += step * 2;
            }
            step <<= 1;
        }
        let mut vmax = _mm256_setzero_ps();
        for i in 0..16 {
            v[i] = _mm256_mul_ps(v[i], inv_sq);
            vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(signbit, v[i]));
        }
        let m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps::<1>(vmax));
        let m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let m4 = _mm_max_ss(m4, _mm_shuffle_ps::<1>(m4, m4));
        let mx = _mm_cvtss_f32(m4);
        let sc = if mx > 1e-8f32 { mx / 127.0f32 } else { 0.0f32 };
        let inv = if mx > 1e-8f32 { 127.0f32 / mx } else { 0.0f32 };
        let vinv = _mm256_set1_ps(inv);
        let vmin = _mm256_set1_epi32(-127);
        let vmaxi = _mm256_set1_epi32(127);
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let mut vsum = _mm256_setzero_si256();
        #[repr(align(32))]
        struct Tmp([u32; 32]);
        let mut tmp = Tmp([0u32; 32]);
        for i in (0..16).step_by(4) {
            let q0 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmaxi, _mm256_cvtps_epi32(_mm256_mul_ps(v[i], vinv))));
            let q1 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmaxi, _mm256_cvtps_epi32(_mm256_mul_ps(v[i + 1], vinv))));
            let q2 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmaxi, _mm256_cvtps_epi32(_mm256_mul_ps(v[i + 2], vinv))));
            let q3 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmaxi, _mm256_cvtps_epi32(_mm256_mul_ps(v[i + 3], vinv))));
            vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
            let p01 = _mm256_packs_epi32(q0, q1);
            let p23 = _mm256_packs_epi32(q2, q3);
            let b03 = _mm256_packs_epi16(p01, p23);
            let fix = _mm256_permutevar8x32_epi32(b03, perm);
            _mm256_store_si256(tmp.0.as_mut_ptr().add(i * 2).cast(), fix);
        }
        for sub in 0..8 {
            dst.qs_t[0][sub] = tmp.0[sub * 4];
            dst.qs_t[1][sub] = tmp.0[sub * 4 + 1];
            dst.qs_t[2][sub] = tmp.0[sub * 4 + 2];
            dst.qs_t[3][sub] = tmp.0[sub * 4 + 3];
        }
        dst.scale = sc;
        dst.sum_a = hsum_epi32_avx2(vsum) as f32;
    }

    #[inline(always)]
    unsafe fn decode_block_avx2(blk: *const u8) -> [__m256i; 4] {
        let rot_prev = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
        let m0f = _mm256_set1_epi32(0x0F0F_0F0Fu32 as i32);
        let m07 = _mm256_set1_epi32(0x0707_0707u32 as i32);
        let m03 = _mm256_set1_epi32(0x0303_0303u32 as i32);
        let m04 = _mm256_set1_epi32(0x0404_0404u32 as i32);
        let m01 = _mm256_set1_epi32(0x0101_0101u32 as i32);
        let m06 = _mm256_set1_epi32(0x0606_0606u32 as i32);
        let w_cur = _mm256_loadu_si256(blk.add(2).cast());
        let w_prev = _mm256_permutevar8x32_epi32(w_cur, rot_prev);
        let xs = [
            _mm256_or_si256(_mm256_srli_epi32::<24>(w_cur), _mm256_slli_epi32::<8>(w_prev)),
            _mm256_or_si256(_mm256_srli_epi32::<16>(w_cur), _mm256_slli_epi32::<16>(w_prev)),
            _mm256_or_si256(_mm256_srli_epi32::<8>(w_cur), _mm256_slli_epi32::<24>(w_prev)),
            w_cur,
        ];
        let fp = blk.add(34);
        let f0 = load_u32_le(fp) as i32;
        let f1 = load_u32_le(fp.add(4)) as i32;
        let f2 = load_u32_le(fp.add(8)) as i32;
        let f3 = load_u32_le(fp.add(12)) as i32;
        let f4 = load_u32_le(fp.add(16)) as i32;
        let f5 = load_u32_le(fp.add(20)) as i32;
        let f6 = load_u32_le(fp.add(24)) as i32;
        let f7 = load_u32_le(fp.add(28)) as i32;
        let f8 = load_u32_le(fp.add(32)) as i32;
        let f9 = load_u32_le(fp.add(36)) as i32;
        let f10 = load_u32_le(fp.add(40)) as i32;
        let f11 = load_u32_le(fp.add(44)) as i32;
        let f0v = _mm256_setr_epi32(f0, f0, f3, f3, f6, f6, f9, f9);
        let f1v = _mm256_setr_epi32(f1, f1, f4, f4, f7, f7, f10, f10);
        let f2v = _mm256_setr_epi32(f2, f2, f5, f5, f8, f8, f11, f11);
        let fv = [
            _mm256_blend_epi32::<0xAA>(_mm256_and_si256(f0v, m07), _mm256_and_si256(f2v, m07)),
            _mm256_blend_epi32::<0xAA>(
                _mm256_and_si256(_mm256_srli_epi32::<3>(f0v), m07),
                _mm256_and_si256(_mm256_srli_epi32::<3>(f2v), m07),
            ),
            _mm256_blend_epi32::<0xAA>(
                _mm256_and_si256(f1v, m07),
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi32::<6>(f0v), m03),
                    _mm256_and_si256(_mm256_srli_epi32::<4>(f1v), m04),
                ),
            ),
            _mm256_blend_epi32::<0xAA>(
                _mm256_and_si256(_mm256_srli_epi32::<3>(f1v), m07),
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi32::<7>(f1v), m01),
                    _mm256_and_si256(_mm256_srli_epi32::<5>(f2v), m06),
                ),
            ),
        ];
        let mut q = [_mm256_setzero_si256(); 4];
        for st in 0..4 {
            let a = _mm256_mullo_epi32(xs[st], _mm256_set1_epi32(K0_ARR[st] as i32));
            let b = _mm256_mullo_epi32(xs[st], _mm256_set1_epi32(K1_ARR[st] as i32));
            let hi = _mm256_and_si256(_mm256_srli_epi32::<4>(a), m0f);
            let mul15 = _mm256_sub_epi32(_mm256_slli_epi32::<4>(hi), hi);
            let cv = _mm256_add_epi32(_mm256_sub_epi32(a, mul15), _mm256_and_si256(b, m0f));
            let mul7 = _mm256_sub_epi32(_mm256_slli_epi32::<3>(fv[st]), fv[st]);
            q[st] = _mm256_add_epi32(_mm256_slli_epi32::<2>(cv), mul7);
        }
        q
    }

    #[inline(always)]
    unsafe fn dpbusd_plain_avx2(mut acc: __m256i, wu8: __m256i, xs8: __m256i) -> __m256i {
        let zero = _mm256_setzero_si256();
        let sx = _mm256_cmpgt_epi8(zero, xs8);
        let w_lo = _mm256_unpacklo_epi8(wu8, zero);
        let w_hi = _mm256_unpackhi_epi8(wu8, zero);
        let x_lo = _mm256_unpacklo_epi8(xs8, sx);
        let x_hi = _mm256_unpackhi_epi8(xs8, sx);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w_lo, x_lo));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w_hi, x_hi));
        acc
    }

    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    pub unsafe fn dot_row_avx2_plain_batch(
        wrow: *const u8,
        acts: &[*const FitqAct128T],
        nb: usize,
        out: &mut [f32],
    ) {
        let cnt = acts.len();
        for v in &mut out[..cnt] {
            *v = 0.0;
        }
        for b in 0..nb {
            let blk = wrow.add(b * FITQ_BLK_BYTES);
            let sc = f16_to_f32_f16c(load_u16_le(blk));
            let q = decode_block_avx2(blk);
            for c in 0..cnt {
                let a = &*acts[c].add(b);
                let mut vsum = _mm256_setzero_si256();
                vsum = dpbusd_plain_avx2(vsum, q[0], _mm256_load_si256(a.qs_t[0].as_ptr().cast()));
                vsum = dpbusd_plain_avx2(vsum, q[1], _mm256_load_si256(a.qs_t[1].as_ptr().cast()));
                vsum = dpbusd_plain_avx2(vsum, q[2], _mm256_load_si256(a.qs_t[2].as_ptr().cast()));
                vsum = dpbusd_plain_avx2(vsum, q[3], _mm256_load_si256(a.qs_t[3].as_ptr().cast()));
                out[c] += (hsum_epi32_avx2(vsum) as f32 - FITQ_CENTRE * a.sum_a) * (sc * a.scale);
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c", enable = "avxvnni")]
    pub unsafe fn dot_row_avx2_vnni_batch(
        wrow: *const u8,
        acts: &[*const FitqAct128T],
        nb: usize,
        out: &mut [f32],
    ) {
        let cnt = acts.len();
        for v in &mut out[..cnt] {
            *v = 0.0;
        }
        for b in 0..nb {
            let blk = wrow.add(b * FITQ_BLK_BYTES);
            let sc = f16_to_f32_f16c(load_u16_le(blk));
            let q = decode_block_avx2(blk);
            for c in 0..cnt {
                let a = &*acts[c].add(b);
                let mut vsum = _mm256_setzero_si256();
                vsum = _mm256_dpbusd_avx_epi32(vsum, q[0], _mm256_load_si256(a.qs_t[0].as_ptr().cast()));
                vsum = _mm256_dpbusd_avx_epi32(vsum, q[1], _mm256_load_si256(a.qs_t[1].as_ptr().cast()));
                vsum = _mm256_dpbusd_avx_epi32(vsum, q[2], _mm256_load_si256(a.qs_t[2].as_ptr().cast()));
                vsum = _mm256_dpbusd_avx_epi32(vsum, q[3], _mm256_load_si256(a.qs_t[3].as_ptr().cast()));
                out[c] += (hsum_epi32_avx2(vsum) as f32 - FITQ_CENTRE * a.sum_a) * (sc * a.scale);
            }
        }
    }

    #[inline(always)]
    unsafe fn decode_2blocks_avx512(blk0: *const u8, blk1: *const u8) -> [__m512i; 4] {
        let rot_prev = _mm512_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6, 15, 8, 9, 10, 11, 12, 13, 14);
        let m0f = _mm512_set1_epi32(0x0F0F_0F0Fu32 as i32);
        let m07 = _mm512_set1_epi32(0x0707_0707u32 as i32);
        let m03 = _mm512_set1_epi32(0x0303_0303u32 as i32);
        let m04 = _mm512_set1_epi32(0x0404_0404u32 as i32);
        let m01 = _mm512_set1_epi32(0x0101_0101u32 as i32);
        let m06 = _mm512_set1_epi32(0x0606_0606u32 as i32);
        let w0 = _mm256_loadu_si256(blk0.add(2).cast());
        let w1 = _mm256_loadu_si256(blk1.add(2).cast());
        let w_cur = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w0), w1);
        let w_prev = _mm512_permutexvar_epi32(rot_prev, w_cur);
        let xs = [
            _mm512_or_si512(_mm512_srli_epi32::<24>(w_cur), _mm512_slli_epi32::<8>(w_prev)),
            _mm512_or_si512(_mm512_srli_epi32::<16>(w_cur), _mm512_slli_epi32::<16>(w_prev)),
            _mm512_or_si512(_mm512_srli_epi32::<8>(w_cur), _mm512_slli_epi32::<24>(w_prev)),
            w_cur,
        ];
        let p0 = blk0.add(34);
        let p1 = blk1.add(34);
        let a0 = load_u32_le(p0) as i32; let a1 = load_u32_le(p0.add(4)) as i32; let a2 = load_u32_le(p0.add(8)) as i32;
        let a3 = load_u32_le(p0.add(12)) as i32; let a4 = load_u32_le(p0.add(16)) as i32; let a5 = load_u32_le(p0.add(20)) as i32;
        let a6 = load_u32_le(p0.add(24)) as i32; let a7 = load_u32_le(p0.add(28)) as i32; let a8 = load_u32_le(p0.add(32)) as i32;
        let a9 = load_u32_le(p0.add(36)) as i32; let a10 = load_u32_le(p0.add(40)) as i32; let a11 = load_u32_le(p0.add(44)) as i32;
        let b0 = load_u32_le(p1) as i32; let b1 = load_u32_le(p1.add(4)) as i32; let b2 = load_u32_le(p1.add(8)) as i32;
        let b3 = load_u32_le(p1.add(12)) as i32; let b4 = load_u32_le(p1.add(16)) as i32; let b5 = load_u32_le(p1.add(20)) as i32;
        let b6 = load_u32_le(p1.add(24)) as i32; let b7 = load_u32_le(p1.add(28)) as i32; let b8 = load_u32_le(p1.add(32)) as i32;
        let b9 = load_u32_le(p1.add(36)) as i32; let b10 = load_u32_le(p1.add(40)) as i32; let b11 = load_u32_le(p1.add(44)) as i32;
        let f0v = _mm512_setr_epi32(a0, a0, a3, a3, a6, a6, a9, a9, b0, b0, b3, b3, b6, b6, b9, b9);
        let f1v = _mm512_setr_epi32(a1, a1, a4, a4, a7, a7, a10, a10, b1, b1, b4, b4, b7, b7, b10, b10);
        let f2v = _mm512_setr_epi32(a2, a2, a5, a5, a8, a8, a11, a11, b2, b2, b5, b5, b8, b8, b11, b11);
        let fv = [
            _mm512_mask_blend_epi32(0xAAAA, _mm512_and_si512(f0v, m07), _mm512_and_si512(f2v, m07)),
            _mm512_mask_blend_epi32(
                0xAAAA,
                _mm512_and_si512(_mm512_srli_epi32::<3>(f0v), m07),
                _mm512_and_si512(_mm512_srli_epi32::<3>(f2v), m07),
            ),
            _mm512_mask_blend_epi32(
                0xAAAA,
                _mm512_and_si512(f1v, m07),
                _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi32::<6>(f0v), m03),
                    _mm512_and_si512(_mm512_srli_epi32::<4>(f1v), m04),
                ),
            ),
            _mm512_mask_blend_epi32(
                0xAAAA,
                _mm512_and_si512(_mm512_srli_epi32::<3>(f1v), m07),
                _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi32::<7>(f1v), m01),
                    _mm512_and_si512(_mm512_srli_epi32::<5>(f2v), m06),
                ),
            ),
        ];
        let mut q = [_mm512_setzero_si512(); 4];
        for st in 0..4 {
            let a = _mm512_mullo_epi32(xs[st], _mm512_set1_epi32(K0_ARR[st] as i32));
            let b = _mm512_mullo_epi32(xs[st], _mm512_set1_epi32(K1_ARR[st] as i32));
            let hi = _mm512_and_si512(_mm512_srli_epi32::<4>(a), m0f);
            let mul15 = _mm512_sub_epi32(_mm512_slli_epi32::<4>(hi), hi);
            let cv = _mm512_add_epi32(_mm512_sub_epi32(a, mul15), _mm512_and_si512(b, m0f));
            let mul7 = _mm512_sub_epi32(_mm512_slli_epi32::<3>(fv[st]), fv[st]);
            q[st] = _mm512_add_epi32(_mm512_slli_epi32::<2>(cv), mul7);
        }
        q
    }

    #[inline(always)]
    unsafe fn load_act_pair_512(a0: &FitqAct128T, a1: &FitqAct128T, st: usize) -> __m512i {
        let v0 = _mm256_load_si256(a0.qs_t[st].as_ptr().cast());
        let v1 = _mm256_load_si256(a1.qs_t[st].as_ptr().cast());
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(v0), v1)
    }

    #[inline(always)]
    unsafe fn dpbusd_avx512_bw(mut acc: __m512i, wu8: __m512i, xs8: __m512i) -> __m512i {
        let zero = _mm512_setzero_si512();
        let sign_mask = _mm512_movepi8_mask(xs8);
        let sx = _mm512_maskz_set1_epi8(sign_mask, -1i8);
        let w_lo = _mm512_unpacklo_epi8(wu8, zero);
        let w_hi = _mm512_unpackhi_epi8(wu8, zero);
        let x_lo = _mm512_unpacklo_epi8(xs8, sx);
        let x_hi = _mm512_unpackhi_epi8(xs8, sx);
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(w_lo, x_lo));
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(w_hi, x_hi));
        acc
    }

    #[target_feature(
        enable = "avx512f",
        enable = "avx512bw",
        enable = "avx512vl",
        enable = "f16c"
    )]
    pub unsafe fn dot_row_avx512_bw_batch(
        wrow: *const u8,
        acts: &[*const FitqAct128T],
        nb: usize,
        out: &mut [f32],
    ) {
        let cnt = acts.len();
        for v in &mut out[..cnt] {
            *v = 0.0;
        }
        let mut b = 0usize;
        while b + 1 < nb {
            let blk0 = wrow.add(b * FITQ_BLK_BYTES);
            let blk1 = blk0.add(FITQ_BLK_BYTES);
            let sc0 = f16_to_f32_f16c(load_u16_le(blk0));
            let sc1 = f16_to_f32_f16c(load_u16_le(blk1));
            let q = decode_2blocks_avx512(blk0, blk1);
            for c in 0..cnt {
                let a0 = &*acts[c].add(b);
                let a1 = &*acts[c].add(b + 1);
                let mut vsum = _mm512_setzero_si512();
                vsum = dpbusd_avx512_bw(vsum, q[0], load_act_pair_512(a0, a1, 0));
                vsum = dpbusd_avx512_bw(vsum, q[1], load_act_pair_512(a0, a1, 1));
                vsum = dpbusd_avx512_bw(vsum, q[2], load_act_pair_512(a0, a1, 2));
                vsum = dpbusd_avx512_bw(vsum, q[3], load_act_pair_512(a0, a1, 3));
                let s0 = hsum_epi32_avx2(_mm512_castsi512_si256(vsum));
                let s1 = hsum_epi32_avx2(_mm512_extracti64x4_epi64::<1>(vsum));
                out[c] += (s0 as f32 - FITQ_CENTRE * a0.sum_a) * (sc0 * a0.scale);
                out[c] += (s1 as f32 - FITQ_CENTRE * a1.sum_a) * (sc1 * a1.scale);
            }
            b += 2;
        }
        if b < nb {
            let blk = wrow.add(b * FITQ_BLK_BYTES);
            let sc = f16_to_f32_f16c(load_u16_le(blk));
            let q = decode_block_avx2(blk);
            for c in 0..cnt {
                let a = &*acts[c].add(b);
                let mut vsum = _mm256_setzero_si256();
                vsum = dpbusd_plain_avx2(vsum, q[0], _mm256_load_si256(a.qs_t[0].as_ptr().cast()));
                vsum = dpbusd_plain_avx2(vsum, q[1], _mm256_load_si256(a.qs_t[1].as_ptr().cast()));
                vsum = dpbusd_plain_avx2(vsum, q[2], _mm256_load_si256(a.qs_t[2].as_ptr().cast()));
                vsum = dpbusd_plain_avx2(vsum, q[3], _mm256_load_si256(a.qs_t[3].as_ptr().cast()));
                out[c] += (hsum_epi32_avx2(vsum) as f32 - FITQ_CENTRE * a.sum_a) * (sc * a.scale);
            }
        }
    }

    #[target_feature(
        enable = "avx512f",
        enable = "avx512bw",
        enable = "avx512vl",
        enable = "avx512vnni",
        enable = "f16c"
    )]
    pub unsafe fn dot_row_avx512_vnni_batch(
        wrow: *const u8,
        acts: &[*const FitqAct128T],
        nb: usize,
        out: &mut [f32],
    ) {
        let cnt = acts.len();
        for v in &mut out[..cnt] {
            *v = 0.0;
        }
        let mut b = 0usize;
        while b + 1 < nb {
            let blk0 = wrow.add(b * FITQ_BLK_BYTES);
            let blk1 = blk0.add(FITQ_BLK_BYTES);
            let sc0 = f16_to_f32_f16c(load_u16_le(blk0));
            let sc1 = f16_to_f32_f16c(load_u16_le(blk1));
            let q = decode_2blocks_avx512(blk0, blk1);
            for c in 0..cnt {
                let a0 = &*acts[c].add(b);
                let a1 = &*acts[c].add(b + 1);
                let mut vsum = _mm512_setzero_si512();
                vsum = _mm512_dpbusd_epi32(vsum, q[0], load_act_pair_512(a0, a1, 0));
                vsum = _mm512_dpbusd_epi32(vsum, q[1], load_act_pair_512(a0, a1, 1));
                vsum = _mm512_dpbusd_epi32(vsum, q[2], load_act_pair_512(a0, a1, 2));
                vsum = _mm512_dpbusd_epi32(vsum, q[3], load_act_pair_512(a0, a1, 3));
                let s0 = hsum_epi32_avx2(_mm512_castsi512_si256(vsum));
                let s1 = hsum_epi32_avx2(_mm512_extracti64x4_epi64::<1>(vsum));
                out[c] += (s0 as f32 - FITQ_CENTRE * a0.sum_a) * (sc0 * a0.scale);
                out[c] += (s1 as f32 - FITQ_CENTRE * a1.sum_a) * (sc1 * a1.scale);
            }
            b += 2;
        }
        if b < nb {
            let blk = wrow.add(b * FITQ_BLK_BYTES);
            let sc = f16_to_f32_f16c(load_u16_le(blk));
            let q = decode_block_avx2(blk);
            for c in 0..cnt {
                let a = &*acts[c].add(b);
                let mut vsum = _mm256_setzero_si256();
                vsum = _mm256_dpbusd_epi32(vsum, q[0], _mm256_load_si256(a.qs_t[0].as_ptr().cast()));
                vsum = _mm256_dpbusd_epi32(vsum, q[1], _mm256_load_si256(a.qs_t[1].as_ptr().cast()));
                vsum = _mm256_dpbusd_epi32(vsum, q[2], _mm256_load_si256(a.qs_t[2].as_ptr().cast()));
                vsum = _mm256_dpbusd_epi32(vsum, q[3], _mm256_load_si256(a.qs_t[3].as_ptr().cast()));
                out[c] += (hsum_epi32_avx2(vsum) as f32 - FITQ_CENTRE * a.sum_a) * (sc * a.scale);
            }
        }
    }
}

#[inline(always)]
unsafe fn dispatch_dot_row_batch(
    tier: CpuSimdTier,
    wrow: *const u8,
    acts: &[*const FitqAct128T],
    nb: usize,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        match tier {
            CpuSimdTier::Avx512Vnni => x86_kernels::dot_row_avx512_vnni_batch(wrow, acts, nb, out),
            CpuSimdTier::Avx512Bw => x86_kernels::dot_row_avx512_bw_batch(wrow, acts, nb, out),
            CpuSimdTier::Avx2Vnni => x86_kernels::dot_row_avx2_vnni_batch(wrow, acts, nb, out),
            CpuSimdTier::Avx2Plain => x86_kernels::dot_row_avx2_plain_batch(wrow, acts, nb, out),
            CpuSimdTier::Scalar => dot_row_scalar_batch(wrow, acts, nb, out),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        dot_row_scalar_batch(wrow, acts, nb, out);
    }
}

#[inline(always)]
unsafe fn dispatch_fwht128_f16(tier: CpuSimdTier, x_f16: *const u16, dst: &mut FitqAct128T) {
    #[cfg(target_arch = "x86_64")]
    {
        if tier != CpuSimdTier::Scalar {
            x86_kernels::fwht128_q8_avx2_f16_t(x_f16, dst);
            return;
        }
    }
    let _ = tier;
    let mut tmp = [0.0f32; 128];
    for i in 0..128 {
        tmp[i] = f16_bits_to_f32(*x_f16.add(i));
    }
    fwht128_q8_scalar_t(&tmp, dst);
}

#[inline(always)]
unsafe fn dispatch_fwht128_f32(tier: CpuSimdTier, x_f32: *const f32, dst: &mut FitqAct128T) {
    #[cfg(target_arch = "x86_64")]
    {
        if tier != CpuSimdTier::Scalar {
            x86_kernels::fwht128_q8_avx2_f32_t(x_f32, dst);
            return;
        }
    }
    let _ = tier;
    let s = &*(x_f32 as *const [f32; 128]);
    fwht128_q8_scalar_t(s, dst);
}

struct ColdFitqJob {
    gate_base: *const u8,
    up_base: *const u8,
    down_base: *const u8,
    x_f16: *const u16,
    y_cold_f32: *mut f32,
    sub: usize,
    h: usize,
    inter: usize,
    exp_gu_bytes: usize,
    exp_dn_bytes: usize,
    n_cold: usize,
    total_pairs: usize,
    cold_le: [usize; MAX_COLD_EXPERTS],
    pair_off: [usize; MAX_COLD_EXPERTS],
    pair_cnt: [usize; MAX_COLD_EXPERTS],
    pair_tok: [u8; MAX_PAIRS],
    pair_wt: [f32; MAX_PAIRS],
}

impl Default for ColdFitqJob {
    fn default() -> Self {
        Self {
            gate_base: std::ptr::null(),
            up_base: std::ptr::null(),
            down_base: std::ptr::null(),
            x_f16: std::ptr::null(),
            y_cold_f32: std::ptr::null_mut(),
            sub: 0,
            h: 0,
            inter: 0,
            exp_gu_bytes: 0,
            exp_dn_bytes: 0,
            n_cold: 0,
            total_pairs: 0,
            cold_le: [0; MAX_COLD_EXPERTS],
            pair_off: [0; MAX_COLD_EXPERTS],
            pair_cnt: [0; MAX_COLD_EXPERTS],
            pair_tok: [0; MAX_PAIRS],
            pair_wt: [0.0; MAX_PAIRS],
        }
    }
}

struct PoolWorkspace {
    x_act: Vec<FitqAct128T>,
    mid_f32: Vec<f32>,
    mid_act: Vec<FitqAct128T>,
}

impl PoolWorkspace {
    fn new() -> Self {
        Self {
            x_act: vec![FitqAct128T::default(); MAX_SUB_M * MAX_NB_H],
            mid_f32: vec![0.0f32; MAX_PAIRS * MAX_I],
            mid_act: vec![FitqAct128T::default(); MAX_PAIRS * MAX_NB_I],
        }
    }
}

struct PoolShared {
    tier: CpuSimdTier,
    num_threads: usize,
    job_epoch: AtomicU64,
    shutdown: AtomicBool,
    sleeping: AtomicUsize,
    wake_mu: Mutex<()>,
    wake_cv: Condvar,
    bar_arrive: [AtomicUsize; 4],
    bar_gen: [AtomicU64; 4],
    cur_p0: AtomicUsize,
    cur_p1: AtomicUsize,
    cur_p15: AtomicUsize,
    cur_p2: AtomicUsize,
    job: UnsafeCell<ColdFitqJob>,
    ws: UnsafeCell<PoolWorkspace>,
}

unsafe impl Sync for PoolShared {}
unsafe impl Send for PoolShared {}

#[inline(always)]
fn phase_barrier(shared: &PoolShared, idx: usize, expected_gen: u64) {
    let n = shared.num_threads;
    if n <= 1 {
        return;
    }
    if shared.bar_arrive[idx].fetch_add(1, Ordering::AcqRel) + 1 == n {
        shared.bar_arrive[idx].store(0, Ordering::Relaxed);
        shared.bar_gen[idx].store(expected_gen, Ordering::Release);
    } else {
        let mut sp = 0u32;
        while shared.bar_gen[idx].load(Ordering::Acquire) != expected_gen {
            sp = sp.wrapping_add(1);
            if sp < 8192 { std::hint::spin_loop(); } else { std::thread::yield_now(); sp = 0; }
        }
    }
}

unsafe fn run_job_phases(shared: &PoolShared, epoch: u64) {
    let job = &*shared.job.get();
    let ws = &mut *shared.ws.get();
    let tier = shared.tier;
    let sub = job.sub;
    let h = job.h;
    let inter = job.inter;
    let nb_h = h / 128;
    let nb_i = inter / 128;
    let gu_row_bytes = nb_h * FITQ_BLK_BYTES;
    let dn_row_bytes = nb_i * FITQ_BLK_BYTES;

    // Phase 0: Parallel FWHT-128 + INT8 quantization of input x_f16 [sub, H]
    let total_x_blks = sub * nb_h;
    let x_act_ptr = ws.x_act.as_mut_ptr();
    loop {
        let idx = shared.cur_p0.fetch_add(1, Ordering::Relaxed);
        if idx >= total_x_blks {
            break;
        }
        let tok = idx / nb_h;
        let blk = idx % nb_h;
        let src = job.x_f16.add(tok * h + blk * 128);
        dispatch_fwht128_f16(tier, src, &mut *x_act_ptr.add(tok * nb_h + blk));
    }
    phase_barrier(shared, 0, epoch);

    // Phase 1: Parallel Gate + Up + SiLU*Up across all cold experts (16-row dynamic tiles)
    let tiles_per_exp = (inter + GU_TILE_ROWS - 1) / GU_TILE_ROWS;
    let total_gu_tiles = job.n_cold * tiles_per_exp;
    let x_act_const = ws.x_act.as_ptr();
    let mid_f32_ptr = ws.mid_f32.as_mut_ptr();
    loop {
        let tile = shared.cur_p1.fetch_add(1, Ordering::Relaxed);
        if tile >= total_gu_tiles {
            break;
        }
        let ci = tile / tiles_per_exp;
        let r0 = (tile % tiles_per_exp) * GU_TILE_ROWS;
        let r1 = (r0 + GU_TILE_ROWS).min(inter);
        let le = job.cold_le[ci];
        let poff = job.pair_off[ci];
        let pcnt = job.pair_cnt[ci];
        let g_exp = job.gate_base.add(le * job.exp_gu_bytes);
        let u_exp = job.up_base.add(le * job.exp_gu_bytes);
        // Process tokens routed to this expert in weight-reusing chunks of up to 4
        let mut c0 = 0usize;
        while c0 < pcnt {
            let c_len = (pcnt - c0).min(4);
            let mut act_ptrs = [std::ptr::null::<FitqAct128T>(); 4];
            for k in 0..c_len {
                let tok = job.pair_tok[poff + c0 + k] as usize;
                act_ptrs[k] = x_act_const.add(tok * nb_h);
            }
            let mut gv = [0.0f32; 4];
            let mut uv = [0.0f32; 4];
            for r in r0..r1 {
                dispatch_dot_row_batch(tier, g_exp.add(r * gu_row_bytes), &act_ptrs[..c_len], nb_h, &mut gv[..c_len]);
                dispatch_dot_row_batch(tier, u_exp.add(r * gu_row_bytes), &act_ptrs[..c_len], nb_h, &mut uv[..c_len]);
                for k in 0..c_len {
                    *mid_f32_ptr.add((poff + c0 + k) * inter + r) = silu_f32(gv[k]) * uv[k];
                }
            }
            c0 += c_len;
        }
    }
    phase_barrier(shared, 1, epoch);

    // Phase 1.5: Parallel FWHT-128 + INT8 quantization of intermediate [total_pairs, inter]
    let total_mid_blks = job.total_pairs * nb_i;
    let mid_f32_const = ws.mid_f32.as_ptr();
    let mid_act_ptr = ws.mid_act.as_mut_ptr();
    loop {
        let idx = shared.cur_p15.fetch_add(1, Ordering::Relaxed);
        if idx >= total_mid_blks {
            break;
        }
        let pair = idx / nb_i;
        let blk = idx % nb_i;
        let src = mid_f32_const.add(pair * inter + blk * 128);
        dispatch_fwht128_f32(tier, src, &mut *mid_act_ptr.add(pair * nb_i + blk));
    }
    phase_barrier(shared, 2, epoch);

    // Phase 2: Parallel Down projection tiled by output rows H (disjoint writes -> zero atomics)
    let total_dn_tiles = (h + DN_TILE_ROWS - 1) / DN_TILE_ROWS;
    let mid_act_const = ws.mid_act.as_ptr();
    loop {
        let tile = shared.cur_p2.fetch_add(1, Ordering::Relaxed);
        if tile >= total_dn_tiles {
            break;
        }
        let r0 = tile * DN_TILE_ROWS;
        let r1 = (r0 + DN_TILE_ROWS).min(h);
        let r_len = r1 - r0;
        let mut acc = [[0.0f32; DN_TILE_ROWS]; MAX_SUB_M];
        for ci in 0..job.n_cold {
            let le = job.cold_le[ci];
            let poff = job.pair_off[ci];
            let pcnt = job.pair_cnt[ci];
            let d_exp = job.down_base.add(le * job.exp_dn_bytes);
            let mut c0 = 0usize;
            while c0 < pcnt {
                let c_len = (pcnt - c0).min(4);
                let mut act_ptrs = [std::ptr::null::<FitqAct128T>(); 4];
                let mut toks = [0usize; 4];
                let mut wts = [0.0f32; 4];
                for k in 0..c_len {
                    act_ptrs[k] = mid_act_const.add((poff + c0 + k) * nb_i);
                    toks[k] = job.pair_tok[poff + c0 + k] as usize;
                    wts[k] = job.pair_wt[poff + c0 + k];
                }
                let mut dv = [0.0f32; 4];
                for dr in 0..r_len {
                    let r = r0 + dr;
                    dispatch_dot_row_batch(tier, d_exp.add(r * dn_row_bytes), &act_ptrs[..c_len], nb_i, &mut dv[..c_len]);
                    for k in 0..c_len {
                        acc[toks[k]][dr] += wts[k] * dv[k];
                    }
                }
                c0 += c_len;
            }
        }
        for tok in 0..sub {
            let dst_row = job.y_cold_f32.add(tok * h + r0);
            for dr in 0..r_len {
                *dst_row.add(dr) = acc[tok][dr];
            }
        }
    }
    phase_barrier(shared, 3, epoch);
}

/// Persistent lock-free spin-pool for concurrent GPU-Hot / CPU-Cold FITQ T5 execution.
pub struct ColdMoeThreadPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
    local_epoch: u64,
    in_flight: bool,
}

impl ColdMoeThreadPool {
    pub fn new(num_threads: usize) -> Self {
        Self::with_tier(num_threads, CpuSimdTier::detect())
    }

    pub fn with_tier(num_threads: usize, tier: CpuSimdTier) -> Self {
        let n = num_threads.clamp(1, 64);
        let shared = Arc::new(PoolShared {
            tier,
            num_threads: n,
            job_epoch: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            sleeping: AtomicUsize::new(0),
            wake_mu: Mutex::new(()),
            wake_cv: Condvar::new(),
            bar_arrive: [
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
            ],
            bar_gen: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            cur_p0: AtomicUsize::new(0),
            cur_p1: AtomicUsize::new(0),
            cur_p15: AtomicUsize::new(0),
            cur_p2: AtomicUsize::new(0),
            job: UnsafeCell::new(ColdFitqJob::default()),
            ws: UnsafeCell::new(PoolWorkspace::new()),
        });
        let mut workers = Vec::with_capacity(n.saturating_sub(1));
        for tid in 1..n {
            let sh = Arc::clone(&shared);
            let h = std::thread::Builder::new()
                .name(format!("lucy-cold-moe-{}", tid))
                .spawn(move || {
                    let mut seen = 0u64;
                    loop {
                        let mut spins = 0usize;
                        let ep = loop {
                            let cur = sh.job_epoch.load(Ordering::Acquire);
                            if cur > seen {
                                break cur;
                            }
                            if sh.shutdown.load(Ordering::Acquire) {
                                return;
                            }
                            spins += 1;
                            if spins < SPIN_BEFORE_PARK {
                                std::hint::spin_loop();
                            } else {
                                sh.sleeping.fetch_add(1, Ordering::SeqCst);
                                let mut g = sh.wake_mu.lock().unwrap();
                                while sh.job_epoch.load(Ordering::SeqCst) == seen
                                    && !sh.shutdown.load(Ordering::Acquire)
                                {
                                    g = sh.wake_cv.wait(g).unwrap();
                                }
                                drop(g);
                                sh.sleeping.fetch_sub(1, Ordering::AcqRel);
                                spins = 0;
                            }
                        };
                        seen = ep;
                        unsafe {
                            run_job_phases(&sh, ep);
                        }
                    }
                })
                .expect("failed to spawn lucy-cold-moe worker thread");
            workers.push(h);
        }
        Self {
            shared,
            workers,
            local_epoch: 0,
            in_flight: false,
        }
    }

    pub fn tier(&self) -> CpuSimdTier {
        self.shared.tier
    }

    pub fn num_threads(&self) -> usize {
        self.shared.num_threads
    }

    /// Non-blocking submission of cold FITQ T5 experts to worker threads.
    ///
    /// Caller should immediately launch GPU hot-expert kernels and async cache
    /// promotions, then invoke `help_and_wait()` so the caller thread joins as
    /// worker 0 while the GPU executes concurrently.
    ///
    /// # Safety
    /// All raw pointers must remain valid and immutable (except `y_cold_f32`)
    /// until `help_and_wait()` returns.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit_fitq_t5_cold(
        &mut self,
        gate_base: *const u8,
        up_base: *const u8,
        down_base: *const u8,
        exp_gu_bytes: usize,
        exp_dn_bytes: usize,
        x_f16: *const u16,
        topk_ids: &[i32],
        topk_w: &[f32],
        e_start: usize,
        experts_per_rank: usize,
        cold_experts: &[usize],
        sub: usize,
        top_k: usize,
        h: usize,
        inter: usize,
        y_cold_f32: *mut f32,
    ) -> bool {
        debug_assert!(!self.in_flight);
        if cold_experts.is_empty()
            || sub == 0
            || sub > MAX_SUB_M
            || top_k > MAX_TOP_K
            || h > MAX_H
            || inter > MAX_I
            || (h & 127) != 0
            || (inter & 127) != 0
        {
            return false;
        }
        // Map local expert ID -> compact index in 0..cold_experts.len()
        let mut le_to_ci = [-1i16; 256];
        let n_cold_in = cold_experts.len().min(MAX_COLD_EXPERTS);
        let mut counts = [0usize; MAX_COLD_EXPERTS];
        for (ci, &le) in cold_experts[..n_cold_in].iter().enumerate() {
            if le < 256 {
                le_to_ci[le] = ci as i16;
            }
        }
        for tok in 0..sub {
            for k in 0..top_k {
                let eid = topk_ids[tok * top_k + k];
                if eid >= 0 {
                    let eu = eid as usize;
                    if eu >= e_start && eu < e_start + experts_per_rank {
                        let ci = le_to_ci[eu - e_start];
                        if ci >= 0 {
                            counts[ci as usize] += 1;
                        }
                    }
                }
            }
        }
        let job = &mut *self.shared.job.get();
        let mut n_cold = 0usize;
        let mut total_pairs = 0usize;
        let mut active_ci = [-1i16; MAX_COLD_EXPERTS];
        for ci in 0..n_cold_in {
            if counts[ci] > 0 {
                active_ci[ci] = n_cold as i16;
                job.cold_le[n_cold] = cold_experts[ci];
                job.pair_off[n_cold] = total_pairs;
                job.pair_cnt[n_cold] = 0;
                total_pairs += counts[ci];
                n_cold += 1;
            }
        }
        if n_cold == 0 || total_pairs > MAX_PAIRS {
            return false;
        }
        for tok in 0..sub {
            for k in 0..top_k {
                let eid = topk_ids[tok * top_k + k];
                if eid >= 0 {
                    let eu = eid as usize;
                    if eu >= e_start && eu < e_start + experts_per_rank {
                        let raw_ci = le_to_ci[eu - e_start];
                        if raw_ci >= 0 {
                            let aci = active_ci[raw_ci as usize] as usize;
                            let slot = job.pair_off[aci] + job.pair_cnt[aci];
                            job.pair_tok[slot] = tok as u8;
                            job.pair_wt[slot] = topk_w[tok * top_k + k];
                            job.pair_cnt[aci] += 1;
                        }
                    }
                }
            }
        }
        job.gate_base = gate_base;
        job.up_base = up_base;
        job.down_base = down_base;
        job.x_f16 = x_f16;
        job.y_cold_f32 = y_cold_f32;
        job.sub = sub;
        job.h = h;
        job.inter = inter;
        job.exp_gu_bytes = exp_gu_bytes;
        job.exp_dn_bytes = exp_dn_bytes;
        job.n_cold = n_cold;
        job.total_pairs = total_pairs;

        self.shared.cur_p0.store(0, Ordering::Relaxed);
        self.shared.cur_p1.store(0, Ordering::Relaxed);
        self.shared.cur_p15.store(0, Ordering::Relaxed);
        self.shared.cur_p2.store(0, Ordering::Relaxed);

        self.local_epoch += 1;
        self.in_flight = true;
        self.shared.job_epoch.store(self.local_epoch, Ordering::SeqCst);
        if self.shared.sleeping.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.wake_mu.lock().unwrap();
            self.shared.wake_cv.notify_all();
        }
        true
    }

    /// Caller joins as worker 0 and waits until all cold experts have written `y_cold_f32`.
    pub fn help_and_wait(&mut self) {
        if !self.in_flight {
            return;
        }
        unsafe {
            run_job_phases(&self.shared, self.local_epoch);
        }
        self.in_flight = false;
    }
}

impl Drop for ColdMoeThreadPool {
    fn drop(&mut self) {
        if self.in_flight {
            self.help_and_wait();
        }
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let _g = self.shared.wake_mu.lock().unwrap();
            self.shared.wake_cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_f16_bits(f: f32) -> u16 {
        let bits = f.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;
        if exp == 0 {
            return sign;
        }
        if exp == 255 {
            return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            return sign;
        }
        sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
    }

    fn make_synthetic_fitq_pool(n_exp: usize, h: usize, inter: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, usize, usize) {
        let exp_gu = inter * (h / 128) * FITQ_BLK_BYTES;
        let exp_dn = h * (inter / 128) * FITQ_BLK_BYTES;
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut fill = |len: usize| -> Vec<u8> {
            let mut buf = vec![0u8; len];
            for b in &mut buf {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = (seed >> 56) as u8;
            }
            // Put valid non-NaN FP16 scales (0x3400 = 0.25) at every 82B block header
            for off in (0..len).step_by(FITQ_BLK_BYTES) {
                buf[off] = 0x00;
                buf[off + 1] = 0x34;
            }
            buf
        };
        let g = fill(n_exp * exp_gu);
        let u = fill(n_exp * exp_gu);
        let d = fill(n_exp * exp_dn);
        (g, u, d, exp_gu, exp_dn)
    }

    #[test]
    fn test_fwht128_and_all_supported_simd_tiers_bit_exact() {
        let detected = CpuSimdTier::detect();
        let mut x_f32 = [0.0f32; 256];
        let mut x_f16 = [0u16; 256];
        let mut seed = 42u64;
        for i in 0..256 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = (((seed >> 40) % 2001) as f32 - 1000.0) * 0.005;
            x_f16[i] = f32_to_f16_bits(v);
            x_f32[i] = f16_bits_to_f32(x_f16[i]);
        }
        let mut act_sc = [FitqAct128T::default(); 2];
        let mut act_simd = [FitqAct128T::default(); 2];
        for b in 0..2 {
            let chunk: &[f32; 128] = x_f32[b * 128..(b + 1) * 128].try_into().unwrap();
            fwht128_q8_scalar_t(chunk, &mut act_sc[b]);
            unsafe {
                dispatch_fwht128_f16(detected, x_f16.as_ptr().add(b * 128), &mut act_simd[b]);
            }
            assert_eq!(act_sc[b].qs_t, act_simd[b].qs_t, "FWHT128 qs_t mismatch on blk {}", b);
            assert!((act_sc[b].scale - act_simd[b].scale).abs() < 1e-7);
            assert_eq!(act_sc[b].sum_a, act_simd[b].sum_a);
        }

        // Verify dot product across all tiers supported on this CPU against scalar oracle
        let (g, _, _, exp_gu, _) = make_synthetic_fitq_pool(1, 256, 16);
        let row_bytes = 2 * FITQ_BLK_BYTES;
        let act_ptrs = [act_sc.as_ptr()];
        let mut tiers_to_test = vec![CpuSimdTier::Scalar];
        if detected != CpuSimdTier::Scalar {
            tiers_to_test.push(detected);
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
            && !tiers_to_test.contains(&CpuSimdTier::Avx2Plain)
        {
            tiers_to_test.push(CpuSimdTier::Avx2Plain);
        }
        for row in 0..16 {
            let mut ref_out = [0.0f32; 1];
            unsafe {
                dot_row_scalar_batch(g.as_ptr().add(row * row_bytes), &act_ptrs, 2, &mut ref_out);
            }
            for &tier in &tiers_to_test {
                let mut got = [0.0f32; 1];
                unsafe {
                    dispatch_dot_row_batch(tier, g.as_ptr().add(row * row_bytes), &act_ptrs, 2, &mut got);
                }
                assert!(
                    (ref_out[0] - got[0]).abs() <= 1e-4,
                    "tier={:?} row={} ref={} got={} diff={}",
                    tier, row, ref_out[0], got[0], (ref_out[0] - got[0]).abs()
                );
            }
        }
        assert_eq!(exp_gu, 16 * row_bytes);
    }

    #[test]
    fn test_spin_pool_multithread_matches_scalar_single_thread() {
        let h = 256;
        let inter = 128;
        let n_exp = 16;
        let sub = 4;
        let top_k = 4;
        let (g, u, d, exp_gu, exp_dn) = make_synthetic_fitq_pool(n_exp, h, inter);
        let mut x_f16 = vec![0u16; sub * h];
        let mut seed = 999u64;
        for v in &mut x_f16 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let fv = (((seed >> 42) % 1000) as f32 - 500.0) * 0.004;
            *v = f32_to_f16_bits(fv);
        }
        let topk_ids: Vec<i32> = vec![
            0, 2, 5, 7,
            1, 2, 5, 9,
            2, 3, 7, 11,
            0, 5, 9, 12,
        ];
        let topk_w: Vec<f32> = vec![0.25; sub * top_k];
        let cold_experts = vec![0, 1, 2, 5, 7, 9, 11]; // mix of shared (2,5) and single-token experts

        let mut y_ref = vec![0.0f32; sub * h];
        let mut pool_ref = ColdMoeThreadPool::with_tier(1, CpuSimdTier::Scalar);
        unsafe {
            assert!(pool_ref.submit_fitq_t5_cold(
                g.as_ptr(), u.as_ptr(), d.as_ptr(), exp_gu, exp_dn,
                x_f16.as_ptr(), &topk_ids, &topk_w, 0, n_exp, &cold_experts,
                sub, top_k, h, inter, y_ref.as_mut_ptr(),
            ));
        }
        pool_ref.help_and_wait();

        let mut pool_mt = ColdMoeThreadPool::new(4);
        for iter in 0..8 {
            let mut y_got = vec![0.0f32; sub * h];
            unsafe {
                assert!(pool_mt.submit_fitq_t5_cold(
                    g.as_ptr(), u.as_ptr(), d.as_ptr(), exp_gu, exp_dn,
                    x_f16.as_ptr(), &topk_ids, &topk_w, 0, n_exp, &cold_experts,
                    sub, top_k, h, inter, y_got.as_mut_ptr(),
                ));
            }
            pool_mt.help_and_wait();
            for i in 0..y_ref.len() {
                let diff = (y_ref[i] - y_got[i]).abs();
                assert!(
                    diff <= 1e-3,
                    "iter={} idx={} ref={} got={} diff={}",
                    iter, i, y_ref[i], y_got[i], diff
                );
            }
        }
    }

    #[test]
    fn test_cpu_cold_mode_policy() {
        assert!(!CpuColdMode::Auto.is_enabled(Some(32.0), 40));
        assert!(CpuColdMode::Auto.is_enabled(Some(8.0), 40));
        assert!(CpuColdMode::Auto.is_enabled(Some(16.0), 40));
        assert!(!CpuColdMode::Auto.is_enabled(Some(8.0), 0));
        assert!(CpuColdMode::On.is_enabled(Some(32.0), 40));
        assert!(!CpuColdMode::Off.is_enabled(Some(8.0), 40));
    }
}

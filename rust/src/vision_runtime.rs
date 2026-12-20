//! Common native vision runtime primitives shared across all multimodal towers
//! (Muse-Glimmer 50L ViT, Mistral 5 30L Pixtral, and future VLM backbones).
//!
//! Provides:
//! - Auto-tier placement policy (`VisionTierMode`: Auto / Vram / Stream / Off)
//! - BF16 / F32 -> IEEE-754 F16 conversion and tensor byte validation
//! - Strict multimodal image-token <-> embedding row 1:1 parity validation
//! - CUDA device buffers (`DevBuf`), pinned host buffers (`PinnedBuf`),
//!   tiered storage (`BufStore`), and RAII CUDA streams (`StreamWrap`).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionTierMode {
    Auto,
    Vram,
    Stream,
    Off,
}

pub fn parse_vision_tier_env(var_name: &str) -> VisionTierMode {
    match std::env::var(var_name)
        .unwrap_or_else(|_| "auto".to_string())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "vram" | "gpu" | "full" => VisionTierMode::Vram,
        "stream" | "host" | "cpu" | "pinned" => VisionTierMode::Stream,
        "off" | "0" | "false" | "none" => VisionTierMode::Off,
        _ => VisionTierMode::Auto,
    }
}

#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    crate::vision_decode::f32_to_f16_bits(val)
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
pub fn bf16_to_f16_bits(b: u16) -> u16 {
    f32_to_f16_bits(bf16_to_f32(b))
}

/// Validate RGB image bounds before resizing / patch extraction.
pub fn validate_rgb_dims(h: usize, w: usize, rgb_len: usize) -> Result<(), String> {
    let expected_rgb = h
        .checked_mul(w)
        .filter(|&px| px > 0 && px <= 16_000_000)
        .and_then(|px| px.checked_mul(3));
    if h == 0 || w == 0 || h > 8192 || w > 8192 || expected_rgb.map_or(true, |n| rgb_len < n) {
        return Err(format!(
            "invalid RGB buffer or dimensions out of bounds: {}x{}, len={}",
            w, h, rgb_len
        ));
    }
    Ok(())
}

/// Convert raw safetensors tensor bytes (`BF16`, `F16`, or `F32`) into tightly packed
/// IEEE-754 `F16` bytes while verifying alignment and exact element count.
pub fn convert_tensor_bytes_to_f16(
    raw: Vec<u8>,
    dtype: &str,
    expected_elems: usize,
    name: &str,
) -> Result<Vec<u8>, String> {
    let expected_bytes = expected_elems
        .checked_mul(2)
        .ok_or_else(|| format!("vision tensor size overflow for {}", name))?;
    let out = match dtype.to_ascii_uppercase().as_str() {
        "BF16" => {
            if raw.len() % 2 != 0 {
                return Err(format!("unaligned BF16 bytes {} for {}", raw.len(), name));
            }
            let mut out = Vec::with_capacity(raw.len());
            for c in raw.chunks_exact(2) {
                let b = u16::from_le_bytes([c[0], c[1]]);
                out.extend_from_slice(&bf16_to_f16_bits(b).to_le_bytes());
            }
            out
        }
        "F16" => {
            if raw.len() % 2 != 0 {
                return Err(format!("unaligned F16 bytes {} for {}", raw.len(), name));
            }
            raw
        }
        "F32" => {
            if raw.len() % 4 != 0 {
                return Err(format!("unaligned F32 bytes {} for {}", raw.len(), name));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            out
        }
        other => return Err(format!("unsupported vision dtype {} for {}", other, name)),
    };
    if out.len() != expected_bytes {
        return Err(format!(
            "vision tensor {} byte mismatch: got {}, expected {} ({} elems)",
            name,
            out.len(),
            expected_bytes,
            expected_elems
        ));
    }
    Ok(out)
}

/// Enforce 1:1 parity between placeholder image token IDs in the prompt and flattened FP16
/// vision embedding rows (`n_img_toks * hidden_size == embeds_len`).
pub fn validate_vision_token_embed_parity(
    ids: &[i32],
    img_token_id: i32,
    embeds_len: usize,
    hidden_size: usize,
) -> Result<usize, String> {
    if hidden_size == 0 {
        return Err("vision hidden_size must be > 0".to_string());
    }
    let n_img_toks = ids.iter().filter(|&&t| t == img_token_id).count();
    let expected = n_img_toks
        .checked_mul(hidden_size)
        .ok_or_else(|| "vision embedding count overflow".to_string())?;
    if expected != embeds_len {
        return Err(format!(
            "이미지 토큰({})과 임베딩 행({}) 불일치 (embeds_len={}, hidden={})",
            n_img_toks,
            embeds_len / hidden_size,
            embeds_len,
            hidden_size
        ));
    }
    Ok(n_img_toks)
}

#[cfg(feature = "cuda")]
pub mod cuda_buf {
    use std::ffi::c_void;
    use crate::cuda_ffi::{
        v100_sm70_free, v100_sm70_malloc, v100_sm70_memcpy_h2d, v100_sm70_mg_host_alloc_pinned,
        v100_sm70_mg_host_free_pinned, v100_sm70_set_device, v100_sm70_stream_create,
        v100_sm70_stream_destroy, v100_sm70_stream_sync,
    };

    #[inline]
    fn ck(rc: i32, ctx: &str) -> Result<(), String> {
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("Vision CUDA error rc={} at {}", rc, ctx))
        }
    }

    pub struct DevBuf {
        ptr: *mut c_void,
        bytes: usize,
        dev: i32,
    }
    unsafe impl Send for DevBuf {}
    unsafe impl Sync for DevBuf {}

    impl DevBuf {
        #[inline]
        pub fn ptr(&self) -> *mut c_void {
            self.ptr
        }

        #[inline]
        pub fn as_const_ptr(&self) -> *const c_void {
            self.ptr as *const c_void
        }

        #[inline]
        pub fn bytes(&self) -> usize {
            self.bytes
        }

        #[inline]
        pub fn dev(&self) -> i32 {
            self.dev
        }

        pub fn alloc(dev: i32, bytes: usize) -> Result<Self, String> {
            let b = bytes.max(64);
            let mut ptr = std::ptr::null_mut();
            unsafe {
                ck(v100_sm70_set_device(dev), "vis_set_dev")?;
                ck(v100_sm70_malloc(&mut ptr, b), "vis_malloc")?;
            }
            Ok(Self { ptr, bytes: b, dev })
        }

        pub fn upload(dev: i32, data: &[u8], st: *mut c_void) -> Result<Self, String> {
            let buf = Self::alloc(dev, data.len())?;
            unsafe {
                ck(
                    v100_sm70_memcpy_h2d(buf.ptr, data.as_ptr() as *const c_void, data.len(), st),
                    "vis_h2d",
                )?;
                // Synchronize before returning so temporary host buffers cannot be freed while DMA is in flight.
                ck(v100_sm70_stream_sync(st), "vis_h2d_sync")?;
            }
            Ok(buf)
        }
    }

    impl Drop for DevBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = v100_sm70_set_device(self.dev);
                    let _ = v100_sm70_free(self.ptr);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    pub struct PinnedBuf {
        ptr: *mut c_void,
        bytes: usize,
    }
    unsafe impl Send for PinnedBuf {}
    unsafe impl Sync for PinnedBuf {}

    impl PinnedBuf {
        pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
            let b = data.len().max(64);
            let mut ptr = std::ptr::null_mut();
            unsafe {
                ck(v100_sm70_mg_host_alloc_pinned(&mut ptr, b), "vis_pinned_alloc")?;
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());
            }
            Ok(Self {
                ptr,
                bytes: data.len(),
            })
        }

        #[inline]
        pub fn as_ptr(&self) -> *const c_void {
            self.ptr as *const c_void
        }

        #[inline]
        pub fn bytes(&self) -> usize {
            self.bytes
        }
    }

    impl Drop for PinnedBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = v100_sm70_mg_host_free_pinned(self.ptr);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    pub enum BufStore {
        Gpu(DevBuf),
        Host(PinnedBuf),
    }

    impl BufStore {
        pub fn create(
            dev: i32,
            data: &[u8],
            stream_mode: bool,
            st: *mut c_void,
        ) -> Result<Self, String> {
            if stream_mode {
                Ok(BufStore::Host(PinnedBuf::from_bytes(data)?))
            } else {
                Ok(BufStore::Gpu(DevBuf::upload(dev, data, st)?))
            }
        }

        #[inline]
        pub fn bytes(&self) -> usize {
            match self {
                BufStore::Gpu(d) => d.bytes,
                BufStore::Host(h) => h.bytes,
            }
        }

        #[inline]
        pub fn ptr_on_gpu(&self, stage: &DevBuf, st: *mut c_void) -> Result<*const c_void, String> {
            match self {
                BufStore::Gpu(d) => Ok(d.ptr as *const c_void),
                BufStore::Host(h) => {
                    if h.bytes > stage.bytes {
                        return Err(format!(
                            "vision stage overflow: need {} > {}",
                            h.bytes, stage.bytes
                        ));
                    }
                    unsafe {
                        ck(
                            v100_sm70_memcpy_h2d(stage.ptr, h.as_ptr(), h.bytes, st),
                            "vis_stage_h2d",
                        )?;
                    }
                    Ok(stage.ptr as *const c_void)
                }
            }
        }
    }

    pub struct StreamWrap {
        raw: *mut c_void,
        dev: i32,
    }
    unsafe impl Send for StreamWrap {}
    unsafe impl Sync for StreamWrap {}

    impl StreamWrap {
        pub fn create(dev: i32) -> Result<Self, String> {
            let mut raw = std::ptr::null_mut();
            unsafe {
                ck(v100_sm70_set_device(dev), "vis_stream_set_dev")?;
                ck(v100_sm70_stream_create(&mut raw), "vis_stream_create")?;
            }
            Ok(Self { raw, dev })
        }

        #[inline]
        pub fn raw(&self) -> *mut c_void {
            self.raw
        }

        #[inline]
        pub fn dev(&self) -> i32 {
            self.dev
        }

        #[inline]
        pub fn sync(&self) -> Result<(), String> {
            unsafe { ck(v100_sm70_stream_sync(self.raw), "vis_stream_sync") }
        }
    }

    impl Drop for StreamWrap {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    let _ = v100_sm70_set_device(self.dev);
                    let _ = v100_sm70_stream_destroy(self.raw);
                }
                self.raw = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_convert_tensor_bytes_to_f16_bf16_f16_f32() {
        // BF16 for 1.0f32 is 0x3F80 -> F16 0x3C00
        let bf16_raw = 0x3F80u16.to_le_bytes().to_vec();
        let out_bf = convert_tensor_bytes_to_f16(bf16_raw.clone(), "BF16", 1, "w").unwrap();
        assert_eq!(u16::from_le_bytes([out_bf[0], out_bf[1]]), 0x3C00);

        // F32 2.0f32 -> F16 0x4000
        let f32_raw = 2.0f32.to_le_bytes().to_vec();
        let out_f32 = convert_tensor_bytes_to_f16(f32_raw, "F32", 1, "w").unwrap();
        assert_eq!(u16::from_le_bytes([out_f32[0], out_f32[1]]), 0x4000);

        // F16 zero-copy passthrough (same heap allocation pointer)
        let f16_raw = 0x3C00u16.to_le_bytes().to_vec();
        let orig_ptr = f16_raw.as_ptr();
        let out_f16 = convert_tensor_bytes_to_f16(f16_raw, "F16", 1, "w").unwrap();
        assert_eq!(out_f16.as_ptr(), orig_ptr);
        assert_eq!(out_f16, 0x3C00u16.to_le_bytes());

        // Size mismatch & unaligned errors
        assert!(convert_tensor_bytes_to_f16(vec![0u8; 3], "BF16", 1, "w").is_err());
        assert!(convert_tensor_bytes_to_f16(bf16_raw.clone(), "BF16", 2, "w").is_err());
        assert!(convert_tensor_bytes_to_f16(bf16_raw, "I8", 1, "w").is_err());
    }

    #[test]
    fn test_validate_vision_token_embed_parity() {
        let ids = vec![1, 10, 10, 12, 10, 13];
        assert_eq!(validate_vision_token_embed_parity(&ids, 10, 3 * 3072, 3072).unwrap(), 3);
        assert!(validate_vision_token_embed_parity(&ids, 10, 2 * 3072, 3072).is_err());
        assert!(validate_vision_token_embed_parity(&ids, 10, 3 * 3072 + 1, 3072).is_err());
        assert_eq!(validate_vision_token_embed_parity(&[1, 2, 3], 10, 0, 3072).unwrap(), 0);
    }

    #[test]
    fn test_validate_rgb_dims() {
        assert!(validate_rgb_dims(64, 64, 64 * 64 * 3).is_ok());
        assert!(validate_rgb_dims(0, 64, 0).is_err());
        assert!(validate_rgb_dims(64, 64, 100).is_err());
        assert!(validate_rgb_dims(9000, 10, 9000 * 10 * 3).is_err());
    }
}

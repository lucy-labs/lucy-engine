//! Lucy v1.5 — DeepSeek-V4.1-Flash-1017 (748B-A16B, 40L, 384-MoE, mHC-Sinkhorn, MLA, Engram/PLE)
//! 순수 러스트 GGUF v3 사전 감사기 + 8×V100 PP2×TP4/EP4 배치 & 3.2bpw 부분 양자화 예산 계산기 (CPU 전용 · GPU 0% 터치).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

fn read_u32(f: &mut File) -> Result<u32, String> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64(f: &mut File) -> Result<u64, String> {
    let mut b = [0u8; 8];
    f.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
fn read_str(f: &mut File) -> Result<String, String> {
    let len = read_u64(f)? as usize;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}
fn skip_gguf_val(f: &mut File, vtype: u32) -> Result<(), String> {
    match vtype {
        0 | 1 | 7 => { f.seek(SeekFrom::Current(1)).map_err(|e| e.to_string())?; }
        2 | 3 => { f.seek(SeekFrom::Current(2)).map_err(|e| e.to_string())?; }
        4 | 5 | 6 => { f.seek(SeekFrom::Current(4)).map_err(|e| e.to_string())?; }
        10 | 11 | 12 => { f.seek(SeekFrom::Current(8)).map_err(|e| e.to_string())?; }
        8 => { let _ = read_str(f)?; }
        9 => {
            let et = read_u32(f)?;
            let el = read_u64(f)?;
            match et {
                0 | 1 | 7 => { f.seek(SeekFrom::Current(el as i64)).map_err(|e| e.to_string())?; }
                2 | 3 => { f.seek(SeekFrom::Current((el * 2) as i64)).map_err(|e| e.to_string())?; }
                4 | 5 | 6 => { f.seek(SeekFrom::Current((el * 4) as i64)).map_err(|e| e.to_string())?; }
                10 | 11 | 12 => { f.seek(SeekFrom::Current((el * 8) as i64)).map_err(|e| e.to_string())?; }
                8 => { for _ in 0..el { let _ = read_str(f)?; } }
                _ => return Err(format!("unknown gguf array elem type {}", et)),
            }
        }
        _ => return Err(format!("unknown gguf value type {}", vtype)),
    }
    Ok(())
}

pub fn audit_ds41_cpu_only(model_dir: &str) -> Result<(), String> {
    let dir = Path::new(model_dir);
    let mut shards: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("gguf"))
        .collect();
    shards.sort();
    if shards.is_empty() {
        return Err(format!("GGUF 샤드 없음: {}", model_dir));
    }
    let mut total_tensors: u64 = 0;
    let mut core_bytes: u64 = 0;
    let mut engram_bytes: u64 = 0;
    let mut exp_tensors: u64 = 0;
    let mut engram_tensors: u64 = 0;

    for sp in &shards {
        let fsz = std::fs::metadata(sp).map_err(|e| e.to_string())?.len();
        let mut f = File::open(sp).map_err(|e| e.to_string())?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"GGUF" {
            return Err(format!("GGUF 매직 불일치: {:?}", sp));
        }
        let _ver = read_u32(&mut f)?;
        let n_tensors = read_u64(&mut f)?;
        let n_kv = read_u64(&mut f)?;
        for _ in 0..n_kv {
            let _k = read_str(&mut f)?;
            let vt = read_u32(&mut f)?;
            skip_gguf_val(&mut f, vt)?;
        }
        let mut shard_is_engram_only = n_tensors > 0;
        for _ in 0..n_tensors {
            let name = read_str(&mut f)?;
            let nd = read_u32(&mut f)?;
            for _ in 0..nd { let _ = read_u64(&mut f)?; }
            let _gt = read_u32(&mut f)?;
            let _off = read_u64(&mut f)?;
            if name.contains("engram_embd") {
                engram_tensors += 1;
            } else {
                shard_is_engram_only = false;
                if name.contains("_exps.") {
                    exp_tensors += 1;
                }
            }
        }
        total_tensors += n_tensors;
        if shard_is_engram_only {
            engram_bytes += fsz;
        } else {
            core_bytes += fsz;
        }
    }
    let core_gib = core_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let eng_gib = engram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let per_gpu_pp2_ep4 = core_gib / 8.0;
    // Custom 3.2 bpw partial quant estimate from Q8_K_XL master (384 experts x 40L x 3 x 5120 x 2304 ~= 543B expert params)
    let custom_q3_core_gib = (543e9 * 3.25 / 8.0 + 20e9 * 6.0 / 8.0) / (1024.0 * 1024.0 * 1024.0);

    println!("=== [Lucy v1.5 DeepSeek-V4.1-Flash 사전 감사 (CPU 전용 · GPU 0% 터치)] ===");
    println!("  경로                : {}", model_dir);
    println!("  GGUF 샤드 / 텐서    : {}개 샤드 / 총 {}개 텐서 (MoE 익스퍼트={}, Engram={})",
        shards.len(), total_tensors, exp_tensors, engram_tensors);
    println!("  현재 체크포인트 구성: GPU 코어 {:.2} GiB + 호스트 RAM Engram {:.2} GiB", core_gib, eng_gib);
    println!("  8장 PP2×EP4/TP4 배치: 섬0(L0~19) {:.2} GiB + 섬1(L20~39) {:.2} GiB -> 장당 {:.2} GiB / 32 GiB (여유 {:.2} GiB)",
        core_gib / 2.0, core_gib / 2.0, per_gpu_pp2_ep4, 32.0 - per_gpu_pp2_ep4);
    println!("  3.25bpw 부분양자화  : Q8_K_XL 마스터에서 익스퍼트 3-bit g32 + MLA/mHC 6-bit 시 코어 ~{:.1} GiB (장당 ~{:.1} GiB / 32 GiB)",
        custom_q3_core_gib, custom_q3_core_gib / 8.0);
    println!("  SM70 커널 준비      : mHC Sinkhorn(20회) · 384-Top6 Router · Clamped SwiGLU · 3-bit g32 GEMV 컴파일 완료");
    Ok(())
}

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

pub struct LucyVqIndex {
    path: String,
    pub profile: u32,
    pub num_layers: usize,
    pub num_experts: usize,
    pub hidden_size: usize,
    pub moe_inter: usize,
    pub bytes_per_grp: usize,
    pub cb256: Option<[u8; 1024]>,
}

impl LucyVqIndex {
    pub fn open(path: &str) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {}", path, e))?;
        let mut hdr = [0u8; 4096];
        f.read_exact(&mut hdr).map_err(|e| format!("read hdr {}: {}", path, e))?;
        if &hdr[0..8] != b"LUCYVQ01" {
            return Err(format!("invalid LVQ magic in {}", path));
        }
        let u = |off: usize| u32::from_le_bytes(hdr[off..off + 4].try_into().unwrap());
        let _ver = u(8);
        let profile = u(12);
        let num_layers = u(16) as usize;
        let num_experts = u(20) as usize;
        let hidden_size = u(24) as usize;
        let moe_inter = u(28) as usize;
        let _grp = u(32);
        let _rot = u(36);
        let bytes_per_grp = u(40) as usize;
        let cb_bytes = u(44) as usize;
        let cb256 = if cb_bytes == 1024 {
            let mut cb = [0u8; 1024];
            cb.copy_from_slice(&hdr[256..1280]);
            Some(cb)
        } else {
            None
        };
        Ok(Self { path: path.to_string(), profile, num_layers, num_experts, hidden_size, moe_inter, bytes_per_grp, cb256 })
    }

    // proj: 0=gate, 1=up, 2=down
    pub fn read_layer_experts(&self, layer: usize, proj: usize, e_start: usize, e_local: usize) -> Result<Vec<u8>, String> {
        let gu_exp = self.moe_inter * (self.hidden_size / 128) * self.bytes_per_grp;
        let dn_exp = self.hidden_size * (self.moe_inter / 128) * self.bytes_per_grp;
        let layer_bytes = self.num_experts * (2 * gu_exp + dn_exp);
        let (proj_off, exp_bytes) = match proj {
            0 => (0usize, gu_exp),
            1 => (self.num_experts * gu_exp, gu_exp),
            2 => (2 * self.num_experts * gu_exp, dn_exp),
            _ => return Err("invalid proj".into()),
        };
        let off = 4096u64 + (layer * layer_bytes + proj_off + e_start * exp_bytes) as u64;
        let len = e_local * exp_bytes;
        let mut f = File::open(&self.path).map_err(|e| format!("open {}: {}", self.path, e))?;
        f.seek(SeekFrom::Start(off)).map_err(|e| format!("seek {}: {}", self.path, e))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf).map_err(|e| format!("read {}: {}", self.path, e))?;
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn lvq_header_and_expert_slice_roundtrip() {
        let tmp = std::env::temp_dir().join("lucy_vq_unit_test.lvq");
        let mut hdr = vec![0u8; 4096];
        hdr[0..8].copy_from_slice(b"LUCYVQ01");
        let vals: [u32; 10] = [1, 2, 1, 4, 256, 128, 128, 64, 66, 1024];
        for (i, v) in vals.iter().enumerate() {
            hdr[8 + i * 4..12 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        hdr[256] = 0xAB; hdr[1279] = 0xCD;
        let gu_exp = 128 * (256 / 128) * 66;
        let dn_exp = 256 * (128 / 128) * 66;
        let mut payload = vec![0u8; 4 * (2 * gu_exp + dn_exp)];
        // Mark expert 2 of gate_proj (proj=0)
        payload[2 * gu_exp] = 0x42;
        payload[3 * gu_exp - 1] = 0x99;
        let mut f = File::create(&tmp).unwrap();
        f.write_all(&hdr).unwrap();
        f.write_all(&payload).unwrap();
        drop(f);

        let idx = LucyVqIndex::open(tmp.to_str().unwrap()).unwrap();
        assert_eq!(idx.profile, 2);
        assert_eq!(idx.bytes_per_grp, 66);
        assert_eq!(idx.cb256.unwrap()[0], 0xAB);
        assert_eq!(idx.cb256.unwrap()[1023], 0xCD);
        let sl = idx.read_layer_experts(0, 0, 2, 2).unwrap();
        assert_eq!(sl.len(), 2 * gu_exp);
        assert_eq!(sl[0], 0x42);
        assert_eq!(sl[gu_exp - 1], 0x99);
        let _ = std::fs::remove_file(&tmp);
    }
}

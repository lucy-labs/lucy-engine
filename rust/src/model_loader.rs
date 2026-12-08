//! 실제 모델 폴더(`./models/qwen-27b-nvfp4`, `./models/qwen4-moe-awq-g32` 등)의 다중 `.safetensors` 샤드를 색인·매핑하는 순수 러스트 로더.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use crate::safetensors::{SafetensorsIndex, TensorMeta};

#[derive(Debug, Clone)]
pub struct ShardedTensorRef {
    pub shard_path: PathBuf,
    pub meta: TensorMeta,
}

#[derive(Debug, Clone)]
pub struct ModelWeightMap {
    pub model_dir: PathBuf,
    pub shard_count: usize,
    pub tensors: BTreeMap<String, ShardedTensorRef>,
}

impl ModelWeightMap {
    pub fn load_dir<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let dir = dir.as_ref();
        let mut shards: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(dir).map_err(|e| format!("read_dir {}: {}", dir.display(), e))? {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                shards.push(p);
            }
        }
        shards.sort();
        if shards.is_empty() {
            return Err(format!("no .safetensors shards in {}", dir.display()));
        }
        let mut tensors = BTreeMap::new();
        for sp in &shards {
            let idx = SafetensorsIndex::from_file(sp)?;
            for (name, meta) in idx.tensors {
                tensors.insert(name, ShardedTensorRef { shard_path: sp.clone(), meta });
            }
        }
        Ok(Self { model_dir: dir.to_path_buf(), shard_count: shards.len(), tensors })
    }

    pub fn total_weight_bytes(&self) -> usize {
        self.tensors.values().map(|t| t.meta.data_end - t.meta.data_start).sum()
    }

    pub fn layer_tensor_count(&self, layer_idx: usize) -> usize {
        let prefix = format!("model.layers.{}.", layer_idx);
        self.tensors.keys().filter(|k| k.starts_with(&prefix)).count()
    }
}

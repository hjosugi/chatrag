//! Local text embeddings.
//!
//! The model runs on the CPU through ONNX Runtime. The model files are
//! downloaded from Hugging Face on first use and cached on disk.
//! After that no network is needed.

use anyhow::Result;
use std::path::Path;

/// Default model. It is multilingual and handles Japanese and English.
pub const DEFAULT_MODEL: &str = "MultilingualE5Small";

/// Chunks shorter than this are not embedded. They carry too little
/// meaning ("ok", "thanks") and only add noise to semantic search.
pub const MIN_EMBED_CHARS: usize = 16;

pub fn vec_to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

pub fn blob_to_vec(b: &[u8], out: &mut Vec<f32>) {
    out.extend(
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
    );
}

#[cfg_attr(not(feature = "embed"), allow(dead_code))]
fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
}

#[cfg(feature = "embed")]
pub struct Embedder {
    model: fastembed::TextEmbedding,
    /// E5 models expect a "query: " or "passage: " prefix on the input.
    e5_prefix: bool,
}

#[cfg(feature = "embed")]
impl Embedder {
    pub fn new(model_name: &str, cache_dir: &Path, show_progress: bool) -> Result<Self> {
        use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
        let model: EmbeddingModel = model_name
            .parse()
            .map_err(|e: String| anyhow::anyhow!("{e}. See the fastembed model list."))?;
        std::fs::create_dir_all(cache_dir)?;
        let options = TextInitOptions::new(model)
            .with_cache_dir(cache_dir.to_path_buf())
            .with_show_download_progress(show_progress);
        let model = TextEmbedding::try_new(options)
            .map_err(|e| anyhow::anyhow!("cannot load embedding model {model_name}: {e}"))?;
        Ok(Self {
            model,
            e5_prefix: model_name.to_ascii_lowercase().contains("e5"),
        })
    }

    fn run(&mut self, inputs: Vec<String>, batch: usize) -> Result<Vec<Vec<f32>>> {
        let mut vecs = self
            .model
            .embed(inputs, Some(batch))
            .map_err(|e| anyhow::anyhow!("embedding failed: {e}"))?;
        vecs.iter_mut().for_each(|v| l2_normalize(v));
        Ok(vecs)
    }

    /// Embed stored text.
    pub fn embed_passages(&mut self, texts: &[String], batch: usize) -> Result<Vec<Vec<f32>>> {
        let prefix = if self.e5_prefix { "passage: " } else { "" };
        self.run(
            texts.iter().map(|t| format!("{prefix}{t}")).collect(),
            batch,
        )
    }

    /// Embed a search query.
    pub fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
        let prefix = if self.e5_prefix { "query: " } else { "" };
        let mut vecs = self.run(vec![format!("{prefix}{query}")], 1)?;
        vecs.pop()
            .ok_or_else(|| anyhow::anyhow!("model returned no vector"))
    }
}

/// Stand-in for builds without the "embed" feature.
#[cfg(not(feature = "embed"))]
pub struct Embedder;

#[cfg(not(feature = "embed"))]
impl Embedder {
    pub fn new(_model_name: &str, _cache_dir: &Path, _show_progress: bool) -> Result<Self> {
        anyhow::bail!("this binary was built without the \"embed\" feature")
    }

    pub fn embed_passages(&mut self, _texts: &[String], _batch: usize) -> Result<Vec<Vec<f32>>> {
        anyhow::bail!("this binary was built without the \"embed\" feature")
    }

    pub fn embed_query(&mut self, _query: &str) -> Result<Vec<f32>> {
        anyhow::bail!("this binary was built without the \"embed\" feature")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_round_trip() {
        let v = vec![0.5f32, -1.25, 3.0];
        let mut back = Vec::new();
        blob_to_vec(&vec_to_blob(&v), &mut back);
        assert_eq!(v, back);
    }

    #[test]
    fn normalize_gives_unit_length() {
        let mut v = vec![3.0f32, 4.0];
        l2_normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
    }
}

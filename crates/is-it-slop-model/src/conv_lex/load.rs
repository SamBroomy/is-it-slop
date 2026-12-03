//! Loading a `PyTorch` state dict into [`ConvLex`](super::ConvLex).

use burn::{
    store::{ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore},
    tensor::Device,
};

use super::{ConvLex, ConvLexConfig};

/// A `PyTorch` state dict that does not fit the configured network.
#[derive(Debug, thiserror::Error)]
pub enum ConvLexLoadError {
    /// The safetensors bytes could not be read or a tensor had the wrong shape.
    #[error("reading the weights failed: {0}")]
    Read(String),
    /// The network has parameters the state dict does not hold.
    #[error("the weights lack {} tensors, such as {:?}", .0.len(), .0.first())]
    Missing(Vec<String>),
    /// The state dict holds tensors the network has no parameter for.
    #[error("the weights hold {} unexpected tensors, such as {:?}", .0.len(), .0.first())]
    Unexpected(Vec<String>),
}

impl ConvLexConfig {
    /// Build the network and load `safetensors`, a `PyTorch` `state_dict` saved as safetensors.
    ///
    /// Keys are the `PyTorch` module paths (`blocks.0.dw.weight`), which this network mirrors.
    /// Linear weights are transposed (`PyTorch` stores `[out, in]`) and layer norm
    /// `weight`/`bias` become `gamma`/`beta`. Every tensor must be used and every parameter
    /// filled; a state dict with a `pos_head` needs a config with [`Self::pos_head`] set, and
    /// vice versa.
    ///
    /// # Errors
    ///
    /// Returns [`ConvLexLoadError`] if the bytes are not safetensors, a tensor's shape differs
    /// from the network's, or the state dict and the network disagree on which parameters exist.
    pub fn load_pytorch(
        &self,
        safetensors: &[u8],
        device: &Device,
    ) -> Result<ConvLex, ConvLexLoadError> {
        let mut model = self.init(device);
        // Partial loading lets the store report absent tensors in its result; they are rejected
        // below, with the paths, rather than as an opaque store error.
        let mut store = SafetensorsStore::from_bytes(Some(safetensors.to_vec()))
            .with_from_adapter(PyTorchToBurnAdapter)
            .allow_partial(true);
        let result = model
            .load_from(&mut store)
            .map_err(|e| ConvLexLoadError::Read(e.to_string()))?;
        if let Some(error) = result.errors.first() {
            return Err(ConvLexLoadError::Read(error.to_string()));
        }
        if !result.missing.is_empty() {
            return Err(ConvLexLoadError::Missing(
                result.missing.into_iter().map(|(path, _)| path).collect(),
            ));
        }
        if !result.unused.is_empty() {
            return Err(ConvLexLoadError::Unexpected(result.unused));
        }
        Ok(model)
    }
}

//! Loading a `PyTorch` state dict into [`ConvLex`].

use burn::{
    store::{
        ApplyError, FloatCastAdapter, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter,
        SafetensorsStore,
    },
    tensor::{DType, Device, FloatDType},
};

use super::{ConvLex, ConvLexConfig};

/// A `PyTorch` state dict that does not fit the configured network.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ConvLexLoadError {
    /// The bytes could not be read as a safetensors file.
    #[error("the weights could not be read as safetensors")]
    Unreadable(#[source] Box<dyn std::error::Error + Send + Sync>),
    /// A tensor's shape differs from the network's parameter.
    #[error("tensor `{path}` has shape {found:?}, but the network expects {expected:?}")]
    ShapeMismatch {
        /// The tensor's path in the network.
        path: String,
        /// The network's shape.
        expected: Vec<usize>,
        /// The state dict's shape.
        found: Vec<usize>,
    },
    /// A tensor's element type differs from the network's parameter.
    #[error("tensor `{path}` has type {found}, but the network expects {expected}")]
    DTypeMismatch {
        /// The tensor's path in the network.
        path: String,
        /// The network's element type.
        expected: String,
        /// The state dict's element type.
        found: String,
    },
    /// A tensor could not be converted to the network's layout or read.
    #[error("tensor `{path}` could not be loaded: {message}")]
    Tensor {
        /// The tensor's path in the network.
        path: String,
        /// What went wrong.
        message: String,
    },
    /// The network has parameters the state dict does not hold.
    #[error("the weights lack {} tensors, such as `{}`", .0.len(), first(.0))]
    Missing(Vec<String>),
    /// The state dict holds tensors the network has no parameter for.
    #[error("the weights hold {} unexpected tensors, such as `{}`", .0.len(), first(.0))]
    Unexpected(Vec<String>),
}

fn first(names: &[String]) -> &str {
    names.first().map_or("", String::as_str)
}

impl ConvLexLoadError {
    fn from_apply(error: ApplyError) -> Self {
        match error {
            ApplyError::ShapeMismatch {
                path,
                expected,
                found,
            } => Self::ShapeMismatch {
                path,
                expected: expected.to_vec(),
                found: found.to_vec(),
            },
            ApplyError::DTypeMismatch {
                path,
                expected,
                found,
            } => Self::DTypeMismatch {
                path,
                expected: format!("{expected:?}"),
                found: format!("{found:?}"),
            },
            ApplyError::AdapterError { path, message }
            | ApplyError::LoadError { path, message } => Self::Tensor { path, message },
        }
    }
}

impl ConvLexConfig {
    /// Build the network and load `safetensors`, a `PyTorch` `state_dict` saved as safetensors.
    /// Half-precision files are widened to f32 on load.
    ///
    /// Keys are the `PyTorch` module paths (`blocks.0.dw.weight`), which this network mirrors.
    /// Linear weights are transposed (`PyTorch` stores `[out, in]`) and layer norm
    /// `weight`/`bias` become `gamma`/`beta`. Every tensor must be used and every parameter
    /// filled.
    ///
    /// # Errors
    ///
    /// Returns [`ConvLexLoadError`] if the bytes are not safetensors, a tensor's shape or type
    /// differs from the network's, or the state dict and the network disagree on which parameters
    /// exist.
    pub fn load_pytorch(
        &self,
        safetensors: &[u8],
        device: &Device,
    ) -> Result<ConvLex, ConvLexLoadError> {
        self.load_pytorch_with_dtype(safetensors, device, FloatDType::F32)
    }

    /// Like [`load_pytorch`](Self::load_pytorch), casting floating-point weights to `dtype`
    /// (`F32`, `F16`, or `BF16`) so the network runs in that precision on `device`.
    ///
    /// # Errors
    ///
    /// Returns [`ConvLexLoadError`] if the bytes are not safetensors, a tensor's shape or type
    /// differs from the network's, or the state dict and the network disagree on which parameters
    /// exist.
    pub fn load_pytorch_with_dtype(
        &self,
        safetensors: &[u8],
        device: &Device,
        dtype: FloatDType,
    ) -> Result<ConvLex, ConvLexLoadError> {
        let mut model = self.init(device);
        // The store flattens its findings into one message unless told not to. Partial loading
        // and no validation hand back the structured result instead, and every entry of it is
        // rejected below as a typed error.
        let mut store = SafetensorsStore::from_bytes(Some(safetensors.to_vec()))
            .with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(DType::from(dtype))))
            .allow_partial(true)
            .validate(false);
        let result = model
            .load_from(&mut store)
            .map_err(|error| ConvLexLoadError::Unreadable(Box::new(error)))?;
        if let Some(error) = result.errors.into_iter().next() {
            return Err(ConvLexLoadError::from_apply(error));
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

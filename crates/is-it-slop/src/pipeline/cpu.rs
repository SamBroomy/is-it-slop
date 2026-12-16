//! Scheduling on Flex, the pure-Rust CPU backend.
//!
//! A CPU forward runs on one thread and costs linear in chunk slots, so putting documents together
//! in a pass only adds padding, while independent passes on rayon's pool scale with cores. On the
//! real-corpus bench (`just inference::bench`, 512 documents) one document per pass with
//! concurrency was the best setting and batching degraded monotonically: 3424 docs/s against 441
//! at 64 per pass.

use super::{Concurrency, Strategy, schedule::docs};

/// One document per forward pass, passes concurrent.
pub(crate) const STRATEGY: Strategy = Strategy::new(docs(1), Concurrency::Concurrent);

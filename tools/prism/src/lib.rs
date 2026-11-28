//! Bounded, byte-exact sharing of immutable CPU `LoRA` B vectors.
//!
//! The safe policy stores caller-owned tensor identities without dereferencing
//! them. Signed zeroes and NaN payloads are compared as bytes, without
//! arithmetic.

#![forbid(unsafe_code)]

mod pool;

pub use pool::{Layout, MAX_CACHE_BYTES, MAX_ENTRIES, MAX_TENSOR_BYTES, Pool};

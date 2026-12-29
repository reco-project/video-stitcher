//! Image preprocessing primitives shared across CPU and GPU inference backends.

pub mod cpu;
pub mod geometry;

pub use cpu::CpuPreprocessor;
pub use geometry::{ImageTransform, NormalizeMode, ResizeMode};

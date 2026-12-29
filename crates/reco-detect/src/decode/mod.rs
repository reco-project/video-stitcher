//! Pure-Rust model head decoders (zero runtime or GPU dependencies).

pub mod rf_detr;
pub mod yolo;

pub use rf_detr::{RfDetrConfig, RfDetrDecoder};
pub use yolo::{
    YoloBoxFormat, YoloEndToEndDecoder, YoloRawLayout, YoloRawNmsConfig, YoloRawNmsDecoder,
};

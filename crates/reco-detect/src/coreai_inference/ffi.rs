//! Raw C ABI declarations matching `csrc/coreai_bridge.h`.

use std::ffi::{c_char, c_void};

#[repr(C)]
pub(super) struct RecoCoreAiTensorDesc {
    pub name: *const c_char,
    pub dtype: i32,
    pub rank: usize,
    pub shape: *const i64,
}

#[repr(C)]
pub(super) struct RecoCoreAiTensorInput {
    pub name: *const c_char,
    pub dtype: i32,
    pub rank: usize,
    pub shape: *const i64,
    pub data: *const c_void,
    pub byte_len: usize,
}

#[repr(C)]
pub(super) struct RecoCoreAiTensorOutput {
    pub name: *mut c_char,
    pub dtype: i32,
    pub rank: usize,
    pub shape: *mut i64,
    pub data: *mut c_void,
    pub byte_len: usize,
}

unsafe extern "C" {
    pub(super) fn reco_coreai_is_available() -> i32;
    pub(super) fn reco_coreai_load(
        model_path: *const c_char,
        function_name: *const c_char,
        compute_units: i32,
        out_error: *mut *mut c_char,
    ) -> *mut c_void;
    pub(super) fn reco_coreai_input_count(handle: *const c_void) -> usize;
    pub(super) fn reco_coreai_output_count(handle: *const c_void) -> usize;
    pub(super) fn reco_coreai_input_desc(
        handle: *const c_void,
        index: usize,
        out_desc: *mut RecoCoreAiTensorDesc,
    ) -> i32;
    pub(super) fn reco_coreai_output_desc(
        handle: *const c_void,
        index: usize,
        out_desc: *mut RecoCoreAiTensorDesc,
    ) -> i32;
    pub(super) fn reco_coreai_run(
        handle: *mut c_void,
        inputs: *const RecoCoreAiTensorInput,
        input_count: usize,
        out_outputs: *mut *mut RecoCoreAiTensorOutput,
        out_count: *mut usize,
        out_error: *mut *mut c_char,
    ) -> i32;
    pub(super) fn reco_coreai_free_outputs(outputs: *mut RecoCoreAiTensorOutput, count: usize);
    pub(super) fn reco_coreai_destroy(handle: *mut c_void);
    pub(super) fn reco_coreai_free_string(s: *mut c_char);
}

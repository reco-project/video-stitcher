#ifndef RECO_COREAI_BRIDGE_H
#define RECO_COREAI_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Stable tensor dtype codes shared with `crates/reco-detect/src/coreai_inference.rs`.
// 0 = F32, 1 = F16, 2 = U8, 3 = I32, 4 = I64, 5 = I8.
typedef enum RecoCoreAiDType {
    RECO_COREAI_DTYPE_F32 = 0,
    RECO_COREAI_DTYPE_F16 = 1,
    RECO_COREAI_DTYPE_U8  = 2,
    RECO_COREAI_DTYPE_I32 = 3,
    RECO_COREAI_DTYPE_I64 = 4,
    RECO_COREAI_DTYPE_I8  = 5,
} RecoCoreAiDType;

// Compute-unit routing preference passed at model specialization/load time.
// 0 = All, 1 = CpuAndNeuralEngine, 2 = CpuAndGpu, 3 = CpuOnly.
typedef enum RecoCoreAiComputeUnits {
    RECO_COREAI_COMPUTE_ALL = 0,
    RECO_COREAI_COMPUTE_CPU_AND_ANE = 1,
    RECO_COREAI_COMPUTE_CPU_AND_GPU = 2,
    RECO_COREAI_COMPUTE_CPU_ONLY = 3,
} RecoCoreAiComputeUnits;

typedef struct RecoCoreAiTensorDesc {
    const char *name;      // NUL-terminated UTF-8 owned by the handle.
    int32_t dtype;         // RecoCoreAiDType.
    size_t rank;           // Number of entries in `shape`.
    const int64_t *shape;  // Owned by the handle; -1 denotes a dynamic dimension.
} RecoCoreAiTensorDesc;

typedef struct RecoCoreAiTensorInput {
    const char *name;      // NUL-terminated UTF-8 input tensor name.
    int32_t dtype;         // RecoCoreAiDType.
    size_t rank;           // Number of dimensions in `shape`.
    const int64_t *shape;  // Non-negative dimension extents.
    const void *data;      // Tightly packed row-major host bytes (may be NULL when byte_len == 0).
    size_t byte_len;       // Exact byte length of `data`.
} RecoCoreAiTensorInput;

typedef struct RecoCoreAiTensorOutput {
    char *name;            // Heap-allocated UTF-8 string freed by `reco_coreai_free_outputs`.
    int32_t dtype;         // RecoCoreAiDType.
    size_t rank;           // Number of dimensions in `shape`.
    int64_t *shape;        // Heap-allocated extents freed by `reco_coreai_free_outputs`.
    void *data;            // Heap-allocated tightly packed row-major bytes.
    size_t byte_len;       // Exact byte length of `data`.
} RecoCoreAiTensorOutput;

// Returns 1 when built with the CoreAI SDK and running on macOS 27+ / iOS 27+, else 0.
int32_t reco_coreai_is_available(void);

// Loads an `.aimodel` or `.aimodelc` bundle and binds `function_name` (defaults to "main").
// Returns an opaque handle on success, or NULL on failure with `*out_error` populated
// (caller frees `*out_error` via `reco_coreai_free_string`).
void *reco_coreai_load(
    const char *model_path,
    const char *function_name,
    int32_t compute_units,
    char **out_error
);

size_t reco_coreai_input_count(const void *handle);
size_t reco_coreai_output_count(const void *handle);

// Populates `*out_desc` for input/output `index`. Returns 1 on success, 0 if out of range.
int32_t reco_coreai_input_desc(
    const void *handle,
    size_t index,
    RecoCoreAiTensorDesc *out_desc
);
int32_t reco_coreai_output_desc(
    const void *handle,
    size_t index,
    RecoCoreAiTensorDesc *out_desc
);

// Runs inference synchronously by bridging Core AI's async `InferenceFunction` onto a
// detached task while waiting on the calling Rust OS thread.
// Returns 1 on success (caller frees `*out_outputs` via `reco_coreai_free_outputs`),
// or 0 on failure (caller frees `*out_error` via `reco_coreai_free_string`).
int32_t reco_coreai_run(
    void *handle,
    const RecoCoreAiTensorInput *inputs,
    size_t input_count,
    RecoCoreAiTensorOutput **out_outputs,
    size_t *out_count,
    char **out_error
);

void reco_coreai_free_outputs(RecoCoreAiTensorOutput *outputs, size_t count);
void reco_coreai_destroy(void *handle);
void reco_coreai_free_string(char *s);

#ifdef __cplusplus
}
#endif

#endif

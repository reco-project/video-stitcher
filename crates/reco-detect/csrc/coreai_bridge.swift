import Darwin.C
import Dispatch
import Foundation

#if canImport(CoreAI)
import CoreAI
#endif

private final class SendableBox<T>: @unchecked Sendable {
    var value: T
    init(_ value: T) {
        self.value = value
    }
}

private struct SendableCOutputs: @unchecked Sendable {
    let ptr: UnsafeMutablePointer<RecoCoreAiTensorOutput>?
    let count: Int
}

private func writeCError(_ outError: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?, _ message: String) {
    guard let outError else { return }
    outError.pointee = message.withCString { strdup($0) }
}

private final class OwnedTensorDesc {
    let nameStr: String
    let nameC: UnsafeMutablePointer<CChar>
    let dtype: Int32
    let rank: Int
    let shapeBuf: UnsafeMutablePointer<Int64>?

    init(name: String, dtype: Int32, shape: [Int64]) {
        self.nameStr = name
        self.nameC = name.withCString { strdup($0) }
        self.dtype = dtype
        self.rank = shape.count
        if shape.isEmpty {
            self.shapeBuf = nil
        } else {
            let buf = UnsafeMutablePointer<Int64>.allocate(capacity: shape.count)
            for (i, d) in shape.enumerated() {
                (buf + i).initialize(to: d)
            }
            self.shapeBuf = buf
        }
    }

    deinit {
        free(nameC)
        shapeBuf?.deallocate()
    }

    func toCDesc() -> RecoCoreAiTensorDesc {
        RecoCoreAiTensorDesc(
            name: UnsafePointer(nameC),
            dtype: dtype,
            rank: rank,
            shape: shapeBuf.map { UnsafePointer($0) }
        )
    }
}

#if canImport(CoreAI)
@available(macOS 27, iOS 27, *)
private final class CoreAiSessionBox: @unchecked Sendable {
    let model: AIModel
    let function: InferenceFunction
    let inputs: [OwnedTensorDesc]
    let outputs: [OwnedTensorDesc]

    init(
        model: AIModel,
        function: InferenceFunction,
        inputs: [OwnedTensorDesc],
        outputs: [OwnedTensorDesc]
    ) {
        self.model = model
        self.function = function
        self.inputs = inputs
        self.outputs = outputs
    }
}

@available(macOS 27, iOS 27, *)
private func scalarTypeToCode(_ ty: NDArray.ScalarType) -> Int32? {
    switch ty {
    case .float32:
        return Int32(RECO_COREAI_DTYPE_F32.rawValue)
    case .float16:
        return Int32(RECO_COREAI_DTYPE_F16.rawValue)
    case .uint8:
        return Int32(RECO_COREAI_DTYPE_U8.rawValue)
    case .int8:
        return Int32(RECO_COREAI_DTYPE_I8.rawValue)
    case .int32:
        return Int32(RECO_COREAI_DTYPE_I32.rawValue)
    case .int64:
        return Int32(RECO_COREAI_DTYPE_I64.rawValue)
    default:
        return nil
    }
}

@available(macOS 27, iOS 27, *)
private func codeToScalarType(_ code: Int32) -> (NDArray.ScalarType, Int)? {
    switch code {
    case Int32(RECO_COREAI_DTYPE_F32.rawValue):
        return (.float32, MemoryLayout<Float>.size)
    case Int32(RECO_COREAI_DTYPE_F16.rawValue):
        return (.float16, 2)
    case Int32(RECO_COREAI_DTYPE_U8.rawValue):
        return (.uint8, MemoryLayout<UInt8>.size)
    case Int32(RECO_COREAI_DTYPE_I8.rawValue):
        return (.int8, MemoryLayout<Int8>.size)
    case Int32(RECO_COREAI_DTYPE_I32.rawValue):
        return (.int32, MemoryLayout<Int32>.size)
    case Int32(RECO_COREAI_DTYPE_I64.rawValue):
        return (.int64, MemoryLayout<Int64>.size)
    default:
        return nil
    }
}

private enum CoreAiBridgeError: LocalizedError {
    case message(String)
    var errorDescription: String? {
        switch self {
        case .message(let m): return m
        }
    }
}

@available(macOS 27, iOS 27, *)
private func checkedElementCount(_ shape: [Int]) throws -> Int {
    var count = 1
    for dim in shape {
        if dim < 0 {
            throw CoreAiBridgeError.message("negative tensor dimension \(dim)")
        }
        let (next, overflow) = count.multipliedReportingOverflow(by: dim)
        if overflow {
            throw CoreAiBridgeError.message("tensor element count overflow for shape \(shape)")
        }
        count = next
    }
    return count
}

@available(macOS 27, iOS 27, *)
private func writeTypedInput<T: BitwiseCopyable>(
    into array: inout NDArray,
    as type: T.Type,
    rawPtr: UnsafeRawPointer?,
    count: Int
) throws {
    if count == 0 {
        return
    }
    guard let rawPtr else {
        throw CoreAiBridgeError.message("null data pointer for non-empty Core AI tensor input")
    }
    let view = array.mutableView(as: type)
    guard var span = view.contiguousElements else {
        throw CoreAiBridgeError.message("freshly allocated Core AI NDArray is not contiguous")
    }
    let elemSize = MemoryLayout<T>.stride
    for i in 0..<count {
        span[i] = rawPtr.loadUnaligned(fromByteOffset: i * elemSize, as: type)
    }
}

@available(macOS 27, iOS 27, *)
private func buildInputNDArray(_ input: RecoCoreAiTensorInput) throws -> (String, NDArray) {
    guard let namePtr = input.name else {
        throw CoreAiBridgeError.message("null input tensor name")
    }
    let name = String(cString: namePtr)
    guard let (scalarType, elemSize) = codeToScalarType(input.dtype) else {
        throw CoreAiBridgeError.message("unsupported Core AI input dtype code \(input.dtype) for '\(name)'")
    }

    var shape: [Int] = []
    shape.reserveCapacity(input.rank)
    if input.rank > 0 {
        guard let shapePtr = input.shape else {
            throw CoreAiBridgeError.message("null shape pointer for Core AI input '\(name)'")
        }
        for i in 0..<input.rank {
            let dim64 = shapePtr[i]
            guard dim64 >= 0, let dim = Int(exactly: dim64) else {
                throw CoreAiBridgeError.message("invalid dimension \(dim64) for Core AI input '\(name)'")
            }
            shape.append(dim)
        }
    }

    let elemCount = try checkedElementCount(shape)
    let (expectedBytes, overflow) = elemCount.multipliedReportingOverflow(by: elemSize)
    if overflow || expectedBytes != input.byte_len {
        throw CoreAiBridgeError.message(
            "Core AI input '\(name)' byte length mismatch: expected \(expectedBytes), got \(input.byte_len)"
        )
    }

    var array = NDArray(shape: shape, scalarType: scalarType)
    switch input.dtype {
    case Int32(RECO_COREAI_DTYPE_F32.rawValue):
        try writeTypedInput(into: &array, as: Float.self, rawPtr: input.data, count: elemCount)
    case Int32(RECO_COREAI_DTYPE_F16.rawValue):
        #if arch(arm64)
        try writeTypedInput(into: &array, as: Float16.self, rawPtr: input.data, count: elemCount)
        #else
        throw CoreAiBridgeError.message("Core AI Float16 tensors require Apple Silicon (arm64)")
        #endif
    case Int32(RECO_COREAI_DTYPE_U8.rawValue):
        try writeTypedInput(into: &array, as: UInt8.self, rawPtr: input.data, count: elemCount)
    case Int32(RECO_COREAI_DTYPE_I8.rawValue):
        try writeTypedInput(into: &array, as: Int8.self, rawPtr: input.data, count: elemCount)
    case Int32(RECO_COREAI_DTYPE_I32.rawValue):
        try writeTypedInput(into: &array, as: Int32.self, rawPtr: input.data, count: elemCount)
    case Int32(RECO_COREAI_DTYPE_I64.rawValue):
        try writeTypedInput(into: &array, as: Int64.self, rawPtr: input.data, count: elemCount)
    default:
        throw CoreAiBridgeError.message("unsupported Core AI dtype code \(input.dtype)")
    }
    return (name, array)
}

@available(macOS 27, iOS 27, *)
private func copyTypedOutput<T: BitwiseCopyable>(
    from array: NDArray,
    as type: T.Type,
    elemCount: Int
) throws -> (UnsafeMutableRawPointer?, Int) {
    let elemSize = MemoryLayout<T>.stride
    let (byteLen, overflow) = elemCount.multipliedReportingOverflow(by: elemSize)
    if overflow {
        throw CoreAiBridgeError.message("Core AI output byte length overflow")
    }
    if byteLen == 0 {
        return (nil, 0)
    }
    let view = array.view(as: type)
    // `InferenceFunction.run(inputs:)` without pre-allocated output views returns contiguous arrays.
    guard let span = view.contiguousElements else {
        throw CoreAiBridgeError.message("Core AI output NDArray is unexpectedly non-contiguous")
    }
    guard let dstRaw = malloc(byteLen) else {
        throw CoreAiBridgeError.message("failed to allocate \(byteLen) bytes for Core AI output")
    }
    let dst = dstRaw.bindMemory(to: T.self, capacity: elemCount)
    for i in 0..<elemCount {
        (dst + i).initialize(to: span[i])
    }
    return (dstRaw, byteLen)
}

@available(macOS 27, iOS 27, *)
private func extractOutputNDArray(_ name: String, _ array: NDArray) throws -> RecoCoreAiTensorOutput {
    guard let dtypeCode = scalarTypeToCode(array.scalarType) else {
        throw CoreAiBridgeError.message(
            "unsupported Core AI output scalar type \(array.scalarType) for '\(name)'"
        )
    }
    let shape = array.shape
    let elemCount = try checkedElementCount(shape)

    let (dataPtr, byteLen): (UnsafeMutableRawPointer?, Int)
    switch dtypeCode {
    case Int32(RECO_COREAI_DTYPE_F32.rawValue):
        (dataPtr, byteLen) = try copyTypedOutput(from: array, as: Float.self, elemCount: elemCount)
    case Int32(RECO_COREAI_DTYPE_F16.rawValue):
        #if arch(arm64)
        (dataPtr, byteLen) = try copyTypedOutput(from: array, as: Float16.self, elemCount: elemCount)
        #else
        throw CoreAiBridgeError.message("Core AI Float16 outputs require Apple Silicon (arm64)")
        #endif
    case Int32(RECO_COREAI_DTYPE_U8.rawValue):
        (dataPtr, byteLen) = try copyTypedOutput(from: array, as: UInt8.self, elemCount: elemCount)
    case Int32(RECO_COREAI_DTYPE_I8.rawValue):
        (dataPtr, byteLen) = try copyTypedOutput(from: array, as: Int8.self, elemCount: elemCount)
    case Int32(RECO_COREAI_DTYPE_I32.rawValue):
        (dataPtr, byteLen) = try copyTypedOutput(from: array, as: Int32.self, elemCount: elemCount)
    case Int32(RECO_COREAI_DTYPE_I64.rawValue):
        (dataPtr, byteLen) = try copyTypedOutput(from: array, as: Int64.self, elemCount: elemCount)
    default:
        throw CoreAiBridgeError.message("unsupported Core AI output dtype code \(dtypeCode)")
    }

    guard let nameC = name.withCString({ strdup($0) }) else {
        free(dataPtr)
        throw CoreAiBridgeError.message("failed to allocate output name string")
    }
    var shapeC: UnsafeMutablePointer<Int64>? = nil
    if !shape.isEmpty {
        guard let rawShape = malloc(shape.count * MemoryLayout<Int64>.stride) else {
            free(nameC)
            free(dataPtr)
            throw CoreAiBridgeError.message("failed to allocate output shape array")
        }
        let typed = rawShape.bindMemory(to: Int64.self, capacity: shape.count)
        for (i, d) in shape.enumerated() {
            (typed + i).initialize(to: Int64(d))
        }
        shapeC = typed
    }

    return RecoCoreAiTensorOutput(
        name: nameC,
        dtype: dtypeCode,
        rank: shape.count,
        shape: shapeC,
        data: dataPtr,
        byte_len: byteLen
    )
}

@available(macOS 27, iOS 27, *)
private func runBlockingOnDetachedTask<T: Sendable>(
    _ body: @escaping @Sendable () async throws -> T
) throws -> T {
    // Callers are Rust OS threads, never Swift cooperative executor threads,
    // so waiting on this semaphore cannot starve the Swift cooperative pool.
    let sem = DispatchSemaphore(value: 0)
    let box = SendableBox<Result<T, Error>?>(nil)
    Task.detached {
        do {
            let result = try await body()
            box.value = .success(result)
        } catch {
            box.value = .failure(error)
        }
        sem.signal()
    }
    sem.wait()
    guard let result = box.value else {
        throw CoreAiBridgeError.message("Core AI detached task completed without result")
    }
    return try result.get()
}

@available(macOS 27, iOS 27, *)
private func parseDescriptorList(
    names: [String],
    lookup: (String) -> InferenceValue.Descriptor?
) throws -> [OwnedTensorDesc] {
    var out: [OwnedTensorDesc] = []
    out.reserveCapacity(names.count)
    for name in names {
        guard let desc = lookup(name) else {
            throw CoreAiBridgeError.message("missing Core AI descriptor for '\(name)'")
        }
        guard case .ndArray(let td) = desc else {
            throw CoreAiBridgeError.message(
                "Core AI binding '\(name)' is not an NDArray (only tensor bindings are supported)"
            )
        }
        guard let dtypeCode = scalarTypeToCode(td.scalarType) else {
            throw CoreAiBridgeError.message(
                "unsupported Core AI scalar type \(td.scalarType) on binding '\(name)'"
            )
        }
        let shape = td.shape.map { Int64($0) }
        out.append(OwnedTensorDesc(name: name, dtype: dtypeCode, shape: shape))
    }
    return out
}
#endif

// MARK: - Internal C-ABI implementations

private func implIsAvailable() -> Int32 {
    #if canImport(CoreAI)
    if #available(macOS 27, iOS 27, *) {
        return 1
    }
    #endif
    return 0
}

private func implLoad(
    _ modelPath: UnsafePointer<CChar>?,
    _ functionName: UnsafePointer<CChar>?,
    _ computeUnits: Int32,
    _ outError: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    #if canImport(CoreAI)
    if #available(macOS 27, iOS 27, *) {
        guard let modelPath else {
            writeCError(outError, "Core AI model path is null")
            return nil
        }
        let pathStr = String(cString: modelPath)
        let fnName: String
        if let functionName {
            let s = String(cString: functionName)
            fnName = s.isEmpty ? "main" : s
        } else {
            fnName = "main"
        }
        let url = URL(fileURLWithPath: pathStr)

        do {
            let model: AIModel = try runBlockingOnDetachedTask {
                switch computeUnits {
                case Int32(RECO_COREAI_COMPUTE_CPU_AND_ANE.rawValue):
                    return try await AIModel(
                        contentsOf: url,
                        options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
                    )
                case Int32(RECO_COREAI_COMPUTE_CPU_AND_GPU.rawValue):
                    return try await AIModel(
                        contentsOf: url,
                        options: SpecializationOptions(preferredComputeUnitKind: .gpu)
                    )
                case Int32(RECO_COREAI_COMPUTE_CPU_ONLY.rawValue):
                    return try await AIModel(
                        contentsOf: url,
                        options: .cpuOnly
                    )
                default:
                    return try await AIModel(contentsOf: url)
                }
            }
            guard let function = try model.loadFunction(named: fnName) else {
                writeCError(outError, "Core AI model '\(pathStr)' has no function named '\(fnName)'")
                return nil
            }
            let fnDesc = function.descriptor
            let inputs = try parseDescriptorList(names: fnDesc.inputNames) {
                fnDesc.inputDescriptor(of: $0)
            }
            let outputs = try parseDescriptorList(names: fnDesc.outputNames) {
                fnDesc.outputDescriptor(of: $0)
            }
            let box = CoreAiSessionBox(model: model, function: function, inputs: inputs, outputs: outputs)
            return Unmanaged.passRetained(box).toOpaque()
        } catch {
            writeCError(outError, "Core AI load failed for '\(pathStr)': \(error.localizedDescription)")
            return nil
        }
    }
    #endif
    let _ = (modelPath, functionName, computeUnits)
    writeCError(outError, "Apple Core AI requires macOS 27+ / iOS 27+ and Xcode 27 SDK")
    return nil
}

private func implInputCount(_ handle: UnsafeRawPointer?) -> Int {
    #if canImport(CoreAI)
    if #available(macOS 27, iOS 27, *), let handle {
        let box = Unmanaged<CoreAiSessionBox>.fromOpaque(handle).takeUnretainedValue()
        return box.inputs.count
    }
    #endif
    let _ = handle
    return 0
}

private func implOutputCount(_ handle: UnsafeRawPointer?) -> Int {
    #if canImport(CoreAI)
    if #available(macOS 27, iOS 27, *), let handle {
        let box = Unmanaged<CoreAiSessionBox>.fromOpaque(handle).takeUnretainedValue()
        return box.outputs.count
    }
    #endif
    let _ = handle
    return 0
}

private func implInputDesc(
    _ handle: UnsafeRawPointer?,
    _ index: Int,
    _ outDesc: UnsafeMutablePointer<RecoCoreAiTensorDesc>?
) -> Int32 {
    #if canImport(CoreAI)
    if #available(macOS 27, iOS 27, *), let handle, let outDesc {
        let box = Unmanaged<CoreAiSessionBox>.fromOpaque(handle).takeUnretainedValue()
        guard index >= 0, index < box.inputs.count else { return 0 }
        outDesc.pointee = box.inputs[index].toCDesc()
        return 1
    }
    #endif
    let _ = (handle, index, outDesc)
    return 0
}

private func implOutputDesc(
    _ handle: UnsafeRawPointer?,
    _ index: Int,
    _ outDesc: UnsafeMutablePointer<RecoCoreAiTensorDesc>?
) -> Int32 {
    #if canImport(CoreAI)
    if #available(macOS 27, iOS 27, *), let handle, let outDesc {
        let box = Unmanaged<CoreAiSessionBox>.fromOpaque(handle).takeUnretainedValue()
        guard index >= 0, index < box.outputs.count else { return 0 }
        outDesc.pointee = box.outputs[index].toCDesc()
        return 1
    }
    #endif
    let _ = (handle, index, outDesc)
    return 0
}

private func implRun(
    _ handle: UnsafeMutableRawPointer?,
    _ inputs: UnsafePointer<RecoCoreAiTensorInput>?,
    _ inputCount: Int,
    _ outOutputs: UnsafeMutablePointer<UnsafeMutablePointer<RecoCoreAiTensorOutput>?>?,
    _ outCount: UnsafeMutablePointer<Int>?,
    _ outError: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    #if canImport(CoreAI)
    if #available(macOS 27, iOS 27, *) {
        guard let handle, let outOutputs, let outCount else {
            writeCError(outError, "Core AI run called with null handle or output pointers")
            return 0
        }
        outOutputs.pointee = nil
        outCount.pointee = 0
        if inputCount > 0 && inputs == nil {
            writeCError(outError, "Core AI run called with null inputs array")
            return 0
        }
        let box = Unmanaged<CoreAiSessionBox>.fromOpaque(handle).takeUnretainedValue()
        do {
            var inputMap: [String: NDArray] = [:]
            inputMap.reserveCapacity(inputCount)
            if let inputs {
                for i in 0..<inputCount {
                    let (name, arr) = try buildInputNDArray(inputs[i])
                    if inputMap[name] != nil {
                        throw CoreAiBridgeError.message("duplicate Core AI input name '\(name)'")
                    }
                    inputMap[name] = arr
                }
            }

            let fn = box.function
            let expectedOutputNames = box.outputs.map { $0.nameStr }
            let frozenInputs = SendableBox(inputMap)
            // `InferenceFunction.Outputs` is `~Copyable`, so consume it inside the
            // detached task and return owned C-allocated output buffers.
            let packed: SendableCOutputs = try runBlockingOnDetachedTask {
                var rawOutputs = try await fn.run(inputs: frozenInputs.value)
                var cOutputs: [RecoCoreAiTensorOutput] = []
                cOutputs.reserveCapacity(expectedOutputNames.count)
                do {
                    for outName in expectedOutputNames {
                        guard let outVal = rawOutputs.remove(outName) else {
                            throw CoreAiBridgeError.message("Core AI output '\(outName)' missing from run result")
                        }
                        guard let ndArray = outVal.ndArray else {
                            throw CoreAiBridgeError.message("Core AI output '\(outName)' is not an NDArray")
                        }
                        cOutputs.append(try extractOutputNDArray(outName, ndArray))
                    }
                } catch {
                    for item in cOutputs {
                        free(item.name)
                        free(item.shape)
                        free(item.data)
                    }
                    throw error
                }

                if cOutputs.isEmpty {
                    return SendableCOutputs(ptr: nil, count: 0)
                }

                let bytes = cOutputs.count * MemoryLayout<RecoCoreAiTensorOutput>.stride
                guard let rawArray = malloc(bytes) else {
                    for item in cOutputs {
                        free(item.name)
                        free(item.shape)
                        free(item.data)
                    }
                    throw CoreAiBridgeError.message("failed to allocate Core AI output array")
                }
                let typedArray = rawArray.bindMemory(
                    to: RecoCoreAiTensorOutput.self,
                    capacity: cOutputs.count
                )
                for (i, item) in cOutputs.enumerated() {
                    (typedArray + i).initialize(to: item)
                }
                return SendableCOutputs(ptr: typedArray, count: cOutputs.count)
            }

            outOutputs.pointee = packed.ptr
            outCount.pointee = packed.count
            return 1
        } catch {
            writeCError(outError, "Core AI inference failed: \(error.localizedDescription)")
            return 0
        }
    }
    #endif
    let _ = (handle, inputs, inputCount, outOutputs, outCount)
    writeCError(outError, "Apple Core AI requires macOS 27+ / iOS 27+ and Xcode 27 SDK")
    return 0
}

private func implFreeOutputs(_ outputs: UnsafeMutablePointer<RecoCoreAiTensorOutput>?, _ count: Int) {
    guard let outputs else { return }
    for i in 0..<count {
        free(outputs[i].name)
        free(outputs[i].shape)
        free(outputs[i].data)
    }
    free(outputs)
}

private func implDestroy(_ handle: UnsafeMutableRawPointer?) {
    #if canImport(CoreAI)
    if #available(macOS 27, iOS 27, *), let handle {
        Unmanaged<CoreAiSessionBox>.fromOpaque(handle).release()
        return
    }
    #endif
    let _ = handle
}

private func implFreeString(_ s: UnsafeMutablePointer<CChar>?) {
    free(s)
}

// MARK: - Exported C ABI (SE-0495 `@c` on Swift 6.3+, `@_cdecl` on older toolchains)

#if compiler(>=6.3)
@c(reco_coreai_is_available)
public func reco_coreai_is_available() -> Int32 {
    implIsAvailable()
}

@c(reco_coreai_load)
public func reco_coreai_load(
    _ modelPath: UnsafePointer<CChar>?,
    _ functionName: UnsafePointer<CChar>?,
    _ computeUnits: Int32,
    _ outError: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    implLoad(modelPath, functionName, computeUnits, outError)
}

@c(reco_coreai_input_count)
public func reco_coreai_input_count(_ handle: UnsafeRawPointer?) -> Int {
    implInputCount(handle)
}

@c(reco_coreai_output_count)
public func reco_coreai_output_count(_ handle: UnsafeRawPointer?) -> Int {
    implOutputCount(handle)
}

@c(reco_coreai_input_desc)
public func reco_coreai_input_desc(
    _ handle: UnsafeRawPointer?,
    _ index: Int,
    _ outDesc: UnsafeMutablePointer<RecoCoreAiTensorDesc>?
) -> Int32 {
    implInputDesc(handle, index, outDesc)
}

@c(reco_coreai_output_desc)
public func reco_coreai_output_desc(
    _ handle: UnsafeRawPointer?,
    _ index: Int,
    _ outDesc: UnsafeMutablePointer<RecoCoreAiTensorDesc>?
) -> Int32 {
    implOutputDesc(handle, index, outDesc)
}

@c(reco_coreai_run)
public func reco_coreai_run(
    _ handle: UnsafeMutableRawPointer?,
    _ inputs: UnsafePointer<RecoCoreAiTensorInput>?,
    _ inputCount: Int,
    _ outOutputs: UnsafeMutablePointer<UnsafeMutablePointer<RecoCoreAiTensorOutput>?>?,
    _ outCount: UnsafeMutablePointer<Int>?,
    _ outError: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    implRun(handle, inputs, inputCount, outOutputs, outCount, outError)
}

@c(reco_coreai_free_outputs)
public func reco_coreai_free_outputs(
    _ outputs: UnsafeMutablePointer<RecoCoreAiTensorOutput>?,
    _ count: Int
) {
    implFreeOutputs(outputs, count)
}

@c(reco_coreai_destroy)
public func reco_coreai_destroy(_ handle: UnsafeMutableRawPointer?) {
    implDestroy(handle)
}

@c(reco_coreai_free_string)
public func reco_coreai_free_string(_ s: UnsafeMutablePointer<CChar>?) {
    implFreeString(s)
}
#else
@_cdecl("reco_coreai_is_available")
public func reco_coreai_is_available() -> Int32 {
    implIsAvailable()
}

@_cdecl("reco_coreai_load")
public func reco_coreai_load(
    _ modelPath: UnsafePointer<CChar>?,
    _ functionName: UnsafePointer<CChar>?,
    _ computeUnits: Int32,
    _ outError: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    implLoad(modelPath, functionName, computeUnits, outError)
}

@_cdecl("reco_coreai_input_count")
public func reco_coreai_input_count(_ handle: UnsafeRawPointer?) -> Int {
    implInputCount(handle)
}

@_cdecl("reco_coreai_output_count")
public func reco_coreai_output_count(_ handle: UnsafeRawPointer?) -> Int {
    implOutputCount(handle)
}

@_cdecl("reco_coreai_input_desc")
public func reco_coreai_input_desc(
    _ handle: UnsafeRawPointer?,
    _ index: Int,
    _ outDesc: UnsafeMutablePointer<RecoCoreAiTensorDesc>?
) -> Int32 {
    implInputDesc(handle, index, outDesc)
}

@_cdecl("reco_coreai_output_desc")
public func reco_coreai_output_desc(
    _ handle: UnsafeRawPointer?,
    _ index: Int,
    _ outDesc: UnsafeMutablePointer<RecoCoreAiTensorDesc>?
) -> Int32 {
    implOutputDesc(handle, index, outDesc)
}

@_cdecl("reco_coreai_run")
public func reco_coreai_run(
    _ handle: UnsafeMutableRawPointer?,
    _ inputs: UnsafePointer<RecoCoreAiTensorInput>?,
    _ inputCount: Int,
    _ outOutputs: UnsafeMutablePointer<UnsafeMutablePointer<RecoCoreAiTensorOutput>?>?,
    _ outCount: UnsafeMutablePointer<Int>?,
    _ outError: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    implRun(handle, inputs, inputCount, outOutputs, outCount, outError)
}

@_cdecl("reco_coreai_free_outputs")
public func reco_coreai_free_outputs(
    _ outputs: UnsafeMutablePointer<RecoCoreAiTensorOutput>?,
    _ count: Int
) {
    implFreeOutputs(outputs, count)
}

@_cdecl("reco_coreai_destroy")
public func reco_coreai_destroy(_ handle: UnsafeMutableRawPointer?) {
    implDestroy(handle)
}

@_cdecl("reco_coreai_free_string")
public func reco_coreai_free_string(_ s: UnsafeMutablePointer<CChar>?) {
    implFreeString(s)
}
#endif

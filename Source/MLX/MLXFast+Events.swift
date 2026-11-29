// Copyright © 2026 SharpAI

import Cmlx

/// A Metal shared event that GPU work and a CPU thread can both signal and wait on.
///
/// Use it to let a CPU worker act between two GPU steps without the CPU waiting on the
/// GPU: put ``MLXFast/signalAfter(_:event:value:stream:)`` after the step whose result the
/// worker needs, and ``MLXFast/waitBefore(_:after:event:value:stream:)`` in front of the
/// step that needs the worker's answer. Values must only grow.
public final class GPUEvent: @unchecked Sendable {
    let ctx: mlx_gpu_event

    public init() {
        ctx = mlx_gpu_event_new()
        precondition(ctx.ctx != nil, "mlx_gpu_event_new failed")
    }

    deinit { mlx_gpu_event_free(ctx) }

    /// Blocks the calling thread until the event reaches `value`.
    public func wait(_ value: UInt64) { mlx_gpu_event_cpu_wait(ctx, value) }

    /// Blocks until the event reaches `value` or `timeoutMS` passes. True if it reached it.
    public func wait(_ value: UInt64, timeoutMS: UInt64) -> Bool {
        mlx_gpu_event_cpu_wait_timeout(ctx, value, timeoutMS)
    }

    /// Sets the event to `value` from the CPU.
    public func signal(_ value: UInt64) { mlx_gpu_event_cpu_signal(ctx, value) }

    /// The value the event has reached.
    public var value: UInt64 { mlx_gpu_event_value(ctx) }
}

extension MLXFast {

    /// Returns `x` unchanged; when the GPU reaches it, everything encoded before has run
    /// and `event` is signaled at `value`.
    public static func signalAfter(
        _ x: MLXArray, event: GPUEvent, value: UInt64, stream: StreamOrDevice = .default
    ) -> MLXArray {
        var result = mlx_array_new()
        mlx_fast_signal_after(&result, x.ctx, event.ctx, value, stream.ctx)
        return MLXArray(result)
    }

    /// Returns `x` unchanged, but ops consuming the result wait on the GPU until `event`
    /// reaches `value`. `after` orders the graph: pass the ``signalAfter(_:event:value:stream:)``
    /// result the CPU answers, so the wait is never encoded ahead of the signal.
    public static func waitBefore(
        _ x: MLXArray, after: MLXArray, event: GPUEvent, value: UInt64,
        stream: StreamOrDevice = .default
    ) -> MLXArray {
        var result = mlx_array_new()
        mlx_fast_wait_before(&result, x.ctx, after.ctx, event.ctx, value, stream.ctx)
        return MLXArray(result)
    }
}

extension MLXArray {

    /// The raw buffer pointer, without evaluating. Only safe to read after the GPU work
    /// producing this array has finished, e.g. after ``GPUEvent/wait(_:)`` on a
    /// ``MLXFast/signalAfter(_:event:value:stream:)`` placed after it.
    public var unsafeDataPointerWithoutEval: UnsafeRawPointer? {
        mlx_array_data_unchecked(ctx)
    }
}

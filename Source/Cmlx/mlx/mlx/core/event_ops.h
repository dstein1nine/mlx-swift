// Copyright © 2026 SharpAI
// event_ops.h
// Lazy graph nodes that signal or wait on a Metal shared event, so a CPU worker
// can act between two GPU steps without the CPU waiting on the GPU.

#pragma once

#include "mlx/array.h"
#include "mlx/event.h"
#include "mlx/utils.h"

namespace mlx::core {

/// Returns `x` unchanged. When the GPU reaches this node, every op encoded before
/// it (including the one producing `x`) has run, and `event` is signaled at `value`.
/// A CPU thread can then wait on the event and read `x`'s buffer.
MLX_API array signal_after(
    const array& x,
    const Event& event,
    uint64_t value,
    StreamOrDevice s = {});

/// Returns `x` unchanged, but every op that consumes the result waits on the GPU
/// until `event` reaches `value` (signaled from the CPU). `after` only orders the
/// graph: pass the `signal_after` result whose answer the CPU needs first, or the
/// wait could be encoded ahead of the signal and deadlock.
MLX_API array wait_before(
    const array& x,
    const array& after,
    const Event& event,
    uint64_t value,
    StreamOrDevice s = {});

} // namespace mlx::core

// Copyright © 2026 SharpAI

import Foundation
import MLX
import Testing

/// A CPU worker answers between GPU steps through `GPUEvent`, with the whole graph built
/// before anything runs (run-ahead decode, phase 1).
@Suite(.serialized)
struct GPUEventTests {

    /// GPU computes, signals; a CPU thread reads the result and writes an answer the GPU
    /// waits for and then uses.
    @Test func cpuAnswersBetweenGPUSteps() {
        let event = GPUEvent()
        let x = MLXArray([1, 2, 3, 4] as [Float])
        let routed = MLXFast.signalAfter(x * 2, event: event, value: 1)
        let mailbox = MLXArray.zeros([4], type: Float.self)
        eval(mailbox)
        let gated = MLXFast.waitBefore(mailbox, after: routed, event: event, value: 2)
        let out = gated + routed

        let worker = Thread {
            event.wait(1)
            let src = routed.unsafeDataPointerWithoutEval!.assumingMemoryBound(to: Float.self)
            let dst = UnsafeMutableRawPointer(mutating: mailbox.unsafeDataPointerWithoutEval!)
                .assumingMemoryBound(to: Float.self)
            for i in 0 ..< 4 { dst[i] = src[i] * 10 }
            event.signal(2)
        }
        worker.start()
        eval(out)
        #expect(out.asArray(Float.self) == [22, 44, 66, 88])
    }

    /// A wait with a timeout returns false while nothing signals, and true once it has.
    @Test func timedWait() {
        let event = GPUEvent()
        #expect(event.wait(1, timeoutMS: 20) == false)
        event.signal(1)
        #expect(event.wait(1, timeoutMS: 20) == true)
        #expect(event.value == 1)
    }

    /// 40 dependent "layers", each needing a CPU decision from the GPU's last result:
    /// today's way (the CPU waits every layer) against run-ahead (graph built up front,
    /// a worker answers through events). Same answers; prints the time per chain.
    @Test func runAheadChainMatchesAndTimes() {
        let layers = 40, dim = 2048, choices = 64
        MLXRandom.seed(7)
        let weights = (0 ..< layers).map { _ in MLXRandom.normal([dim, choices]) * 0.05 }
        let table = MLXRandom.normal([choices, dim]) * 0.1
        let h0 = MLXRandom.normal([1, dim])
        eval(weights + [table, h0])

        func syncChain() -> (MLXArray, [Int32]) {
            var h = h0
            var picks: [Int32] = []
            for w in weights {
                let pick = argMax(matmul(h, w), axis: -1).asType(.int32)
                let v = pick.item(Int32.self)  // CPU waits for the GPU here
                picks.append(v)
                h = h + table[Int(v)]
            }
            eval(h)
            return (h, picks)
        }

        func runAheadChain() -> (MLXArray, [Int32]) {
            let event = GPUEvent()
            let mailboxes = (0 ..< layers).map { _ in MLXArray.zeros([1], type: Int32.self) }
            eval(mailboxes)
            var h = h0
            var signals: [MLXArray] = []
            for (i, w) in weights.enumerated() {
                let pick = argMax(matmul(h, w), axis: -1).asType(.int32)
                let signaled = MLXFast.signalAfter(pick, event: event, value: UInt64(2 * i + 1))
                signals.append(signaled)
                let answer = MLXFast.waitBefore(
                    mailboxes[i], after: signaled, event: event, value: UInt64(2 * i + 2))
                h = h + table[answer].squeezed(axis: 0)
            }
            let picks = UnsafeMutablePointer<Int32>.allocate(capacity: layers)
            defer { picks.deallocate() }
            let signalsDone = signals
            let worker = Thread {
                for i in 0 ..< layers {
                    event.wait(UInt64(2 * i + 1))
                    let v = signalsDone[i].unsafeDataPointerWithoutEval!
                        .assumingMemoryBound(to: Int32.self)[0]
                    picks[i] = v
                    UnsafeMutableRawPointer(mutating: mailboxes[i].unsafeDataPointerWithoutEval!)
                        .assumingMemoryBound(to: Int32.self)[0] = v
                    event.signal(UInt64(2 * i + 2))
                }
            }
            worker.start()
            eval(h)
            while !worker.isFinished { usleep(10) }
            return (h, Array(UnsafeBufferPointer(start: picks, count: layers)))
        }

        // Warm up both paths (kernel compilation, allocator).
        _ = syncChain()
        _ = runAheadChain()

        let runs = 20
        var syncTime = 0.0, aheadTime = 0.0
        var syncResult: (MLXArray, [Int32])! = nil
        var aheadResult: (MLXArray, [Int32])! = nil
        for _ in 0 ..< runs {
            var t = Date()
            syncResult = syncChain()
            syncTime += Date().timeIntervalSince(t)
            t = Date()
            aheadResult = runAheadChain()
            aheadTime += Date().timeIntervalSince(t)
        }
        #expect(syncResult.1 == aheadResult.1)
        #expect(allClose(syncResult.0, aheadResult.0).item(Bool.self))
        print(
            String(
                format: "[GPUEvent] %d-layer chain: sync %.2f ms, run-ahead %.2f ms (per layer %.3f vs %.3f ms)",
                layers, 1000 * syncTime / Double(runs), 1000 * aheadTime / Double(runs),
                1000 * syncTime / Double(runs * layers), 1000 * aheadTime / Double(runs * layers)))
    }

    /// Like the chain above, but each layer also has ~250 small ops for the CPU to build,
    /// about what a V4.1 decoder layer has (hyper-connection mix, norms, attention glue).
    /// Run-ahead's gain is building those while the GPU runs, not a cheaper handoff.
    @Test func runAheadWithRealisticBuildCost() {
        let layers = 40, dim = 4096, choices = 64, smallOps = 250
        MLXRandom.seed(11)
        let weights = (0 ..< layers).map { _ in MLXRandom.normal([dim, choices]) * 0.02 }
        let table = MLXRandom.normal([choices, dim]) * 0.1
        let h0 = MLXRandom.normal([1, dim])
        let mix = MLXRandom.uniform(low: 0.9, high: 1.1, [1, dim])
        eval(weights + [table, h0, mix])

        func body(_ h: MLXArray) -> MLXArray {
            var y = h
            for _ in 0 ..< smallOps / 2 { y = (y * mix) / (y.abs().sum(axis: -1, keepDims: true) + 1) }
            return y * 0.5 + h * 0.5
        }

        func floorChain() -> MLXArray {  // same work, decisions known in advance
            var h = h0
            for w in weights { h = body(h) + table[argMax(matmul(h, w), axis: -1)].squeezed(axis: 0) * 0 }
            eval(h)
            return h
        }
        func syncChain() -> [Int32] {
            var h = h0, picks: [Int32] = []
            for w in weights {
                let b = body(h)
                let v = argMax(matmul(b, w), axis: -1).asType(.int32).item(Int32.self)
                picks.append(v)
                h = b + table[Int(v)]
            }
            eval(h)
            return picks
        }
        func runAheadChain() -> [Int32] {
            let event = GPUEvent()
            let mailboxes = (0 ..< layers).map { _ in MLXArray.zeros([1], type: Int32.self) }
            eval(mailboxes)
            var h = h0
            var signals: [MLXArray] = []
            for (i, w) in weights.enumerated() {
                let b = body(h)
                let pick = argMax(matmul(b, w), axis: -1).asType(.int32)
                let signaled = MLXFast.signalAfter(pick, event: event, value: UInt64(2 * i + 1))
                signals.append(signaled)
                let answer = MLXFast.waitBefore(
                    mailboxes[i], after: signaled, event: event, value: UInt64(2 * i + 2))
                h = b + table[answer].squeezed(axis: 0)
            }
            let picks = UnsafeMutablePointer<Int32>.allocate(capacity: layers)
            defer { picks.deallocate() }
            let sig = signals
            let worker = Thread {
                for i in 0 ..< layers {
                    event.wait(UInt64(2 * i + 1))
                    let v = sig[i].unsafeDataPointerWithoutEval!.assumingMemoryBound(to: Int32.self)[0]
                    picks[i] = v
                    UnsafeMutableRawPointer(mutating: mailboxes[i].unsafeDataPointerWithoutEval!)
                        .assumingMemoryBound(to: Int32.self)[0] = v
                    event.signal(UInt64(2 * i + 2))
                }
            }
            worker.start()
            eval(h)
            while !worker.isFinished { usleep(10) }
            return Array(UnsafeBufferPointer(start: picks, count: layers))
        }

        _ = floorChain(); _ = syncChain(); _ = runAheadChain()
        let runs = 3
        var tf = 0.0, ts = 0.0, ta = 0.0
        var ps: [Int32] = [], pa: [Int32] = []
        for _ in 0 ..< runs {
            var t = Date(); _ = floorChain(); tf += Date().timeIntervalSince(t)
            t = Date(); ps = syncChain(); ts += Date().timeIntervalSince(t)
            t = Date(); pa = runAheadChain(); ta += Date().timeIntervalSince(t)
        }
        #expect(ps == pa)
        let ms = { (x: Double) in 1000 * x / Double(runs) }
        print(String(format: "[GPUEvent] realistic %d layers x %d ops: no-decision floor %.1f ms, sync %.1f ms, run-ahead %.1f ms",
                     layers, smallOps, ms(tf), ms(ts), ms(ta)))
    }
}

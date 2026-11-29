// Copyright © 2026 SharpAI
// event_ops.cpp

#include "mlx/core/event_ops.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"

namespace mlx::core {

namespace {

class SignalAfter : public UnaryPrimitive {
 public:
  SignalAfter(Stream stream, Event event, uint64_t value)
      : UnaryPrimitive(stream), event_(std::move(event)), value_(value) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("[signal_after] GPU streams only.");
  }
  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    out.copy_shared_buffer(inputs[0]);
    metal::get_command_encoder(stream()).signal_event(event_, value_);
  }
  const char* name() const override {
    return "SignalAfter";
  }

 private:
  Event event_;
  uint64_t value_;
};

class WaitBefore : public UnaryPrimitive {
 public:
  WaitBefore(Stream stream, Event event, uint64_t value)
      : UnaryPrimitive(stream), event_(std::move(event)), value_(value) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("[wait_before] GPU streams only.");
  }
  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    metal::get_command_encoder(stream()).wait_event(event_, value_);
    out.copy_shared_buffer(inputs[0]);
  }
  const char* name() const override {
    return "WaitBefore";
  }

 private:
  Event event_;
  uint64_t value_;
};

} // namespace

array signal_after(
    const array& x,
    const Event& event,
    uint64_t value,
    StreamOrDevice s) {
  auto stream = to_stream(s);
  return array(
      x.shape(),
      x.dtype(),
      std::make_shared<SignalAfter>(stream, event, value),
      {x});
}

array wait_before(
    const array& x,
    const array& after,
    const Event& event,
    uint64_t value,
    StreamOrDevice s) {
  auto stream = to_stream(s);
  return array(
      x.shape(),
      x.dtype(),
      std::make_shared<WaitBefore>(stream, event, value),
      {x, after});
}

} // namespace mlx::core

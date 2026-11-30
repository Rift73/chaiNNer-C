#pragma once

#include "core/graph_store.hpp"

namespace cn::app {

// Constructs an innocuous, self-contained real-CPU chain (no disk input/output or GPU required):
//   Range (0..12) -> Math (* 30) -> Create Gradient (512x512) -> Gaussian Blur (12, 12) -> View Image
// Runs 12 real CPU image-generation + blur iterations on the standard backend with incremental progress.
ChnDocument build_synthetic_cpu_example();

} // namespace cn::app

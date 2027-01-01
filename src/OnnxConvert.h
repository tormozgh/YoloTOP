#pragma once

#include <vector>

// The bundled ONNX Runtime runs opset 17 entirely on the GPU, but moves parts of opset 18-20 models
// to the CPU (2-3x slower) and refuses newer ones. Ultralytics' ready-made files use opset 20-22.
//
// Returns the same model rewritten as opset 17, or an empty vector if it is already 17 or lower.
// Operators that cannot be expressed in opset 17 are left alone; ONNX Runtime then rejects the
// result, and the caller falls back to the original. Throws std::runtime_error if `model` is not ONNX.
std::vector<char> convertToOpset17(const std::vector<char>& model);

// Version of the standard operator set the model uses, 0 if it has none.
int onnxOpset(const std::vector<char>& model);

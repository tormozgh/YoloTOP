// usage: compare_models <a.onnx> [b.onnx]   b defaults to a, converted to opset 17. Largest absolute output difference on random input (CPU).
#include "OnnxConvert.h"
#include "OrtRuntime.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <random>
#include <vector>

int main(int argc, char** argv)
{
    std::string err;
    OrtRuntime* rt = OrtRuntime::get(err);
    if (!rt || argc < 2) { printf("%s\n", err.c_str()); return 2; }
    Ort::SessionOptions so;
    auto read = [](const char* p) { std::ifstream f(p, std::ios::binary); return std::vector<char>((std::istreambuf_iterator<char>(f)), {}); };
    const std::vector<char> a = read(argv[1]);
    const std::vector<char> b = argc > 2 ? read(argv[2]) : convertToOpset17(a);
    printf("opset %d and %d\n", onnxOpset(a), onnxOpset(b));
    Ort::Session s[2] = { { *rt->env, a.data(), a.size(), so }, { *rt->env, b.data(), b.size(), so } };
    Ort::AllocatorWithDefaultOptions al;
    auto shape = s[0].GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    size_t n = 1; for (auto d : shape) n *= (size_t)d;
    std::vector<float> in(n); std::mt19937 rng(0); std::uniform_real_distribution<float> u(0, 1);
    for (auto& v : in) v = u(rng);
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<Ort::Value> out[2];
    for (int k = 0; k < 2; ++k) {
        auto x = Ort::Value::CreateTensor<float>(mem, in.data(), n, shape.data(), shape.size());
        auto iname = s[k].GetInputNameAllocated(0, al);
        std::vector<Ort::AllocatedStringPtr> hold; std::vector<const char*> on;
        for (size_t i = 0; i < s[k].GetOutputCount(); ++i) { hold.push_back(s[k].GetOutputNameAllocated(i, al)); on.push_back(hold.back().get()); }
        const char* in0 = iname.get();
        out[k] = s[k].Run(Ort::RunOptions{ nullptr }, &in0, &x, 1, on.data(), on.size());
    }
    float worst = 0;
    for (size_t i = 0; i < out[0].size(); ++i) {
        const size_t c = out[0][i].GetTensorTypeAndShapeInfo().GetElementCount();
        const float *p = out[0][i].GetTensorData<float>(), *q = out[1][i].GetTensorData<float>();
        float d = 0; for (size_t j = 0; j < c; ++j) d = std::max(d, std::fabs(p[j] - q[j]));
        printf("output %zu: %zu values, max difference %g\n", i, c, d); worst = std::max(worst, d);
    }
    return worst < 1e-2f ? 0 : 1;
}

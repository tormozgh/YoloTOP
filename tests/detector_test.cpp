// usage: detector_test <image.bgra> <w> <h> <gpu|cpu> <model.onnx>... 
#include "YoloDetector.h"
#include <windows.h>
#include <psapi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

static void printModules()
{
    HMODULE mods[1024]; DWORD need = 0;
    EnumProcessModules(GetCurrentProcess(), mods, sizeof(mods), &need);
    for (DWORD i = 0; i < need / sizeof(HMODULE); ++i) {
        char p[MAX_PATH]; GetModuleFileNameA(mods[i], p, MAX_PATH);
        for (char* c = p; *c; ++c) *c = (char)tolower(*c);
        if (strstr(p, "directml") || strstr(p, "ort.dll") || strstr(p, "cp140")) printf("  module %s\n", p);
    }
}

int main(int argc, char** argv)
{
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (const char* pre = getenv("PRELOAD")) printf("preload %s: %p\n", pre, (void*)LoadLibraryA(pre));
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<char> img((std::istreambuf_iterator<char>(f)), {});
    const int w = atoi(argv[2]), h = atoi(argv[3]);
    if (img.size() != (size_t)w * h * 4) { printf("bad image\n"); return 2; }
    const bool gpu = strcmp(argv[4], "gpu") == 0;
    int rc = 0;
    for (int a = 5; a < argc; ++a) {
        YoloDetector d;
        const bool ok = d.loadModel(argv[a], gpu ? YoloDetector::BackendDevice::GPU : YoloDetector::BackendDevice::CPU);
        printf("== %s ok=%d gpu=%d err='%s' warn='%s'\n", argv[a], ok, d.isUsingGpu(), d.getLastError().c_str(), d.getLastWarning().c_str());
        if (!ok) { rc = 1; continue; }
        auto run = [&] { return d.detect((const uint8_t*)img.data(), w, h, 4); };
        float ms = 0; const int n = gpu ? 100 : 10;
        for (int i = 0; i < n; ++i) { run(); ms += d.getLastInferenceTimeMs(); }
        for (auto& r : run()) printf("  %-14s %.3f  %d %d %d %d\n", r.className.c_str(), r.confidence, r.box.x, r.box.y, r.box.width, r.box.height);
        size_t on = 0; for (auto v : d.getFullSegmentationMask()) on += v != 0;
        printf("  avg %.2f ms, mask pixels %zu\n", ms / n, on);
        if (d.isUsingGpu() != gpu) rc = 1;
    }
    printModules();
    return rc;
}

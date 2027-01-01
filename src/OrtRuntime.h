#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef ORT_API_MANUAL_INIT
#define ORT_API_MANUAL_INIT
#endif

#include <string>
#include <windows.h>
#include <onnxruntime_cxx_api.h>

// UTF-8 <-> UTF-16 helpers. TouchDesigner hands out UTF-8; Win32 "A" functions expect the
// system codepage, so every path must go through these or non-English folders break.
std::wstring utf8ToWide(const std::string& s);
std::string wideToUtf8(const std::wstring& w);

// Folder that contains YoloTOP.dll, with trailing backslash.
std::wstring pluginDirectory();
bool fileExists(const std::wstring& path);

// Process-wide ONNX Runtime + DirectML, loaded from the files shipped next to the plugin.
// Shared by every YOLO node, and intentionally never unloaded.
struct OrtRuntime {
    HMODULE ortModule = nullptr;
    HMODULE dmlModule = nullptr;
    Ort::Env* env = nullptr;
    std::string dmlError;       // why GPU is unavailable, empty when it is available

    // Returns nullptr and fills `error` on failure. Failures are retried on the next call.
    static OrtRuntime* get(std::string& error);
};

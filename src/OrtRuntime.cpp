#include "OrtRuntime.h"

#include <mutex>

std::wstring utf8ToWide(const std::string& s)
{
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);
    return w;
}

std::string wideToUtf8(const std::wstring& w)
{
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

std::wstring pluginDirectory()
{
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       (LPCWSTR)&utf8ToWide, &self);
    std::wstring path(32768, L'\0');
    path.resize(GetModuleFileNameW(self, &path[0], (DWORD)path.size()));
    const size_t slash = path.find_last_of(L"\\/");
    return slash == std::wstring::npos ? std::wstring() : path.substr(0, slash + 1);
}

bool fileExists(const std::wstring& path)
{
    const DWORD a = GetFileAttributesW(path.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

// Loads a DLL by full path. Its own imports are looked up in its folder first.
static HMODULE loadPrivate(const std::wstring& path)
{
    return fileExists(path) ? LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH) : nullptr;
}

// onnxruntime delay-loads "DirectML.dll" by bare name. In TouchDesigner that name resolves to
// the old copy in TD's bin folder (1.4 in TD 2022, 1.8 in TD 2025), or to whatever another
// plugin loaded first, and neither works with this onnxruntime. Resolve the delay-load table of
// our private onnxruntime against our private DirectML up front, so the name is never looked up.
static bool bindDelayImports(HMODULE module, const char* importName, HMODULE provider)
{
    auto base = (uint8_t*)module;
    auto nt = (IMAGE_NT_HEADERS*)(base + ((IMAGE_DOS_HEADER*)base)->e_lfanew);
    const auto& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT];
    if (!dir.VirtualAddress) return false;

    for (auto d = (IMAGE_DELAYLOAD_DESCRIPTOR*)(base + dir.VirtualAddress); d->DllNameRVA; ++d) {
        if (_stricmp((const char*)(base + d->DllNameRVA), importName) != 0) continue;

        auto names = (IMAGE_THUNK_DATA*)(base + d->ImportNameTableRVA);
        auto addrs = (IMAGE_THUNK_DATA*)(base + d->ImportAddressTableRVA);
        for (; names->u1.AddressOfData; ++names, ++addrs) {
            const char* symbol = IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal)
                ? (const char*)IMAGE_ORDINAL(names->u1.Ordinal)
                : ((IMAGE_IMPORT_BY_NAME*)(base + names->u1.AddressOfData))->Name;
            FARPROC fn = GetProcAddress(provider, symbol);
            if (!fn) return false;

            DWORD old = 0;
            if (!VirtualProtect(addrs, sizeof(*addrs), PAGE_READWRITE, &old)) return false;
            addrs->u1.Function = (ULONGLONG)fn;
            VirtualProtect(addrs, sizeof(*addrs), old, &old);
        }
        return true;
    }
    return false;
}

OrtRuntime* OrtRuntime::get(std::string& error)
{
    static std::mutex mutex;
    static OrtRuntime rt;
    std::lock_guard<std::mutex> lock(mutex);
    if (rt.env) return &rt;

    // Accept both the shipped layout (YoloTOP_runtime subfolder) and a flat folder.
    const std::wstring root = pluginDirectory();
    std::wstring dir = root + L"YoloTOP_runtime\\";
    if (!fileExists(dir + L"yolo_ort.dll")) dir = root;

    if (!rt.ortModule) {
        if (!fileExists(dir + L"yolo_ort.dll")) {
            error = "yolo_ort.dll is missing. Copy the whole YoloTOP folder, including YoloTOP_runtime, next to YoloTOP.dll in: "
                    + wideToUtf8(root);
            return nullptr;
        }
        rt.ortModule = loadPrivate(dir + L"yolo_ort.dll");
        if (!rt.ortModule) {
            error = "Could not load yolo_ort.dll (Windows error " + std::to_string(GetLastError()) + ") from " + wideToUtf8(dir);
            return nullptr;
        }
    }

    using GetApiBaseFn = const OrtApiBase* (ORT_API_CALL*)();
    auto getApiBase = (GetApiBaseFn)GetProcAddress(rt.ortModule, "OrtGetApiBase");
    const OrtApi* api = getApiBase ? getApiBase()->GetApi(ORT_API_VERSION) : nullptr;
    if (!api) {
        error = "yolo_ort.dll is the wrong version. Reinstall the files that came with this release.";
        return nullptr;
    }
    Ort::InitApi(api);

    rt.dmlModule = loadPrivate(dir + L"yolo_directml.dll");
    if (!rt.dmlModule) {
        rt.dmlError = "yolo_directml.dll is missing or could not be loaded";
    } else if (!bindDelayImports(rt.ortModule, "DirectML.dll", rt.dmlModule)) {
        rt.dmlError = "DirectML could not be bound";
    }

    try {
        rt.env = new Ort::Env(ORT_LOGGING_LEVEL_FATAL, "YoloTOP");
    } catch (const std::exception& e) {
        error = std::string("ONNX Runtime failed to start: ") + e.what();
        return nullptr;
    }
    return &rt;
}

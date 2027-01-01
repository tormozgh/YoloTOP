#include "YoloTOP.h"
#include "OrtRuntime.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <shellapi.h>

using namespace TD;

static const char* const kAutoModel = "Auto";

// Dynamic menus were added in API 12. Calling them on an older host would crash.
static bool g_hostHasDynamicMenus = false;

// Compiled against the TouchDesigner 2025 headers, which only append to the TouchDesigner 2022
// ones: same struct offsets, same order of virtual functions. The plugin calls nothing that is
// missing from API 11 (TD 2022), so it may truthfully report whichever version the host accepts.
static int32_t negotiateApiVersion(TOP_PluginInfo* info)
{
    const int32_t common[] = { 2, 1, 0 };
    for (int32_t c : common) {
        const int32_t v = 12 | (c << 16);
        if (info->isAPIVersionSupported(v)) return v;
    }
    // Hosts from before version negotiation leave the supported range zeroed and expect exactly 11.
    if (info->isAPIVersionSupported(11) || info->isAPIVersionSupported(0)) return 11;
    return TOPCPlusPlusAPIVersion; // newer than we know: let the host show its own message
}

extern "C"
{

DLLEXPORT
void
FillTOPPluginInfo(TOP_PluginInfo* info)
{
    const int32_t version = negotiateApiVersion(info);
    g_hostHasDynamicMenus = (version & 0xFFFF) >= 12;
    (void)info->setAPIVersion(version);

    info->executeMode = TOP_ExecuteMode::CPUMem;

    info->customOPInfo.opType->setString(YOLOTOP_OPTYPE);
    info->customOPInfo.opLabel->setString("YOLO TOP");
    info->customOPInfo.opIcon->setString("YLO");
    info->customOPInfo.authorName->setString(YOLOTOP_AUTHOR);
    info->customOPInfo.authorEmail->setString("");
    info->customOPInfo.majorVersion = YOLOTOP_VERSION_MAJOR;
    info->customOPInfo.minorVersion = YOLOTOP_VERSION_MINOR;

    info->customOPInfo.minInputs = 1;
    info->customOPInfo.maxInputs = 1;
}

DLLEXPORT
TOP_CPlusPlusBase*
CreateTOPInstance(const OP_NodeInfo* info, TOP_Context* context)
{
    return new YoloTOP(info, context);
}

DLLEXPORT
void
DestroyTOPInstance(TOP_CPlusPlusBase* instance, TOP_Context* context)
{
    delete (YoloTOP*)instance;
}

} // extern "C"

static std::wstring modelsFolder()
{
    return pluginDirectory() + L"models\\";
}

struct InstalledModel {
    std::wstring name;
    ULONGLONG added = 0; // when the file arrived in the folder
};

static std::vector<InstalledModel> listInstalledModels()
{
    std::vector<InstalledModel> models;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW((modelsFolder() + L"*.onnx").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return models;
    do {
        models.push_back({ fd.cFileName, ((ULONGLONG)fd.ftCreationTime.dwHighDateTime << 32) | fd.ftCreationTime.dwLowDateTime });
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    std::sort(models.begin(), models.end(), [](const InstalledModel& x, const InstalledModel& y) { return x.name < y.name; });
    return models;
}

// What "Auto" means: the model the user added last, otherwise the bundled segmentation model.
// So dropping a file into the folder and pressing Reload is enough to use it.
static std::string findAutoModel()
{
    const wchar_t* const bundled[] = { L"yolo26n-seg.onnx", L"yolo11n.onnx" }; // in order of preference
    const InstalledModel* newest = nullptr;
    const auto models = listInstalledModels();
    for (const auto& m : models) {
        const bool isBundled = m.name == bundled[0] || m.name == bundled[1];
        if (!isBundled && (!newest || m.added > newest->added)) newest = &m;
    }
    if (newest) return wideToUtf8(modelsFolder() + newest->name);
    for (const wchar_t* name : bundled) {
        if (fileExists(modelsFolder() + name)) return wideToUtf8(modelsFolder() + name);
    }
    return {};
}

YoloTOP::YoloTOP(const OP_NodeInfo* info, TOP_Context* context)
    : m_context(context),
      m_lastFrameTime(std::chrono::high_resolution_clock::now()),
      m_autoModel(findAutoModel()),
      m_shown(std::make_shared<Result>()),
      m_latest(m_shown)
{
    m_workerThread = std::thread(&YoloTOP::workerLoop, this);
}

YoloTOP::~YoloTOP()
{
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_workerShouldExit = true;
    }
    m_jobCv.notify_all();
    m_workerThread.join();
}

void YoloTOP::getGeneralInfo(TOP_GeneralInfo* ginfo, const OP_Inputs* inputs, void* reserved1)
{
    ginfo->cookEveryFrameIfAsked = true;
}

std::shared_ptr<YoloTOP::Result> YoloTOP::process(const Job& job)
{
    auto result = std::make_shared<Result>();
    result->width = job.width;
    result->height = job.height;

    const bool modelChanged = job.forceReload || job.modelPath != m_loadedModelPath || job.device != m_loadedDevice;
    if (modelChanged) {
        // Remember the attempt even if it fails, so a bad path is not retried every frame.
        m_loadedModelPath = job.modelPath;
        m_loadedDevice = job.device;
        m_loadError.clear();
        if (!m_detector.loadModel(job.modelPath, job.device == 1 ? YoloDetector::BackendDevice::CPU
                                                                 : YoloDetector::BackendDevice::GPU)) {
            m_loadError = m_detector.getLastError();
        }
    }
    if (job.forceReload || job.labelsPath != m_loadedLabelsPath) {
        m_loadedLabelsPath = job.labelsPath;
        m_labelsWarning = m_detector.setClassNames(job.labelsPath)
            ? "" : "Could not read labels file: " + job.labelsPath;
    }

    if (m_detector.isLoaded()) {
        result->detections = m_detector.detect(job.frame.data(), job.width, job.height, 4, job.conf, job.nms);
        result->mask = m_detector.getFullSegmentationMask();
        result->inferenceMs = m_detector.getLastInferenceTimeMs();
        result->modelPath = m_loadedModelPath;
        result->usingGpu = m_detector.isUsingGpu();
        result->error = m_detector.getLastError();
    } else {
        result->error = m_loadError;
    }
    result->warning = !m_labelsWarning.empty() ? m_labelsWarning : m_detector.getLastWarning();
    return result;
}

void YoloTOP::workerLoop()
{
    Job job;
    while (true) {
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            m_jobCv.wait(lock, [this]() { return m_workerShouldExit || m_jobPending; });
            if (m_workerShouldExit) return;
            std::swap(job, m_job); // also hands the old frame buffer back for reuse
            m_jobPending = false;
            m_workerBusy = true;
        }

        std::shared_ptr<Result> result;
        try {
            result = process(job);
        } catch (const std::exception& e) { // e.g. out of memory; must not take TouchDesigner down
            result = std::make_shared<Result>();
            result->error = e.what();
        }

        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_latest = std::move(result);
            m_workerBusy = false;
        }
        m_doneCv.notify_all();
    }
}

void YoloTOP::pulsePressed(const char* name, void* reserved1)
{
    if (strcmp(name, "Reload") == 0) {
        m_autoModel = findAutoModel();
        m_forceReload = true;
    } else if (strcmp(name, "Openfolder") == 0) {
        ShellExecuteW(nullptr, L"open", modelsFolder().c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    } else if (strcmp(name, "Getmodels") == 0) {
        ShellExecuteW(nullptr, L"open", (modelsFolder() + L"Download models.html").c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    }
}

void YoloTOP::getErrorString(OP_String* error, void* reserved1)
{
    if (!m_shown->error.empty()) error->setString(m_shown->error.c_str());
}

void YoloTOP::getWarningString(OP_String* warning, void* reserved1)
{
    if (m_noModel) {
        warning->setString("No model. Put an .onnx file in the 'models' folder (Open Models Folder) and press Reload.");
    } else if (!m_shown->warning.empty()) {
        warning->setString(m_shown->warning.c_str());
    }
}

void YoloTOP::getInfoPopupString(OP_String* info, void* reserved1)
{
    const Result& r = *m_shown;
    char ms[32];
    snprintf(ms, sizeof(ms), "%.2f ms", r.inferenceMs);
    std::string s = "YOLO TOP " + std::to_string(YOLOTOP_VERSION_MAJOR) + "." + std::to_string(YOLOTOP_VERSION_MINOR) + "\n";
    s += "Model: " + (r.modelPath.empty() ? std::string("(none)") : r.modelPath) + "\n";
    if (!r.modelPath.empty()) s += std::string("Device: ") + (r.usingGpu ? "GPU (DirectML)" : "CPU") + "\n";
    s += "Detections: " + std::to_string(r.detections.size()) + "\n";
    s += std::string("Inference: ") + ms + "\n";
    s += "Buffers: [0]=Output, [1]=Mask, [2]=Clean Color\n";
    info->setString(s.c_str());
}

// Creates an output buffer, lets `fill(uint8_t* bgra)` write it, and uploads it.
template <class Fill>
void YoloTOP::upload(TOP_Output* output, const OP_TextureDesc& inputDesc, uint32_t colorBufferIndex, Fill fill)
{
    const size_t byteSize = (size_t)inputDesc.width * inputDesc.height * 4;
    OP_SmartRef<TOP_Buffer> buf = m_context->createOutputBuffer(byteSize, TOP_BufferFlags::None, nullptr);
    if (!buf) return;
    fill(static_cast<uint8_t*>(buf->data));

    TOP_UploadInfo uploadInfo;
    uploadInfo.textureDesc = inputDesc;
    uploadInfo.textureDesc.pixelFormat = OP_PixelFormat::BGRA8Fixed;
    uploadInfo.firstPixel = TOP_FirstPixel::TopLeft;
    uploadInfo.colorBufferIndex = colorBufferIndex;
    output->uploadBuffer(&buf, uploadInfo, nullptr);
}

void YoloTOP::execute(TOP_Output* output, const OP_Inputs* inputs, void* reserved1)
{
    m_executeCount++;

    const auto now = std::chrono::high_resolution_clock::now();
    const float deltaSec = std::chrono::duration<float>(now - m_lastFrameTime).count();
    m_lastFrameTime = now;
    if (deltaSec > 0.0001f) {
        m_fps = 0.9f * m_fps + 0.1f * (1.0f / deltaSec);
    }

    auto filePar = [&](const char* name) {
        const char* p = inputs->getParFilePath(name);
        if (!p || !*p) p = inputs->getParString(name);
        return std::string(p ? p : "");
    };
    std::string modelPath = filePar("Model");
    if (modelPath.empty()) {
        const char* p = inputs->getParString("Installedmodel");
        const std::string installed = p ? p : "";
        modelPath = installed.empty() || installed == kAutoModel ? m_autoModel : wideToUtf8(modelsFolder()) + installed;
    }
    m_noModel = modelPath.empty();

    const bool asyncMode = inputs->getParInt("Async") != 0;
    const int outputMode = inputs->getParInt("Output");
    const bool extraBuffers = inputs->getParInt("Extrabuffers") != 0;
    const bool drawBoxes = inputs->getParInt("Drawboxes") != 0;
    const bool drawLabels = inputs->getParInt("Drawlabels") != 0;
    const bool drawMasks = inputs->getParInt("Drawmasks") != 0;
    const int thickness = inputs->getParInt("Thickness");

    const OP_TOPInput* topInput = inputs->getNumInputs() > 0 ? inputs->getInputTOP(0) : nullptr;
    if (!topInput) return;

    OP_TOPInputDownloadOptions opts;
    opts.pixelFormat = OP_PixelFormat::BGRA8Fixed;
    opts.verticalFlip = true;
    OP_SmartRef<OP_TOPDownloadResult> downRes = topInput->downloadTexture(opts, nullptr);
    if (!downRes) return;
    const uint8_t* frame = static_cast<const uint8_t*>(downRes->getData());
    if (!frame) return;

    const OP_TextureDesc& desc = downRes->textureDesc;
    const int width = (int)desc.width;
    const int height = (int)desc.height;
    const size_t pixelCount = (size_t)width * height;
    const size_t byteSize = pixelCount * 4;

    {
        std::unique_lock<std::mutex> lock(m_mutex);
        auto idle = [this]() { return !m_workerBusy && !m_jobPending; };
        if (!asyncMode) m_doneCv.wait(lock, idle);

        // In async mode, frames that arrive while the worker is busy are skipped, not queued.
        if (!m_noModel && idle()) {
            m_job.frame.assign(frame, frame + byteSize);
            m_job.width = width;
            m_job.height = height;
            m_job.modelPath = modelPath;
            m_job.labelsPath = filePar("Labels");
            m_job.device = inputs->getParInt("Device");
            m_job.conf = (float)inputs->getParDouble("Confidence");
            m_job.nms = (float)inputs->getParDouble("Nms");
            m_job.forceReload = m_forceReload;
            m_forceReload = false;
            m_jobPending = true;
            m_jobCv.notify_one();
            if (!asyncMode) m_doneCv.wait(lock, idle);
        }
        // One snapshot per cook: image, Info CHOP and Info DAT always describe the same result.
        m_shown = m_noModel ? std::make_shared<Result>() : m_latest;
    }
    const Result& r = *m_shown;

    const uint8_t* mask = nullptr;
    if (!r.mask.empty()) {
        if (r.width == width && r.height == height) {
            mask = r.mask.data();
        } else {
            YoloDetector::resizeBuffer(r.mask.data(), r.width, r.height, 1, m_resizedMask, width, height);
            mask = m_resizedMask.data();
        }
    }

    auto copyColor = [&](uint8_t* dst) { std::memcpy(dst, frame, byteSize); };
    auto writeMask = [&](uint8_t* dst) {
        if (!mask) { std::memset(dst, 0, byteSize); return; }
        auto px = reinterpret_cast<uint32_t*>(dst);
        for (size_t i = 0; i < pixelCount; ++i) px[i] = mask[i] * 0x01010101u;
    };
    auto writeCutout = [&](uint8_t* dst) {
        // Detect-only models have no mask, so there is nothing to cut out.
        if (!mask) { copyColor(dst); return; }
        auto px = reinterpret_cast<uint32_t*>(dst);
        auto src = reinterpret_cast<const uint32_t*>(frame);
        for (size_t i = 0; i < pixelCount; ++i) px[i] = mask[i] ? (src[i] | 0xFF000000u) : 0u;
    };

    if (outputMode == 1) {
        upload(output, desc, 0, copyColor);
    } else if (outputMode == 2) {
        upload(output, desc, 0, writeMask);
    } else if (outputMode == 3) {
        upload(output, desc, 0, writeCutout);
    } else if (!r.detections.empty() && (drawBoxes || drawLabels || drawMasks)) {
        // Blend in normal memory: reading back from an upload buffer can be very slow.
        m_overlay.assign(frame, frame + byteSize);
        YoloDetector::drawDetections(m_overlay.data(), width, height, 4, r.detections,
                                     drawBoxes, drawLabels, drawMasks, thickness);
        upload(output, desc, 0, [&](uint8_t* dst) { std::memcpy(dst, m_overlay.data(), byteSize); });
    } else {
        upload(output, desc, 0, copyColor);
    }

    // Extra Render Select buffers: [1]=Mask, [2]=Clean Color
    if (extraBuffers) {
        upload(output, desc, 1, writeMask);
        upload(output, desc, 2, copyColor);
    }
}

int32_t YoloTOP::getNumInfoCHOPChans(void* reserved1)
{
    return 5;
}

void YoloTOP::getInfoCHOPChan(int32_t index, OP_InfoCHOPChan* chan, void* reserved1)
{
    if (index == 0) {
        chan->name->setString("num_detections");
        chan->value = (float)m_shown->detections.size();
    } else if (index == 1) {
        chan->name->setString("inference_time_ms");
        chan->value = m_shown->inferenceMs;
    } else if (index == 2) {
        chan->name->setString("fps");
        chan->value = m_fps;
    } else if (index == 3) {
        chan->name->setString("execute_count");
        chan->value = (float)m_executeCount;
    } else if (index == 4) {
        chan->name->setString("using_gpu");
        chan->value = m_shown->usingGpu ? 1.0f : 0.0f;
    }
}

bool YoloTOP::getInfoDATSize(OP_InfoDATSize* infoSize, void* reserved1)
{
    infoSize->rows = (int32_t)m_shown->detections.size() + 1;
    infoSize->cols = 14;
    infoSize->byColumn = false;
    return true;
}

void YoloTOP::getInfoDATEntries(int32_t index, int32_t nEntries, OP_InfoDATEntries* entries, void* reserved1)
{
    char buf[256];

    if (index == 0) {
        entries->values[0]->setString("id");
        entries->values[1]->setString("class_id");
        entries->values[2]->setString("class_name");
        entries->values[3]->setString("confidence");
        entries->values[4]->setString("x");
        entries->values[5]->setString("y");
        entries->values[6]->setString("w");
        entries->values[7]->setString("h");
        entries->values[8]->setString("norm_x");
        entries->values[9]->setString("norm_y");
        entries->values[10]->setString("norm_w");
        entries->values[11]->setString("norm_h");
        entries->values[12]->setString("td_x");
        entries->values[13]->setString("td_y");
        return;
    }

    const auto& dets = m_shown->detections;
    int detIdx = index - 1;
    if (detIdx >= 0 && detIdx < (int)dets.size()) {
        const auto& d = dets[detIdx];

        snprintf(buf, sizeof(buf), "%d", detIdx);
        entries->values[0]->setString(buf);

        snprintf(buf, sizeof(buf), "%d", d.classId);
        entries->values[1]->setString(buf);

        entries->values[2]->setString(d.className.c_str());

        snprintf(buf, sizeof(buf), "%.4f", d.confidence);
        entries->values[3]->setString(buf);

        snprintf(buf, sizeof(buf), "%d", d.box.x);
        entries->values[4]->setString(buf);

        snprintf(buf, sizeof(buf), "%d", d.box.y);
        entries->values[5]->setString(buf);

        snprintf(buf, sizeof(buf), "%d", d.box.width);
        entries->values[6]->setString(buf);

        snprintf(buf, sizeof(buf), "%d", d.box.height);
        entries->values[7]->setString(buf);

        snprintf(buf, sizeof(buf), "%.4f", d.normX);
        entries->values[8]->setString(buf);

        snprintf(buf, sizeof(buf), "%.4f", d.normY);
        entries->values[9]->setString(buf);

        snprintf(buf, sizeof(buf), "%.4f", d.normW);
        entries->values[10]->setString(buf);

        snprintf(buf, sizeof(buf), "%.4f", d.normH);
        entries->values[11]->setString(buf);

        snprintf(buf, sizeof(buf), "%.4f", d.normX - 0.5f);
        entries->values[12]->setString(buf);

        snprintf(buf, sizeof(buf), "%.4f", 0.5f - d.normY);
        entries->values[13]->setString(buf);
    }
}

void YoloTOP::buildDynamicMenu(const OP_Inputs* inputs, OP_BuildDynamicMenuInfo* info, void* reserved1)
{
    if (strcmp(info->name, "Installedmodel") != 0) return;
    info->addMenuEntry(kAutoModel, "Auto (newest added)");
    for (const auto& m : listInstalledModels()) {
        const std::string name = wideToUtf8(m.name);
        info->addMenuEntry(name.c_str(), name.c_str());
    }
}

void YoloTOP::setupParameters(OP_ParameterManager* manager, void* reserved1)
{
    {
        OP_StringParameter sp;
        sp.name = "Installedmodel";
        sp.label = "Model";
        sp.defaultValue = kAutoModel;
        if (g_hostHasDynamicMenus) {
            manager->appendDynamicStringMenu(sp);
        } else {
            // TD 2022: the list is filled once, when the node is created or the project is opened.
            std::vector<std::string> names = { kAutoModel };
            for (const auto& m : listInstalledModels()) names.push_back(wideToUtf8(m.name));
            std::vector<const char*> namePtrs, labelPtrs;
            for (const auto& n : names) namePtrs.push_back(n.c_str());
            labelPtrs = namePtrs;
            labelPtrs[0] = "Auto (newest added)";
            manager->appendStringMenu(sp, (int32_t)names.size(), namePtrs.data(), labelPtrs.data());
        }
    }
    {
        OP_NumericParameter np;
        np.name = "Getmodels";
        np.label = "Download Models";
        manager->appendPulse(np);
    }
    {
        OP_NumericParameter np;
        np.name = "Openfolder";
        np.label = "Open Models Folder";
        manager->appendPulse(np);
    }
    {
        OP_NumericParameter np;
        np.name = "Reload";
        np.label = "Reload Model";
        manager->appendPulse(np);
    }
    {
        OP_StringParameter sp;
        sp.name = "Model";
        sp.label = "Custom Model File"; // overrides the menu when set
        sp.defaultValue = "";
        manager->appendFile(sp);
    }
    {
        OP_StringParameter sp;
        sp.name = "Labels";
        sp.label = "Labels File (.txt)";
        sp.defaultValue = "";
        manager->appendFile(sp);
    }
    {
        OP_StringParameter sp;
        sp.name = "Device";
        sp.label = "Device";
        sp.defaultValue = "GPU";

        const char* names[] = { "GPU", "CPU" };
        const char* labels[] = { "GPU (DirectX 12)", "CPU" };
        manager->appendMenu(sp, 2, names, labels);
    }
    {
        OP_NumericParameter np;
        np.name = "Async";
        np.label = "Async Inference";
        np.defaultValues[0] = 1.0;
        manager->appendToggle(np);
    }
    {
        OP_StringParameter sp;
        sp.name = "Output";
        sp.label = "Output View";
        sp.defaultValue = "Overlay";

        const char* names[] = { "Overlay", "Color", "Mask", "Cutout" };
        const char* labels[] = {
            "Overlay (Color + Detections)",
            "Clean Color Only",
            "Segmentation Mask Only",
            "Cutout (Color x Mask)"
        };
        manager->appendMenu(sp, 4, names, labels);
    }
    {
        OP_NumericParameter np;
        np.name = "Extrabuffers";
        np.label = "Extra Buffers (Mask & Color)";
        np.defaultValues[0] = 1.0;
        manager->appendToggle(np);
    }
    {
        OP_NumericParameter np;
        np.name = "Confidence";
        np.label = "Confidence Threshold";
        np.defaultValues[0] = 0.25;
        np.minSliders[0] = 0.01;
        np.maxSliders[0] = 1.0;
        np.minValues[0] = 0.0;
        np.maxValues[0] = 1.0;
        np.clampMins[0] = true;
        np.clampMaxes[0] = true;
        manager->appendFloat(np);
    }
    {
        OP_NumericParameter np;
        np.name = "Nms";
        np.label = "NMS IOU Threshold";
        np.defaultValues[0] = 0.45;
        np.minSliders[0] = 0.01;
        np.maxSliders[0] = 1.0;
        np.minValues[0] = 0.0;
        np.maxValues[0] = 1.0;
        np.clampMins[0] = true;
        np.clampMaxes[0] = true;
        manager->appendFloat(np);
    }
    {
        OP_NumericParameter np;
        np.name = "Drawboxes";
        np.label = "Draw Bounding Boxes";
        np.defaultValues[0] = 1.0;
        manager->appendToggle(np);
    }
    {
        OP_NumericParameter np;
        np.name = "Drawlabels";
        np.label = "Draw Labels";
        np.defaultValues[0] = 1.0;
        manager->appendToggle(np);
    }
    {
        OP_NumericParameter np;
        np.name = "Drawmasks";
        np.label = "Draw Masks (Seg)";
        np.defaultValues[0] = 1.0;
        manager->appendToggle(np);
    }
    {
        OP_NumericParameter np;
        np.name = "Thickness";
        np.label = "Line Thickness";
        np.defaultValues[0] = 2;
        np.minSliders[0] = 1;
        np.maxSliders[0] = 10;
        np.minValues[0] = 1;
        np.maxValues[0] = 20;
        np.clampMins[0] = true;
        np.clampMaxes[0] = true;
        manager->appendInt(np);
    }
}

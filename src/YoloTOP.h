#pragma once

#include "TOP_CPlusPlusBase.h"
#include "YoloDetector.h"
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace TD;

class YoloTOP : public TOP_CPlusPlusBase
{
public:
    YoloTOP(const OP_NodeInfo* info, TOP_Context* context);
    virtual ~YoloTOP();

    virtual void getGeneralInfo(TOP_GeneralInfo*, const OP_Inputs*, void*) override;
    virtual void execute(TOP_Output*, const OP_Inputs*, void* reserved1) override;

    virtual int32_t getNumInfoCHOPChans(void* reserved1) override;
    virtual void getInfoCHOPChan(int32_t index, OP_InfoCHOPChan* chan, void* reserved1) override;

    // One row per object: pixel, normalized and TouchDesigner-centred coordinates, class, confidence
    virtual bool getInfoDATSize(OP_InfoDATSize* infoSize, void* reserved1) override;
    virtual void getInfoDATEntries(int32_t index, int32_t nEntries, OP_InfoDATEntries* entries, void* reserved1) override;

    virtual void setupParameters(OP_ParameterManager* manager, void* reserved1) override;
    virtual void buildDynamicMenu(const OP_Inputs* inputs, OP_BuildDynamicMenuInfo* info, void* reserved1) override;
    virtual void pulsePressed(const char* name, void* reserved1) override;
    virtual void getWarningString(OP_String* warning, void* reserved1) override;
    virtual void getErrorString(OP_String* error, void* reserved1) override;
    virtual void getInfoPopupString(OP_String* info, void* reserved1) override;

private:
    struct Job {
        std::vector<uint8_t> frame; // BGRA, top row first
        int width = 0;
        int height = 0;
        std::string modelPath;
        std::string labelsPath;
        int device = 0;
        float conf = 0.25f;
        float nms = 0.45f;
        bool forceReload = false;
    };

    // Immutable once published by the worker.
    struct Result {
        std::vector<Detection> detections;
        std::vector<uint8_t> mask; // 0 or 255 per pixel, empty for detect-only models
        int width = 0;
        int height = 0;
        float inferenceMs = 0.0f;
        bool usingGpu = false;
        std::string modelPath;
        std::string error;
        std::string warning;
    };

    void workerLoop();
    std::shared_ptr<Result> process(const Job& job);
    template <class Fill>
    void upload(TOP_Output* output, const OP_TextureDesc& inputDesc, uint32_t colorBufferIndex, Fill fill);

    // Main thread only
    TOP_Context* m_context;
    int32_t m_executeCount = 0;
    float m_fps = 0.0f;
    std::chrono::high_resolution_clock::time_point m_lastFrameTime;
    std::string m_autoModel;
    bool m_noModel = false;
    bool m_forceReload = false;
    std::shared_ptr<const Result> m_shown;
    std::vector<uint8_t> m_overlay;
    std::vector<uint8_t> m_resizedMask;

    // Worker thread only
    YoloDetector m_detector;
    std::string m_loadedModelPath;
    std::string m_loadedLabelsPath;
    int m_loadedDevice = -1;
    std::string m_loadError;
    std::string m_labelsWarning;

    // Shared, guarded by m_mutex
    std::mutex m_mutex;
    std::condition_variable m_jobCv;
    std::condition_variable m_doneCv;
    bool m_workerShouldExit = false;
    bool m_workerBusy = false;
    bool m_jobPending = false;
    Job m_job;
    std::shared_ptr<const Result> m_latest;

    std::thread m_workerThread;
};

#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif

#ifndef ORT_API_MANUAL_INIT
#define ORT_API_MANUAL_INIT
#endif

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <onnxruntime_cxx_api.h>

struct YoloBox {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

struct YoloColor {
    uint8_t b = 0;
    uint8_t g = 0;
    uint8_t r = 0;
};

struct Detection {
    int classId = 0;
    std::string className;
    float confidence = 0.0f;
    YoloBox box;                // Pixel coordinates in original image (top-left x, y, width, height)
    float normX = 0.0f;         // Center X normalized (0.0 to 1.0)
    float normY = 0.0f;         // Center Y normalized (0.0 to 1.0)
    float normW = 0.0f;         // Width normalized (0.0 to 1.0)
    float normH = 0.0f;         // Height normalized (0.0 to 1.0)
    YoloColor color;            // Display color
    std::vector<uint8_t> mask;  // Binary instance mask inside `box` (size = box.width * box.height, 0 or 255)
};

struct OrtRuntime;

// Runs Ultralytics detect / segment ONNX models. Not thread-safe: use from one thread.
class YoloDetector {
public:
    enum class BackendDevice {
        GPU = 0,    // DirectML: any DirectX 12 GPU (NVIDIA, AMD, Intel)
        CPU = 1
    };

    YoloDetector();

    // Falls back to CPU, and sets getLastWarning(), if the GPU cannot run the model.
    bool loadModel(const std::string& modelPath, BackendDevice device = BackendDevice::GPU);

    // One class name per line. An empty path restores the names stored in the model.
    bool setClassNames(const std::string& labelsPath);

    // Input is a top-down BGR (channels=3) or BGRA (channels=4) buffer. Check getLastError() afterwards.
    std::vector<Detection> detect(const uint8_t* imageData, int width, int height, int channels,
                                  float confThreshold = 0.25f, float nmsThreshold = 0.45f);

    // Draw detections directly on BGR or BGRA buffer
    static void drawDetections(uint8_t* imageData, int width, int height, int channels,
                               const std::vector<Detection>& detections,
                               bool drawBoxes = true, bool drawLabels = true, bool drawMasks = true, int thickness = 2);

    // Nearest-neighbour resize for masks
    static void resizeBuffer(const uint8_t* src, int srcW, int srcH, int channels,
                             std::vector<uint8_t>& dst, int dstW, int dstH);

    bool isLoaded() const { return m_modelLoaded; }
    bool isUsingGpu() const { return m_usingGpu; }
    bool hasSegmentation() const { return m_hasSegmentation; }
    float getLastInferenceTimeMs() const { return m_lastInferenceTimeMs; }
    const std::string& getLastError() const { return m_lastError; }
    const std::string& getLastWarning() const { return m_lastWarning; }

    // Union of all instance masks of the last detect(), 0 or 255 per pixel. Empty for detect-only models.
    const std::vector<uint8_t>& getFullSegmentationMask() const { return m_fullMaskGray; }

private:
    void createSession(const OrtRuntime& rt, const std::wstring& path, bool gpu);
    void inspectModel();
    std::string classNameFor(int classId) const;
    void preprocessLetterboxCHW(const uint8_t* src, int srcW, int srcH, int channels,
                                float& scale, float& padX, float& padY);

    std::unique_ptr<Ort::Session> m_session;
    bool m_modelLoaded = false;
    bool m_usingGpu = false;
    bool m_hasSegmentation = false;
    std::string m_lastError;
    std::string m_lastWarning;

    int m_inputWidth = 640;
    int m_inputHeight = 640;
    float m_lastInferenceTimeMs = 0.0f;

    std::string m_inputName;
    std::vector<std::string> m_outputNames;
    std::vector<float> m_inputTensorValues;

    // Reusable buffers (zero per-frame heap churn)
    std::vector<int> m_xLow, m_xHigh;
    std::vector<float> m_wx0, m_wx1;
    std::vector<float> m_protoRoiSig;
    std::vector<uint8_t> m_fullMaskGray;

    std::vector<std::string> m_modelNames;
    std::vector<std::string> m_customNames;
    std::vector<YoloColor> m_colors;
};

#include "YoloDetector.h"
#include "OnnxConvert.h"
#include "OrtRuntime.h"
#include <dml_provider_factory.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <thread>

// Compact 5x7 ASCII bitmap font (32..126, column-major 5 bytes per char, LSB=top row)
static const uint8_t kFont5x7[][5] = {
    {0x00,0x00,0x00,0x00,0x00}, // ' '
    {0x00,0x00,0x5F,0x00,0x00}, // '!'
    {0x00,0x07,0x00,0x07,0x00}, // '"'
    {0x14,0x7F,0x14,0x7F,0x14}, // '#'
    {0x24,0x2A,0x7F,0x2A,0x12}, // '$'
    {0x23,0x13,0x08,0x64,0x62}, // '%'
    {0x36,0x49,0x55,0x22,0x50}, // '&'
    {0x00,0x05,0x03,0x00,0x00}, // '''
    {0x00,0x1C,0x22,0x41,0x00}, // '('
    {0x00,0x41,0x22,0x1C,0x00}, // ')'
    {0x14,0x08,0x3E,0x08,0x14}, // '*'
    {0x08,0x08,0x3E,0x08,0x08}, // '+'
    {0x00,0x50,0x30,0x00,0x00}, // ','
    {0x08,0x08,0x08,0x08,0x08}, // '-'
    {0x00,0x60,0x60,0x00,0x00}, // '.'
    {0x20,0x10,0x08,0x04,0x02}, // '/'
    {0x3E,0x51,0x49,0x45,0x3E}, // '0'
    {0x00,0x42,0x7F,0x40,0x00}, // '1'
    {0x42,0x61,0x51,0x49,0x46}, // '2'
    {0x21,0x41,0x45,0x4B,0x31}, // '3'
    {0x18,0x14,0x12,0x7F,0x10}, // '4'
    {0x27,0x45,0x45,0x45,0x39}, // '5'
    {0x3C,0x4A,0x49,0x49,0x30}, // '6'
    {0x01,0x71,0x09,0x05,0x03}, // '7'
    {0x36,0x49,0x49,0x49,0x36}, // '8'
    {0x06,0x49,0x49,0x29,0x1E}, // '9'
    {0x00,0x36,0x36,0x00,0x00}, // ':'
    {0x00,0x56,0x36,0x00,0x00}, // ';'
    {0x08,0x14,0x22,0x41,0x00}, // '<'
    {0x14,0x14,0x14,0x14,0x14}, // '='
    {0x00,0x41,0x22,0x14,0x08}, // '>'
    {0x02,0x01,0x51,0x09,0x06}, // '?'
    {0x32,0x49,0x79,0x41,0x3E}, // '@'
    {0x7E,0x11,0x11,0x11,0x7E}, // 'A'
    {0x7F,0x49,0x49,0x49,0x36}, // 'B'
    {0x3E,0x41,0x41,0x41,0x22}, // 'C'
    {0x7F,0x41,0x41,0x22,0x1C}, // 'D'
    {0x7F,0x49,0x49,0x49,0x41}, // 'E'
    {0x7F,0x09,0x09,0x09,0x01}, // 'F'
    {0x3E,0x41,0x49,0x49,0x7A}, // 'G'
    {0x7F,0x08,0x08,0x08,0x7F}, // 'H'
    {0x00,0x41,0x7F,0x41,0x00}, // 'I'
    {0x20,0x40,0x41,0x3F,0x01}, // 'J'
    {0x7F,0x08,0x14,0x22,0x41}, // 'K'
    {0x7F,0x40,0x40,0x40,0x40}, // 'L'
    {0x7F,0x02,0x0C,0x02,0x7F}, // 'M'
    {0x7F,0x04,0x08,0x10,0x7F}, // 'N'
    {0x3E,0x41,0x41,0x41,0x3E}, // 'O'
    {0x7F,0x09,0x09,0x09,0x06}, // 'P'
    {0x3E,0x41,0x51,0x21,0x5E}, // 'Q'
    {0x7F,0x09,0x19,0x29,0x46}, // 'R'
    {0x46,0x49,0x49,0x49,0x31}, // 'S'
    {0x01,0x01,0x7F,0x01,0x01}, // 'T'
    {0x3F,0x40,0x40,0x40,0x3F}, // 'U'
    {0x1F,0x20,0x40,0x20,0x1F}, // 'V'
    {0x3F,0x40,0x38,0x40,0x3F}, // 'W'
    {0x63,0x14,0x08,0x14,0x63}, // 'X'
    {0x07,0x08,0x70,0x08,0x07}, // 'Y'
    {0x61,0x51,0x49,0x45,0x43}, // 'Z'
    {0x00,0x7F,0x41,0x41,0x00}, // '['
    {0x02,0x04,0x08,0x10,0x20}, // '\'
    {0x00,0x41,0x41,0x7F,0x00}, // ']'
    {0x04,0x02,0x01,0x02,0x04}, // '^'
    {0x40,0x40,0x40,0x40,0x40}, // '_'
    {0x00,0x01,0x02,0x04,0x00}, // '`'
    {0x20,0x54,0x54,0x54,0x78}, // 'a'
    {0x7F,0x48,0x44,0x44,0x38}, // 'b'
    {0x38,0x44,0x44,0x44,0x20}, // 'c'
    {0x38,0x44,0x44,0x48,0x7F}, // 'd'
    {0x38,0x54,0x54,0x54,0x18}, // 'e'
    {0x08,0x7E,0x09,0x01,0x02}, // 'f'
    {0x0C,0x52,0x52,0x52,0x3E}, // 'g'
    {0x7F,0x08,0x04,0x04,0x78}, // 'h'
    {0x00,0x44,0x7D,0x40,0x00}, // 'i'
    {0x20,0x40,0x44,0x3D,0x00}, // 'j'
    {0x7F,0x10,0x28,0x44,0x00}, // 'k'
    {0x00,0x41,0x7F,0x40,0x00}, // 'l'
    {0x7C,0x04,0x18,0x04,0x78}, // 'm'
    {0x7C,0x08,0x04,0x04,0x78}, // 'n'
    {0x38,0x44,0x44,0x44,0x38}, // 'o'
    {0x7C,0x14,0x14,0x14,0x08}, // 'p'
    {0x08,0x14,0x14,0x18,0x7C}, // 'q'
    {0x7C,0x08,0x04,0x04,0x08}, // 'r'
    {0x48,0x54,0x54,0x54,0x20}, // 's'
    {0x04,0x3F,0x44,0x40,0x20}, // 't'
    {0x3C,0x40,0x40,0x20,0x7C}, // 'u'
    {0x1C,0x20,0x40,0x20,0x1C}, // 'v'
    {0x3C,0x40,0x30,0x40,0x3C}, // 'w'
    {0x44,0x28,0x10,0x28,0x44}, // 'x'
    {0x0C,0x50,0x50,0x50,0x3C}, // 'y'
    {0x44,0x64,0x54,0x4C,0x44}, // 'z'
    {0x00,0x08,0x36,0x41,0x00}, // '{'
    {0x00,0x00,0x7F,0x00,0x00}, // '|'
    {0x00,0x41,0x36,0x08,0x00}, // '}'
    {0x10,0x08,0x08,0x10,0x08}  // '~'
};

static inline float fastSigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static float boxIoU(const YoloBox& a, const YoloBox& b) {
    int x1 = std::max(a.x, b.x);
    int y1 = std::max(a.y, b.y);
    int x2 = std::min(a.x + a.width, b.x + b.width);
    int y2 = std::min(a.y + a.height, b.y + b.height);
    int interW = std::max(0, x2 - x1);
    int interH = std::max(0, y2 - y1);
    float interArea = (float)interW * (float)interH;
    if (interArea <= 0.0f) return 0.0f;
    float areaA = (float)a.width * (float)a.height;
    float areaB = (float)b.width * (float)b.height;
    return interArea / (areaA + areaB - interArea + 1e-6f);
}

// Per-class NMS (same as Ultralytics): a person holding a phone must not suppress the phone.
static std::vector<int> nmsBoxes(const std::vector<YoloBox>& boxes, const std::vector<float>& scores,
                                 const std::vector<int>& classIds, float iouThresh, size_t maxKept) {
    std::vector<int> order;
    order.reserve(boxes.size());
    for (int i = 0; i < (int)boxes.size(); ++i) {
        order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return scores[a] > scores[b];
    });

    std::vector<int> kept;
    std::vector<uint8_t> suppressed(boxes.size(), 0);
    for (int i = 0; i < (int)order.size(); ++i) {
        int idx = order[i];
        if (suppressed[idx]) continue;
        kept.push_back(idx);
        if (kept.size() >= maxKept) break;
        for (int j = i + 1; j < (int)order.size(); ++j) {
            int jdx = order[j];
            if (!suppressed[jdx] && classIds[idx] == classIds[jdx] && boxIoU(boxes[idx], boxes[jdx]) > iouThresh) {
                suppressed[jdx] = 1;
            }
        }
    }
    return kept;
}

static constexpr size_t kMaxDetections = 300;

static const char* const kCocoNames[80] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
};

// Parses the class dictionary Ultralytics embeds in the model: {0: 'person', 1: "driver's seat"}
static std::vector<std::string> parseNamesMetadata(const std::string& s) {
    std::vector<std::string> names;
    size_t i = 0;
    while (i < s.size()) {
        if (!isdigit((unsigned char)s[i])) { ++i; continue; }
        size_t id = 0;
        while (i < s.size() && isdigit((unsigned char)s[i])) id = id * 10 + (size_t)(s[i++] - '0');
        while (i < s.size() && s[i] != '\'' && s[i] != '"') ++i;
        if (i >= s.size() || id > 100000) break;
        const char quote = s[i++];
        std::string name;
        while (i < s.size() && s[i] != quote) {
            if (s[i] == '\\' && i + 1 < s.size()) ++i;
            name += s[i++];
        }
        ++i;
        if (names.size() <= id) names.resize(id + 1);
        names[id] = name;
    }
    return names;
}

// Reads the .onnx file. New exporters stamp files as ONNX IR 10+, which the bundled runtime refuses
// by number alone although YOLO models use none of the additions, so lower the stamp in memory.
static std::vector<char> readModel(const std::wstring& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = file ? (std::streamoff)file.tellg() : 0;
    std::vector<char> data((size_t)std::max<std::streamoff>(size, 0));
    file.seekg(0);
    if (data.empty() || !file.read(data.data(), size)) throw std::runtime_error("the file could not be read");

    constexpr char kIrVersionTag = 0x08; // protobuf field 1, varint: always written first
    constexpr char kMaxIrVersion = 9;
    if (data.size() > 2 && data[0] == kIrVersionTag && data[1] > kMaxIrVersion) data[1] = kMaxIrVersion;
    return data;
}

YoloDetector::YoloDetector() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(60, 240);
    for (size_t i = 0; i < 200; ++i) {
        YoloColor c;
        c.b = (uint8_t)dist(rng);
        c.g = (uint8_t)dist(rng);
        c.r = (uint8_t)dist(rng);
        m_colors.push_back(c);
    }
}

bool YoloDetector::setClassNames(const std::string& labelsPath) {
    m_customNames.clear();
    if (labelsPath.empty()) return true;

    std::ifstream file(utf8ToWide(labelsPath));
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) m_customNames.push_back(line);
    }
    return !m_customNames.empty();
}

std::string YoloDetector::classNameFor(int classId) const {
    const auto& names = m_customNames.empty() ? m_modelNames : m_customNames;
    if (classId >= 0 && classId < (int)names.size() && !names[classId].empty()) return names[classId];
    return "class_" + std::to_string(classId);
}

void YoloDetector::createSession(const OrtRuntime& rt, const std::wstring& path, bool gpu) {
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);

    if (gpu) {
        if (!rt.dmlError.empty()) throw std::runtime_error(rt.dmlError);
        options.DisableMemPattern(); // required by DirectML

        // Adapter 0 is the integrated GPU on many laptops, so ask for the fastest one instead.
        const OrtDmlApi* dml = nullptr;
        Ort::ThrowOnError(Ort::GetApi().GetExecutionProviderApi("DML", ORT_API_VERSION, (const void**)&dml));
        OrtDmlDeviceOptions device{ OrtDmlPerformancePreference::HighPerformance, OrtDmlDeviceFilter::Gpu };
        OrtStatus* status = dml->SessionOptionsAppendExecutionProvider_DML2(options, &device);
        if (status) {
            Ort::GetApi().ReleaseStatus(status);
            Ort::ThrowOnError(dml->SessionOptionsAppendExecutionProvider_DML(options, 0));
        }
    } else {
        // Leave cores free for TouchDesigner, and do not spin between frames.
        options.SetIntraOpNumThreads((int)std::max(1u, std::thread::hardware_concurrency() / 2));
        options.AddConfigEntry("session.intra_op.allow_spinning", "0");
    }

    const std::vector<char> original = readModel(path);
    const std::vector<char> converted = convertToOpset17(original);
    if (!converted.empty()) {
        try {
            m_session = std::make_unique<Ort::Session>(*rt.env, converted.data(), converted.size(), options);
            return;
        } catch (const Ort::Exception&) {
            // Uses something opset 17 does not have. Slower, but the original may still run.
        }
    }
    constexpr int kMaxOpset = 20;
    if (onnxOpset(original) > kMaxOpset)
        throw std::runtime_error("this model uses a newer ONNX version that could not be converted, export it with opset=17");
    m_session = std::make_unique<Ort::Session>(*rt.env, original.data(), original.size(), options);
}

void YoloDetector::inspectModel() {
    Ort::AllocatorWithDefaultOptions allocator;

    if (m_session->GetInputCount() != 1) throw std::runtime_error("expected a model with exactly one image input");
    m_inputName = m_session->GetInputNameAllocated(0, allocator).get();

    auto inType = m_session->GetInputTypeInfo(0);
    if (inType.GetONNXType() != ONNX_TYPE_TENSOR) throw std::runtime_error("the model input is not an image tensor");
    auto inInfo = inType.GetTensorTypeAndShapeInfo();
    if (inInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("half precision (FP16) models are not supported, export with half=False");
    const auto shape = inInfo.GetShape();
    if (shape.size() != 4 || (shape[1] > 0 && shape[1] != 3) || shape[0] > 1)
        throw std::runtime_error("expected an input of shape [1, 3, height, width]");
    m_inputHeight = shape[2] > 0 ? (int)shape[2] : 640;
    m_inputWidth = shape[3] > 0 ? (int)shape[3] : 640;

    m_outputNames.clear();
    for (size_t i = 0; i < m_session->GetOutputCount(); ++i)
        m_outputNames.push_back(m_session->GetOutputNameAllocated(i, allocator).get());

    auto meta = m_session->GetModelMetadata();
    auto lookup = [&](const char* key) {
        auto v = meta.LookupCustomMetadataMapAllocated(key, allocator);
        return v ? std::string(v.get()) : std::string();
    };
    const std::string task = lookup("task");
    if (!task.empty() && task != "detect" && task != "segment")
        throw std::runtime_error("this is a '" + task + "' model, only detect and segment models are supported");

    m_modelNames = parseNamesMetadata(lookup("names"));
    if (m_modelNames.empty()) m_modelNames.assign(std::begin(kCocoNames), std::end(kCocoNames));
}

bool YoloDetector::loadModel(const std::string& modelPath, BackendDevice device) {
    m_lastError.clear();
    m_lastWarning.clear();
    m_hasSegmentation = false;
    m_modelLoaded = false;
    m_usingGpu = false;
    m_session.reset(); // free the old model's VRAM before loading the next one

    const std::wstring path = utf8ToWide(modelPath);
    if (!fileExists(path)) {
        m_lastError = "Model file not found: " + modelPath;
        return false;
    }
    OrtRuntime* rt = OrtRuntime::get(m_lastError);
    if (!rt) return false;

    try {
        bool gpu = device == BackendDevice::GPU;
        if (gpu) {
            try {
                createSession(*rt, path, true);
                inspectModel();
            } catch (const std::exception& gpuError) {
                // Only blame the GPU if the same model works on the CPU.
                const std::string reason = gpuError.what();
                gpu = false;
                createSession(*rt, path, false);
                inspectModel();
                m_lastWarning = "GPU unavailable, running on CPU (slow): " + reason;
            }
        } else {
            createSession(*rt, path, false);
            inspectModel();
        }

        // One blank run: compiles the GPU graph now rather than on the first live frame,
        // and proves that the output layout is one we can decode.
        const std::vector<uint8_t> blank((size_t)64 * 64 * 4, 0);
        m_modelLoaded = true;
        detect(blank.data(), 64, 64, 4, 0.99f, 0.45f);
        if (!m_lastError.empty() && gpu) {
            m_lastWarning = "GPU unavailable, running on CPU (slow): " + m_lastError;
            gpu = false;
            createSession(*rt, path, false);
            detect(blank.data(), 64, 64, 4, 0.99f, 0.45f);
        }
        m_usingGpu = gpu;
        if (!m_lastError.empty()) throw std::runtime_error(m_lastError);
        return true;
    } catch (const std::exception& e) {
        m_lastError = "Could not load " + modelPath + ": " + e.what();
        m_lastWarning.clear();
        m_modelLoaded = false;
        m_usingGpu = false;
        m_session.reset();
        return false;
    }
}

void YoloDetector::preprocessLetterboxCHW(const uint8_t* src, int srcW, int srcH, int channels,
                                         float& scale, float& padX, float& padY) {
    scale = std::min((float)m_inputWidth / (float)srcW, (float)m_inputHeight / (float)srcH);
    int newUnpadW = std::min((int)std::round(srcW * scale), m_inputWidth);
    int newUnpadH = std::min((int)std::round(srcH * scale), m_inputHeight);

    padX = (m_inputWidth - newUnpadW) * 0.5f;
    padY = (m_inputHeight - newUnpadH) * 0.5f;

    int x0 = std::max(0, std::min((int)std::round(padX), m_inputWidth - newUnpadW));
    int y0 = std::max(0, std::min((int)std::round(padY), m_inputHeight - newUnpadH));

    size_t inArea = (size_t)m_inputWidth * m_inputHeight;
    if (m_inputTensorValues.size() != 3 * inArea) {
        m_inputTensorValues.resize(3 * inArea);
    }

    constexpr float kPadVal = 114.0f / 255.0f;
    std::fill(m_inputTensorValues.begin(), m_inputTensorValues.end(), kPadVal);

    float* rChannel = m_inputTensorValues.data();
    float* gChannel = rChannel + inArea;
    float* bChannel = gChannel + inArea;

    // Precompute horizontal bilinear interpolation lookup tables
    m_xLow.resize(newUnpadW);
    m_xHigh.resize(newUnpadW);
    m_wx0.resize(newUnpadW);
    m_wx1.resize(newUnpadW);

    const float scaleX = (float)srcW / (float)newUnpadW;
    const float scaleY = (float)srcH / (float)newUnpadH;

    for (int dx = 0; dx < newUnpadW; ++dx) {
        float fx = ((float)dx + 0.5f) * scaleX - 0.5f;
        int ix = (int)std::floor(fx);
        float wx = fx - (float)ix;
        if (ix < 0) { ix = 0; wx = 0.0f; }
        int ix1 = ix + 1;
        if (ix >= srcW - 1) { ix = srcW - 1; ix1 = srcW - 1; wx = 0.0f; }
        m_xLow[dx] = ix * channels;
        m_xHigh[dx] = ix1 * channels;
        m_wx1[dx] = wx;
        m_wx0[dx] = 1.0f - wx;
    }

    constexpr float kInv255 = 1.0f / 255.0f;
    const int srcStride = srcW * channels;

    for (int dy = 0; dy < newUnpadH; ++dy) {
        float fy = ((float)dy + 0.5f) * scaleY - 0.5f;
        int iy = (int)std::floor(fy);
        float wy1 = fy - (float)iy;
        if (iy < 0) { iy = 0; wy1 = 0.0f; }
        int iy1 = iy + 1;
        if (iy >= srcH - 1) { iy = srcH - 1; iy1 = srcH - 1; wy1 = 0.0f; }
        const float wy0 = 1.0f - wy1;

        const uint8_t* row0 = src + (size_t)iy * srcStride;
        const uint8_t* row1 = src + (size_t)iy1 * srcStride;
        const size_t dstRowOffset = (size_t)(y0 + dy) * m_inputWidth + x0;

        for (int dx = 0; dx < newUnpadW; ++dx) {
            const int xl = m_xLow[dx];
            const int xh = m_xHigh[dx];
            const float w00 = m_wx0[dx] * wy0 * kInv255;
            const float w10 = m_wx1[dx] * wy0 * kInv255;
            const float w01 = m_wx0[dx] * wy1 * kInv255;
            const float w11 = m_wx1[dx] * wy1 * kInv255;

            const uint8_t* p00 = row0 + xl;
            const uint8_t* p10 = row0 + xh;
            const uint8_t* p01 = row1 + xl;
            const uint8_t* p11 = row1 + xh;

            const size_t dstIdx = dstRowOffset + dx;
            bChannel[dstIdx] = p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11;
            gChannel[dstIdx] = p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11;
            rChannel[dstIdx] = p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11;
        }
    }
}

static void reconstructMaskROI(
    const float* maskWeights, int protoChannels,
    const float* protoData, int protoH, int protoW,
    float protoPadX, float protoPadY, float protoUnpadW, float protoUnpadH,
    int imgW, int imgH, const YoloBox& box,
    std::vector<float>& protoRoiSig,
    std::vector<uint8_t>& outInstanceMask,
    std::vector<uint8_t>& fullMaskGray)
{
    const float sx = protoUnpadW / (float)imgW;
    const float sy = protoUnpadH / (float)imgH;

    // Exact proto region covered by `box` (+1 border for bilinear sampling)
    float fxMin = protoPadX + ((float)box.x + 0.5f) * sx - 0.5f;
    float fxMax = protoPadX + ((float)(box.x + box.width - 1) + 0.5f) * sx - 0.5f;
    float fyMin = protoPadY + ((float)box.y + 0.5f) * sy - 0.5f;
    float fyMax = protoPadY + ((float)(box.y + box.height - 1) + 0.5f) * sy - 0.5f;

    int pxMin = std::max(0, (int)std::floor(fxMin));
    int pxMax = std::min(protoW - 1, (int)std::ceil(fxMax));
    int pyMin = std::max(0, (int)std::floor(fyMin));
    int pyMax = std::min(protoH - 1, (int)std::ceil(fyMax));

    if ((int)protoRoiSig.size() < protoW * protoH) {
        protoRoiSig.resize((size_t)protoW * protoH);
    }

    const int protoArea = protoH * protoW;
    for (int py = pyMin; py <= pyMax; ++py) {
        const int rowBase = py * protoW;
        for (int px = pxMin; px <= pxMax; ++px) {
            const int pIdx = rowBase + px;
            float sum = 0.0f;
            for (int c = 0; c < protoChannels; ++c) {
                sum += maskWeights[c] * protoData[(size_t)c * protoArea + pIdx];
            }
            protoRoiSig[pIdx] = fastSigmoid(sum);
        }
    }

    outInstanceMask.resize((size_t)box.width * box.height);

    for (int dy = 0; dy < box.height; ++dy) {
        float fy = protoPadY + ((float)(box.y + dy) + 0.5f) * sy - 0.5f;
        int iy = (int)std::floor(fy);
        float wy1 = fy - (float)iy;
        if (iy < 0) { iy = 0; wy1 = 0.0f; }
        int iy1 = iy + 1;
        if (iy >= protoH - 1) { iy = protoH - 1; iy1 = protoH - 1; wy1 = 0.0f; }
        const float wy0 = 1.0f - wy1;

        const float* pRow0 = protoRoiSig.data() + iy * protoW;
        const float* pRow1 = protoRoiSig.data() + iy1 * protoW;
        const size_t fullRowBase = (size_t)(box.y + dy) * imgW + box.x;
        uint8_t* instRow = outInstanceMask.data() + (size_t)dy * box.width;

        for (int dx = 0; dx < box.width; ++dx) {
            float fx = protoPadX + ((float)(box.x + dx) + 0.5f) * sx - 0.5f;
            int ix = (int)std::floor(fx);
            float wx1 = fx - (float)ix;
            if (ix < 0) { ix = 0; wx1 = 0.0f; }
            int ix1 = ix + 1;
            if (ix >= protoW - 1) { ix = protoW - 1; ix1 = protoW - 1; wx1 = 0.0f; }
            const float wx0 = 1.0f - wx1;

            float val = (pRow0[ix] * wx0 + pRow0[ix1] * wx1) * wy0 +
                        (pRow1[ix] * wx0 + pRow1[ix1] * wx1) * wy1;

            if (val > 0.5f) {
                instRow[dx] = 255;
                fullMaskGray[fullRowBase + dx] = 255;
            } else {
                instRow[dx] = 0;
            }
        }
    }
}

std::vector<Detection> YoloDetector::detect(const uint8_t* imageData, int width, int height, int channels,
                                            float confThreshold, float nmsThreshold) {
    std::vector<Detection> detections;
    if (!m_modelLoaded || !m_session || !imageData || width <= 0 || height <= 0 || (channels != 3 && channels != 4)) {
        return detections;
    }
    m_lastError.clear();
    const auto startTime = std::chrono::high_resolution_clock::now();

    try {
        float scale = 1.0f, padX = 0.0f, padY = 0.0f;
        preprocessLetterboxCHW(imageData, width, height, channels, scale, padX, padY);

        const int64_t inShape[] = { 1, 3, m_inputHeight, m_inputWidth };
        Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input = Ort::Value::CreateTensor<float>(
            memInfo, m_inputTensorValues.data(), m_inputTensorValues.size(), inShape, 4);

        const char* inName = m_inputName.c_str();
        std::vector<const char*> outNames;
        for (const auto& name : m_outputNames) outNames.push_back(name.c_str());

        auto outputs = m_session->Run(Ort::RunOptions{ nullptr }, &inName, &input, 1, outNames.data(), outNames.size());

        // Predictions are the 3D output, mask prototypes the 4D one.
        const float* pred = nullptr;
        const float* proto = nullptr;
        std::vector<int64_t> predShape, protoShape;
        for (auto& out : outputs) {
            auto info = out.GetTensorTypeAndShapeInfo();
            if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) continue;
            auto shape = info.GetShape();
            if (shape.size() == 3 && !pred) { pred = out.GetTensorData<float>(); predShape = shape; }
            if (shape.size() == 4 && !proto) { proto = out.GetTensorData<float>(); protoShape = shape; }
        }
        if (!pred) throw std::runtime_error("unsupported model output, export it with Ultralytics as a detect or segment model");

        const int protoC = proto ? (int)protoShape[1] : 0;
        const int protoH = proto ? (int)protoShape[2] : 0;
        const int protoW = proto ? (int)protoShape[3] : 0;
        const float protoPadX = padX * protoW / m_inputWidth;
        const float protoPadY = padY * protoH / m_inputHeight;
        const float protoUnpadW = std::max(1.0f, protoW - 2.0f * protoPadX);
        const float protoUnpadH = std::max(1.0f, protoH - 2.0f * protoPadY);

        m_hasSegmentation = proto != nullptr;
        m_fullMaskGray.assign(proto ? (size_t)width * height : 0, 0);

        std::vector<YoloBox> boxes;
        std::vector<float> scores;
        std::vector<int> classIds;
        std::vector<int> rows;
        auto addBox = [&](float x1, float y1, float x2, float y2, float score, int classId, int row) {
            const float maxW = (float)width, maxH = (float)height;
            const int left   = (int)std::round(std::clamp((x1 - padX) / scale, 0.0f, maxW));
            const int top    = (int)std::round(std::clamp((y1 - padY) / scale, 0.0f, maxH));
            const int right  = (int)std::round(std::clamp((x2 - padX) / scale, 0.0f, maxW));
            const int bottom = (int)std::round(std::clamp((y2 - padY) / scale, 0.0f, maxH));
            if (right <= left || bottom <= top) return;
            boxes.push_back({ left, top, right - left, bottom - top });
            scores.push_back(score);
            classIds.push_back(classId);
            rows.push_back(row);
        };

        // End-to-end heads (YOLOv10, YOLO26, nms=True): [1, proposals, x1 y1 x2 y2 score class (+ coeffs)], already de-duplicated.
        // Classic heads (v8, v9, 11, 12):               [1, cx cy w h (+ classes) (+ coeffs), proposals]
        const bool endToEnd = predShape[2] == 6 + protoC;
        const int n = (int)(endToEnd ? predShape[1] : predShape[2]);
        const int numFeatures = (int)(endToEnd ? predShape[2] : predShape[1]);
        const int numClasses = numFeatures - 4 - protoC;
        std::vector<int> kept;

        if (endToEnd) {
            for (int i = 0; i < n; ++i) {
                const float* r = pred + (size_t)i * numFeatures;
                if (r[4] >= confThreshold && r[4] > 0.0f) addBox(r[0], r[1], r[2], r[3], r[4], (int)r[5], i);
            }
            for (int i = 0; i < (int)boxes.size(); ++i) kept.push_back(i);
        } else {
            if (numClasses <= 0) throw std::runtime_error("unsupported model output layout");
            auto at = [&](int feature, int p) { return pred[(size_t)feature * n + p]; };
            for (int p = 0; p < n; ++p) {
                float best = 0.0f;
                int bestClass = -1;
                for (int c = 0; c < numClasses; ++c) {
                    const float s = at(4 + c, p);
                    if (s > best) { best = s; bestClass = c; }
                }
                if (bestClass < 0 || best < confThreshold) continue;
                const float cx = at(0, p), cy = at(1, p), hw = at(2, p) * 0.5f, hh = at(3, p) * 0.5f;
                addBox(cx - hw, cy - hh, cx + hw, cy + hh, best, bestClass, p);
            }
            kept = nmsBoxes(boxes, scores, classIds, nmsThreshold, kMaxDetections);
        }

        std::vector<float> coeffs(protoC);
        for (int idx : kept) {
            Detection d;
            d.classId = classIds[idx];
            d.className = classNameFor(d.classId);
            d.confidence = scores[idx];
            d.box = boxes[idx];
            d.normX = (d.box.x + d.box.width * 0.5f) / width;
            d.normY = (d.box.y + d.box.height * 0.5f) / height;
            d.normW = d.box.width / (float)width;
            d.normH = d.box.height / (float)height;
            d.color = m_colors[std::max(0, d.classId) % m_colors.size()];

            if (proto) {
                for (int c = 0; c < protoC; ++c) {
                    coeffs[c] = endToEnd ? pred[(size_t)rows[idx] * numFeatures + 6 + c]
                                         : pred[(size_t)(4 + numClasses + c) * n + rows[idx]];
                }
                reconstructMaskROI(coeffs.data(), protoC, proto, protoH, protoW,
                                   protoPadX, protoPadY, protoUnpadW, protoUnpadH,
                                   width, height, d.box, m_protoRoiSig, d.mask, m_fullMaskGray);
            }
            detections.push_back(std::move(d));
        }
    } catch (const std::exception& e) {
        m_lastError = e.what();
        detections.clear();
    }

    m_lastInferenceTimeMs = std::chrono::duration<float, std::milli>(
        std::chrono::high_resolution_clock::now() - startTime).count();
    return detections;
}

static void fillRect(uint8_t* img, int w, int h, int ch, int x0, int y0, int rw, int rh, YoloColor col) {
    int x1 = std::min(w, x0 + rw);
    int y1 = std::min(h, y0 + rh);
    x0 = std::max(0, x0);
    y0 = std::max(0, y0);
    if (x0 >= x1 || y0 >= y1) return;

    for (int y = y0; y < y1; ++y) {
        uint8_t* row = img + ((size_t)y * w + x0) * ch;
        for (int x = x0; x < x1; ++x) {
            row[0] = col.b;
            row[1] = col.g;
            row[2] = col.r;
            if (ch == 4) row[3] = 255;
            row += ch;
        }
    }
}

static void drawChar2x(uint8_t* img, int w, int h, int ch, int x0, int y0, char c, YoloColor col) {
    if (c < 32 || c > 126) c = '?';
    const uint8_t* glyph = kFont5x7[c - 32];
    const int scale = 2;
    for (int colIdx = 0; colIdx < 5; ++colIdx) {
        uint8_t bits = glyph[colIdx];
        for (int rowIdx = 0; rowIdx < 7; ++rowIdx) {
            if (bits & (1 << rowIdx)) {
                fillRect(img, w, h, ch, x0 + colIdx * scale, y0 + rowIdx * scale, scale, scale, col);
            }
        }
    }
}

void YoloDetector::drawDetections(uint8_t* imageData, int width, int height, int channels,
                                  const std::vector<Detection>& detections,
                                  bool drawBoxes, bool drawLabels, bool drawMasks, int thickness) {
    if (!imageData || width <= 0 || height <= 0 || (channels != 3 && channels != 4)) return;

    for (const auto& det : detections) {
        const int bx0 = std::max(0, det.box.x);
        const int by0 = std::max(0, det.box.y);
        const int bx1 = std::min(width, det.box.x + det.box.width);
        const int by1 = std::min(height, det.box.y + det.box.height);
        if (bx0 >= bx1 || by0 >= by1) continue;

        // 1. Translucent segmentation mask overlay
        if (drawMasks && (int)det.mask.size() == det.box.width * det.box.height) {
            for (int y = by0; y < by1; ++y) {
                const uint8_t* mRow = det.mask.data() + (size_t)(y - det.box.y) * det.box.width + (bx0 - det.box.x);
                uint8_t* px = imageData + ((size_t)y * width + bx0) * channels;
                for (int x = bx0; x < bx1; ++x) {
                    if (*mRow++) {
                        px[0] = (uint8_t)((px[0] * 140 + det.color.b * 115 + 128) >> 8);
                        px[1] = (uint8_t)((px[1] * 140 + det.color.g * 115 + 128) >> 8);
                        px[2] = (uint8_t)((px[2] * 140 + det.color.r * 115 + 128) >> 8);
                    }
                    px += channels;
                }
            }
        }

        // 2. Bounding box border
        if (drawBoxes) {
            int t = std::max(1, thickness);
            int bw = bx1 - bx0;
            int bh = by1 - by0;
            fillRect(imageData, width, height, channels, bx0, by0, bw, t, det.color);                   // Top
            fillRect(imageData, width, height, channels, bx0, by1 - t, bw, t, det.color);               // Bottom
            fillRect(imageData, width, height, channels, bx0, by0, t, bh, det.color);                   // Left
            fillRect(imageData, width, height, channels, bx1 - t, by0, t, bh, det.color);               // Right
        }

        // 3. Label tag (crisp 2x scaled 5x7 font -> 12px advance, 14px height)
        if (drawLabels) {
            char confStr[16];
            snprintf(confStr, sizeof(confStr), " %.2f", det.confidence);
            std::string label = det.className + confStr;

            const int charAdv = 12; // 5*2 + 2px spacing
            const int textH = 14;   // 7*2
            const int padX = 4;
            const int padY = 4;
            int tagW = (int)label.size() * charAdv + padX * 2;
            int tagH = textH + padY * 2;

            int tagX = bx0;
            int tagY = (by0 >= tagH) ? (by0 - tagH) : by0;
            fillRect(imageData, width, height, channels, tagX, tagY, tagW, tagH, det.color);

            YoloColor white{ 255, 255, 255 };
            int curX = tagX + padX;
            int curY = tagY + padY;
            for (char ch : label) {
                drawChar2x(imageData, width, height, channels, curX, curY, ch, white);
                curX += charAdv;
            }
        }
    }
}

void YoloDetector::resizeBuffer(const uint8_t* src, int srcW, int srcH, int channels,
                                std::vector<uint8_t>& dst, int dstW, int dstH) {
    if (!src || srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0) return;
    dst.resize((size_t)dstW * dstH * channels);
    if (srcW == dstW && srcH == dstH) {
        std::memcpy(dst.data(), src, dst.size());
        return;
    }

    const float sx = (float)srcW / (float)dstW;
    const float sy = (float)srcH / (float)dstH;
    for (int y = 0; y < dstH; ++y) {
        int iy = std::min(srcH - 1, (int)(y * sy));
        const uint8_t* sRow = src + (size_t)iy * srcW * channels;
        uint8_t* dRow = dst.data() + (size_t)y * dstW * channels;
        for (int x = 0; x < dstW; ++x) {
            int ix = std::min(srcW - 1, (int)(x * sx));
            for (int c = 0; c < channels; ++c) {
                dRow[x * channels + c] = sRow[ix * channels + c];
            }
        }
    }
}

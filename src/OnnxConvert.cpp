#include "OnnxConvert.h"

#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

// An .onnx file is a protobuf message. Only a handful of fields matter here, so this reads the wire
// format directly instead of shipping protobuf. Field numbers are from onnx.proto.
namespace {

using Bytes = std::string;

enum : uint32_t {
    kModelIrVersion = 1, kModelGraph = 7, kModelOpsetImport = 8,
    kOpsetDomain = 1, kOpsetVersion = 2,
    kGraphNode = 1, kGraphInitializer = 5,
    kNodeInput = 1, kNodeOutput = 2, kNodeOpType = 4, kNodeAttribute = 5, kNodeDomain = 7,
    kAttrName = 1, kAttrInt = 3, kAttrTensor = 5, kAttrInts = 8, kAttrType = 20,
    kTensorDataType = 2, kTensorInt64Data = 7, kTensorName = 8, kTensorRawData = 9,
};
constexpr uint64_t kAttrTypeInts = 7;
constexpr uint64_t kTensorTypeInt64 = 7;
constexpr int kTargetOpset = 17;
constexpr int kTargetIrVersion = 8;

uint64_t readVarint(const char*& p, const char* end)
{
    uint64_t v = 0;
    for (int shift = 0; shift < 64; shift += 7) {
        if (p >= end) break;
        const uint8_t b = (uint8_t)*p++;
        v |= (uint64_t)(b & 0x7F) << shift;
        if (!(b & 0x80)) return v;
    }
    throw std::runtime_error("the file is damaged or is not an ONNX model");
}

void writeVarint(Bytes& out, uint64_t v)
{
    while (v >= 0x80) { out += (char)(v | 0x80); v >>= 7; }
    out += (char)v;
}

void writeInt(Bytes& out, uint32_t field, uint64_t v) { writeVarint(out, field << 3); writeVarint(out, v); }

void writeBytes(Bytes& out, uint32_t field, const char* data, size_t size)
{
    writeVarint(out, (field << 3) | 2);
    writeVarint(out, size);
    out.append(data, size);
}
void writeBytes(Bytes& out, uint32_t field, const Bytes& s) { writeBytes(out, field, s.data(), s.size()); }

struct Field {
    uint32_t number = 0;
    uint32_t wire = 0;
    uint64_t value = 0;         // wire type 0
    const char* data = nullptr; // wire type 2
    size_t size = 0;
    const char* begin = nullptr; // the whole field, tag included
    const char* end = nullptr;

    Bytes str() const { return Bytes(data, size); }
    void copyTo(Bytes& out) const { out.append(begin, end - begin); }
};

template <class Fn>
void forEachField(const char* p, size_t size, Fn fn)
{
    const char* const end = p + size;
    while (p < end) {
        Field f;
        f.begin = p;
        const uint64_t tag = readVarint(p, end);
        f.number = (uint32_t)(tag >> 3);
        f.wire = (uint32_t)(tag & 7);
        uint64_t skip = 0;
        switch (f.wire) {
            case 0: f.value = readVarint(p, end); break;
            case 1: skip = 8; break;
            case 2: skip = readVarint(p, end); f.data = p; f.size = (size_t)skip; break;
            case 5: skip = 4; break;
            default: throw std::runtime_error("the file is damaged or is not an ONNX model");
        }
        if (skip > (uint64_t)(end - p)) throw std::runtime_error("the file is incomplete, download it again");
        p += skip;
        f.end = p;
        fn(f);
    }
}

// Content of a 1-D int64 tensor, in either of its two encodings.
bool readInt64Tensor(const char* data, size_t size, std::vector<int64_t>& values, Bytes* name = nullptr)
{
    bool isInt64 = false;
    values.clear();
    forEachField(data, size, [&](const Field& f) {
        if (f.number == kTensorDataType) isInt64 = f.value == kTensorTypeInt64;
        else if (f.number == kTensorName && name) *name = f.str();
        else if (f.number == kTensorRawData && f.size <= 64) {
            values.resize(f.size / 8);
            std::memcpy(values.data(), f.data, values.size() * 8);
        } else if (f.number == kTensorInt64Data) {
            if (f.wire == 0) { values.push_back((int64_t)f.value); return; }
            for (const char *p = f.data, *e = f.data + f.size; p < e;) values.push_back((int64_t)readVarint(p, e));
        }
    });
    return isInt64 && !values.empty();
}

using Constants = std::map<Bytes, std::vector<int64_t>>;

Constants collectConstants(const Field& graph)
{
    Constants constants;
    std::vector<int64_t> values;
    forEachField(graph.data, graph.size, [&](const Field& f) {
        if (f.number == kGraphInitializer) {
            Bytes name;
            if (readInt64Tensor(f.data, f.size, values, &name)) constants[name] = values;
        } else if (f.number == kGraphNode) {
            Bytes op, output;
            Field tensor;
            forEachField(f.data, f.size, [&](const Field& n) {
                if (n.number == kNodeOpType) op = n.str();
                else if (n.number == kNodeOutput) output = n.str();
                else if (n.number == kNodeAttribute)
                    forEachField(n.data, n.size, [&](const Field& a) { if (a.number == kAttrTensor) tensor = a; });
            });
            if (op == "Constant" && tensor.data && readInt64Tensor(tensor.data, tensor.size, values)) constants[output] = values;
        }
    });
    return constants;
}

bool isReduceWithAxesInput(const Bytes& op)
{
    return op.rfind("Reduce", 0) == 0 && op != "ReduceSum"; // ReduceSum already took an input in opset 13
}

// Attributes that did not exist in opset 17. Dropping them restores the old default behaviour, which
// is what exporters write out explicitly; the one exception is checked in convertNode.
bool isNewAttribute(const Bytes& op, const Bytes& attr)
{
    if (op == "Split") return attr == "num_outputs";
    if (op == "Cast") return attr == "saturate";
    if (op == "Resize") return attr == "antialias" || attr == "keep_aspect_ratio_policy";
    if (isReduceWithAxesInput(op)) return attr == "noop_with_empty_axes";
    return false;
}

void convertNode(const Field& node, const Constants& constants, Bytes& out)
{
    Bytes op, domain;
    std::vector<Bytes> inputs;
    forEachField(node.data, node.size, [&](const Field& f) {
        if (f.number == kNodeOpType) op = f.str();
        else if (f.number == kNodeDomain) domain = f.str();
        else if (f.number == kNodeInput) inputs.push_back(f.str());
    });
    const bool moveAxes = isReduceWithAxesInput(op) && inputs.size() == 2 && constants.count(inputs[1]);
    const bool affected = op == "Split" || op == "Cast" || op == "Resize" || isReduceWithAxesInput(op);
    if (!domain.empty() || !affected) {
        node.copyTo(out);
        return;
    }

    Bytes body;
    int inputIndex = 0;
    forEachField(node.data, node.size, [&](const Field& f) {
        if (f.number == kNodeInput && inputIndex++ == 1 && moveAxes) return;
        if (f.number == kNodeAttribute) {
            Bytes name;
            uint64_t intValue = 0;
            forEachField(f.data, f.size, [&](const Field& a) {
                if (a.number == kAttrName) name = a.str();
                else if (a.number == kAttrInt) intValue = a.value;
            });
            // antialias=1 changes the result: keep it, so the original model is used instead
            if (isNewAttribute(op, name) && !(name == "antialias" && intValue != 0)) return;
        }
        f.copyTo(body);
    });
    if (moveAxes) {
        Bytes attr;
        writeBytes(attr, kAttrName, "axes");
        for (int64_t axis : constants.at(inputs[1])) writeInt(attr, kAttrInts, (uint64_t)axis);
        writeInt(attr, kAttrType, kAttrTypeInts);
        writeBytes(body, kNodeAttribute, attr);
    }
    writeBytes(out, kGraphNode, body);
}

// Returns the opset version if `f` declares the standard operator set, otherwise 0.
int standardOpset(const Field& f)
{
    Bytes domain;
    uint64_t version = 0;
    forEachField(f.data, f.size, [&](const Field& o) {
        if (o.number == kOpsetDomain) domain = o.str();
        else if (o.number == kOpsetVersion) version = o.value;
    });
    return domain.empty() || domain == "ai.onnx" ? (int)version : 0;
}

} // namespace

int onnxOpset(const std::vector<char>& model)
{
    int opset = 0;
    forEachField(model.data(), model.size(), [&](const Field& f) {
        if (f.number == kModelOpsetImport && f.wire == 2 && !opset) opset = standardOpset(f);
    });
    return opset;
}

std::vector<char> convertToOpset17(const std::vector<char>& model)
{
    if (onnxOpset(model) <= kTargetOpset) return {};

    Bytes out;
    out.reserve(model.size() + 4096);
    forEachField(model.data(), model.size(), [&](const Field& f) {
        if (f.number == kModelIrVersion) {
            writeInt(out, kModelIrVersion, kTargetIrVersion);
        } else if (f.number == kModelOpsetImport && standardOpset(f)) {
            Bytes opset;
            writeBytes(opset, kOpsetDomain, "");
            writeInt(opset, kOpsetVersion, kTargetOpset);
            writeBytes(out, kModelOpsetImport, opset);
        } else if (f.number == kModelGraph && f.wire == 2) {
            const Constants constants = collectConstants(f);
            Bytes graph;
            graph.reserve(f.size + 4096);
            forEachField(f.data, f.size, [&](const Field& g) {
                if (g.number == kGraphNode) convertNode(g, constants, graph);
                else g.copyTo(graph);
            });
            writeBytes(out, kModelGraph, graph);
        } else {
            f.copyTo(out);
        }
    });
    return std::vector<char>(out.begin(), out.end());
}

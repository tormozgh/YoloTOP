# YOLO TOP

<img width="1880" height="890" alt="yolo" src="https://github.com/user-attachments/assets/8302c95c-bf1b-4310-95a6-e85ef8cd1211" />

Real-time object detection and segmentation inside [TouchDesigner](https://derivative.ca), as a native C++ operator.

**Nothing to install:** no Python, no CUDA toolkit, no pip. Copy one folder, drop the node, connect a camera.

- Finds people and everyday objects, 80 classes with the bundled models
- Gives segmentation masks, and a cutout with a transparent background
- Writes every detection to an Info DAT: class, confidence, position and size
- Runs on any DirectX 12 GPU (NVIDIA, AMD, Intel), or on the CPU
- Loads other Ultralytics YOLO models directly: download the `.onnx`, put it in a folder, done
- Keeps TouchDesigner running smoothly, because the model works on its own thread

**[Download the latest version](https://github.com/tormozgh/YoloTOP/releases/latest)** (Windows, about 35 MB, models included)

**Contents:** [Requirements](#requirements) · [Install](#install) · [Quick start](#quick-start) · [Add a model](#add-a-model) · [Parameters](#parameters) · [Outputs](#outputs) · [Recipes](#recipes) · [Troubleshooting](#troubleshooting) · [Limits](#limits) · [Build from source](#build-from-source) · [License](#license)

## Requirements

- Windows 10 (version 1903 or newer) or Windows 11, 64-bit
- TouchDesigner 2022 or newer
- A DirectX 12 GPU is recommended. Without one the operator runs on the CPU, which is slower.

Tested with TouchDesigner 2022.24200, 2025.32460 and 2025.33070 on Windows 11 with an RTX 3090. Reports from other versions and from AMD and Intel GPUs are very welcome in [Issues](https://github.com/tormozgh/YoloTOP/issues).

## Install

1. Close TouchDesigner.
2. Download the `.zip` from [Releases](https://github.com/tormozgh/YoloTOP/releases/latest) and unzip it.
3. Copy the whole `YoloTOP` folder into `Documents\Derivative\Plugins`. Create the `Plugins` folder if it is not there.
4. Start TouchDesigner and accept the "New Plugin Detected" message.

Keep the files together. `YoloTOP.dll` does not work without the `YoloTOP_runtime` folder next to it. If you have an older `YoloTOP.dll` in `Plugins`, delete it first.

```
Documents\Derivative\Plugins\YoloTOP\
    YoloTOP.dll
    YoloTOP_runtime\        ONNX Runtime and DirectML
    models\                 put your models here
```

## Quick start

1. Press `TAB`, open the **Custom** tab and place **YOLO TOP**.
2. Connect any TOP to it, for example a Video Device In TOP.
3. Wait a moment for the model to load. Boxes, labels and masks appear on the image.
4. Add an **Info DAT** and set its operator to the YOLO TOP to see every detection as a table.

## Add a model

1. Press **Download Models** on the node. It opens a page with direct links to the official files. The same links are [below](#model-downloads).
2. Move the downloaded `.onnx` file into the `models` folder. **Open Models Folder** on the node opens it.
3. Press **Reload Model**.

That is all. The operator converts the model in memory while loading, so that it runs entirely on the GPU. The file itself is not changed, and class names are read from it.

With **Model** set to *Auto*, the operator uses the newest model you added. To keep a project on one specific model, pick it in the **Model** menu.

### Which model?

- Names ending in `-seg` give masks and the cutout. The others only give boxes, and are a little faster.
- `n` is the fastest and `x` the most accurate. Good first choices are `yolo26n-seg`, which is bundled, and `yolo26s-seg`.
- Files with `-pose`, `-obb`, `-cls`, `-depth`, `-sem`, `-reid` or `-text` in the name do not work.

### Model downloads

Official files from [Ultralytics](https://github.com/ultralytics/assets/releases/tag/v8.4.0):

| Size | YOLO26 detect | YOLO26 segment | YOLO11 detect | YOLO11 segment | YOLOv8 detect | YOLOv8 segment |
|---|---|---|---|---|---|---|
| **n** (nano, fastest) | [yolo26n](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.onnx) | [yolo26n-seg](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.onnx) | [yolo11n](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.onnx) | [yolo11n-seg](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-seg.onnx) | [yolov8n](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.onnx) | [yolov8n-seg](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-seg.onnx) |
| **s** (small) | [yolo26s](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.onnx) | [yolo26s-seg](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-seg.onnx) | [yolo11s](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.onnx) | [yolo11s-seg](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s-seg.onnx) | [yolov8s](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s.onnx) | [yolov8s-seg](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s-seg.onnx) |
| **m** (medium) | [yolo26m](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.onnx) | [yolo26m-seg](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m-seg.onnx) | [yolo11m](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11m.onnx) | [yolo11m-seg](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11m-seg.onnx) | [yolov8m](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m.onnx) | [yolov8m-seg](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m-seg.onnx) |
| **l** (large) | [yolo26l](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.onnx) | [yolo26l-seg](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l-seg.onnx) | [yolo11l](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11l.onnx) | [yolo11l-seg](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11l-seg.onnx) | [yolov8l](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8l.onnx) | [yolov8l-seg](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8l-seg.onnx) |
| **x** (extra large, slowest) | [yolo26x](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x.onnx) | [yolo26x-seg](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-seg.onnx) | [yolo11x](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11x.onnx) | [yolo11x-seg](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11x-seg.onnx) | [yolov8x](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8x.onnx) | [yolov8x-seg](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8x-seg.onnx) |

Tested one by one with the operator: `yolo26n`, `yolo26n-seg`, `yolo26s-seg`, `yolo11n`, `yolo11n-seg` and `yolov8n-seg`. The others are the same architectures in other sizes.

### Your own trained model

A model you trained with Ultralytics is a `.pt` file, which has to be exported once. This step does need Python:

```
yolo export model=best.pt format=onnx imgsz=640 opset=17
```

Detect and segment models from YOLOv8, v9, v10, 11, 12 and 26 are supported, in full precision (FP32) and with a fixed input size. A smaller `imgsz` is faster, and a larger one finds smaller objects.

## Parameters

### Model

| Parameter | Name | Default | What it does |
|---|---|---|---|
| **Model** | `Installedmodel` | Auto | Chooses a file from the `models` folder. *Auto* uses the newest model you added, or the bundled `yolo26n-seg` if you added none. In TouchDesigner 2022 the menu lists new files after you reopen the project; *Auto* with **Reload Model** works immediately. |
| **Download Models** | `Getmodels` | | Opens a page with direct download links in your browser. |
| **Open Models Folder** | `Openfolder` | | Opens the `models` folder in Explorer. |
| **Reload Model** | `Reload` | | Looks at the `models` folder again and reloads the model and the labels file. Press it after adding or replacing a file. |
| **Custom Model File** | `Model` | empty | Path of an `.onnx` file anywhere on your computer. When it is set, it is used instead of the **Model** menu. |
| **Labels File (.txt)** | `Labels` | empty | Replaces the class names, for example to translate them. A text file with one name per line, in the order of the class ids. Not needed normally, because the names are inside the model. |
| **Device** | `Device` | GPU | *GPU (DirectX 12)* or *CPU*. If the GPU cannot be used, the operator switches to the CPU and shows a warning. |
| **Async Inference** | `Async` | On | On: TouchDesigner does not wait for the model. Frames that arrive while it is busy are skipped, so the result can be a few frames behind the image. Off: TouchDesigner waits, so boxes and masks match the image exactly, but a slow model lowers the frame rate. |

### Output

| Parameter | Name | Default | What it does |
|---|---|---|---|
| **Output View** | `Output` | Overlay | What the operator shows. *Overlay*: the image with the detections drawn on it. *Clean Color Only*: the unchanged image. *Segmentation Mask Only*: white where an object was found, black elsewhere. *Cutout*: the objects on a transparent background. |
| **Extra Buffers (Mask & Color)** | `Extrabuffers` | On | Also outputs the mask and the clean image, for use with a Render Select TOP. Turn it off to save time if you do not use them. |

Mask and cutout need a `-seg` model. With a detect-only model the mask is black, and the cutout shows the unchanged image.

### Detection

| Parameter | Name | Default | What it does |
|---|---|---|---|
| **Confidence Threshold** | `Confidence` | 0.25 | How sure the model must be, from 0 to 1. Higher gives fewer false detections, lower finds more. Try 0.4 to 0.5 if boxes flicker. |
| **NMS IOU Threshold** | `Nms` | 0.45 | How much two boxes of the same class may overlap before the weaker one is removed, from 0 to 1. Lower it if one object gets several boxes, raise it if people standing close together are merged. It has no visible effect on models that remove duplicates themselves, such as YOLO26. |

### Drawing

These only change the *Overlay* view, not the data.

| Parameter | Name | Default | What it does |
|---|---|---|---|
| **Draw Bounding Boxes** | `Drawboxes` | On | Draws a box around each object. |
| **Draw Labels** | `Drawlabels` | On | Draws the class name and the confidence. |
| **Draw Masks (Seg)** | `Drawmasks` | On | Tints each object with the color of its class. Needs a `-seg` model. |
| **Line Thickness** | `Thickness` | 2 | Thickness of the boxes in pixels, from 1 to 20. |

## Outputs

### Images

Use a **Render Select TOP** with its operator set to the YOLO TOP, and choose the **Color Buffer Index**:

| Index | Content |
|---|---|
| 0 | The view chosen in **Output View** |
| 1 | Mask of all detected objects |
| 2 | Clean image, without drawings |

### Info DAT: one row per detection, up to 300

| Column | Meaning |
|---|---|
| `id` | Row number in this frame. It does not follow an object from frame to frame. |
| `class_id`, `class_name` | What was found |
| `confidence` | 0 to 1 |
| `x`, `y`, `w`, `h` | Box in pixels. `x`, `y` is the top left corner, measured from the top left of the image. |
| `norm_x`, `norm_y`, `norm_w`, `norm_h` | Center and size of the box from 0 to 1, measured from the top left |
| `td_x`, `td_y` | Center of the box from -0.5 to 0.5, with 0 in the middle of the image and `td_y` pointing up. Made for moving things in TouchDesigner. |

### Info CHOP

| Channel | Meaning |
|---|---|
| `num_detections` | Number of detected objects |
| `inference_time_ms` | Time the model took for the last frame |
| `fps` | How often the operator cooks per second |
| `execute_count` | Number of cooks since the node was created |
| `using_gpu` | 1 on the GPU, 0 on the CPU |

The Info CHOP also contains TouchDesigner's own channels. Middle-click the node to see the active model, the device and any error.

## Recipes

- **Remove the background:** set **Output View** to *Cutout* and put an Over TOP after it.
- **Make something follow a person:** Info DAT → Select DAT (keep the `person` rows) → DAT to CHOP (`td_x`, `td_y`) → Filter CHOP → position of a Geometry COMP. Multiply `td_x` by the aspect ratio of the image if your scene needs it.
- **Particles from the body:** Render Select TOP with buffer 1, used as the source of a particle or feedback network.
- **Trigger when someone enters:** Info CHOP → `num_detections` → Logic CHOP or CHOP Execute DAT.

## Troubleshooting

| What you see | What to do |
|---|---|
| The node is not in the TAB menu | Check that the folder is in `Documents\Derivative\Plugins`, then restart TouchDesigner and accept the plugin message. |
| `yolo_ort.dll is missing` | Copy the whole `YoloTOP` folder, not only the `.dll`. |
| `GPU unavailable, running on CPU (slow)` | Update the graphics driver. |
| `this is a 'pose' model` or similar | Use a detect or `-seg` model. |
| `half precision (FP16) models are not supported` | Export again with `half=False`. |
| `Model file not found` | The project uses a model that is not on this computer. Put it in the `models` folder or choose another one. |
| The mask is black | The model is not a `-seg` model, or nothing was found. |
| Boxes lag behind the image | Turn off **Async Inference**, or use a smaller model. |

Still stuck? Open an [Issue](https://github.com/tormozgh/YoloTOP/issues) with your TouchDesigner version, your GPU and the text you see when you middle-click the node.

## Limits

- Windows only
- No pose estimation and no tracking: each frame is analyzed on its own
- The image is analyzed at the input size of the model, usually 640 pixels, so very small objects can be missed

## Build from source

You need Visual Studio 2022 with the C++ workload, and CMake 3.20 or newer.

```powershell
cmake -S . -B build/release -G "Visual Studio 17 2022" -A x64
cmake --build build/release --config Release
```

To run what you built, and to make the release `.zip`, one Microsoft file is needed that is not in this repository: save `DirectML.dll` version 1.14.0 as `3rdParty/directml/DirectML.dll`. It is `YoloTOP_runtime\yolo_directml.dll` in the [release zip](https://github.com/tormozgh/YoloTOP/releases/latest), and `bin/x64-win/DirectML.dll` in the [NuGet package](https://www.nuget.org/packages/Microsoft.AI.DirectML/1.14.0). Then run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/package.ps1
```

| Path | Content |
|---|---|
| `src/YoloTOP.*` | The TouchDesigner operator and its worker thread |
| `src/YoloDetector.*` | Preprocessing, inference, NMS, masks, drawing |
| `src/OnnxConvert.*` | Converts models to ONNX opset 17 in memory |
| `src/OrtRuntime.*` | Loads the bundled ONNX Runtime and DirectML, separately from the versions TouchDesigner or other plugins use |
| `tests/` | Command line tools that run the detector and compare models |
| `scripts/` | Model export and packaging |
| `package/` | Files that go into the release zip |

ONNX Runtime 1.17.1 and DirectML 1.14.0 were tested together. ONNX Runtime 1.19 fails on the GPU with this DirectML version.

## License

YOLO TOP is free software under the [GNU AGPL-3.0](LICENSE). You may use, change and share it. If you distribute it or a changed version, publish your source code under the same license. Details and the licenses of the other components are in [NOTICE.md](NOTICE.md).

The YOLO models are made by [Ultralytics](https://www.ultralytics.com/license) and are also under AGPL-3.0. For use in closed products, Ultralytics sells an Enterprise License.

YOLO TOP is an independent project, not affiliated with or endorsed by Ultralytics or Derivative.

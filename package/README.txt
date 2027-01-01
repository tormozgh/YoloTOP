YOLO TOP 1.2 - real-time object detection and segmentation inside TouchDesigner
Full documentation and source code: @REPO@

REQUIREMENTS
  Windows 10 (1903 or newer) or Windows 11, 64-bit
  TouchDesigner 2022 or newer
  Any DirectX 12 GPU. Without one it runs on the CPU, slower.
  Nothing else to install: no Python, no CUDA, no pip.

INSTALL
  1. Close TouchDesigner.
  2. Copy this whole YoloTOP folder into   Documents\Derivative\Plugins
     Keep the files together. YoloTOP.dll does not work on its own.
     If you have an older YoloTOP.dll in Plugins, delete it first.
  3. Start TouchDesigner and accept the "New Plugin Detected" message.
  4. Press TAB, open the Custom tab, and place "YOLO TOP".
  5. Connect a Video Device In, Movie File In or any other TOP.

  It starts with the bundled segmentation model. Allow a moment for the first load.

ADD ANOTHER MODEL
  1. Press "Download Models" on the node and click a model.
  2. Move the .onnx file into the models folder ("Open Models Folder").
  3. Press "Reload Model".
  "Auto" uses the model you added last. To keep a project on one specific model, pick it in the
  Model menu. In TouchDesigner 2022 the menu lists new files after you reopen the project.

PROBLEMS
  Middle-click the node: it shows the model, the device and any error.
  "yolo_ort.dll is missing"     copy the whole folder, not only YoloTOP.dll
  "running on CPU (slow)"       update the graphics driver

LICENSE
  YOLO TOP is free software under the GNU AGPL-3.0, see LICENSE.txt. The models are (c) Ultralytics,
  also AGPL-3.0. Other components: YoloTOP_runtime\licenses.

"""Export an Ultralytics detect or segment model (v8, v9, v10, 11, 12, 26) for YOLO TOP.

    pip install ultralytics onnx
    python export_yolo.py --model yolo11s-seg.pt --imgsz 640

Class names are stored inside the .onnx, so no labels file is needed.
"""
import argparse

from ultralytics import YOLO

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="yolo11n.pt", help="path or name of a YOLO .pt model")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[640], help="size, or height width, e.g. 384 640")
    args = parser.parse_args()

    # opset 17: newest one the bundled runtime runs fully on the GPU. The plugin needs FP32 and a fixed size.
    size = args.imgsz if len(args.imgsz) > 1 else args.imgsz[0]
    path = YOLO(args.model).export(format="onnx", imgsz=size, opset=17, half=False, dynamic=False)
    print(f"Saved {path}. Load it in the Model parameter of YOLO TOP.")

#!/usr/bin/env bash
# Installs everything the toolkit needs. Usage: bash setup.sh [KIT_DIR]   (default ~/facekit). About a minute on a normal connection.
set -e
D=${1:-$HOME/facekit}; H=$(cd "$(dirname "$0")" && pwd); mkdir -p "$D"; D=$(cd "$D" && pwd)
python3 -m pip install -q uv --break-system-packages 2>/dev/null || true
[ -d "$D/v" ] || uv venv -q --seed -p 3.12 "$D/v"
uv pip install -q -p "$D/v/bin/python" mediapipe==0.10.21 onnxruntime opencv-contrib-python scipy pillow pillow-heif
get(){ [ -s "$1" ] || { curl -fsSL -C - --retry 5 -o "$1.part" "$2" && mv "$1.part" "$1"; }; }
# likeness model (InsightFace, non-commercial licence)
[ -s "$D/w600k_r50.onnx" ] || { get "$D/b.zip" https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
  "$D/v/bin/python" -c "import zipfile,sys;z=zipfile.ZipFile(sys.argv[1]);n=[i for i in z.namelist() if i.endswith('w600k_r50.onnx')][0];open(sys.argv[2],'wb').write(z.read(n))" "$D/b.zip" "$D/w600k_r50.onnx"; rm "$D/b.zip"; }
# skin / hair / glasses masks (MIT code, github.com/yakhyo/face-parsing)
get "$D/resnet34.onnx" https://github.com/yakhyo/face-parsing/releases/download/weights/resnet34.onnx
# base head (MIT)
[ -d "$D/ict" ] || git clone -q --depth 1 https://github.com/ICT-VGL/ICT-FaceKit.git "$D/ict"
gcc -O3 -march=native -shared -fPIC "$H/rast.c" -o "$D/rast.so"
python3 -m pip install -q bpy --break-system-packages 2>/dev/null || echo "bpy did not install for this Python: pip install bpy needs the Python version that Blender release uses"
echo "ready: $D"

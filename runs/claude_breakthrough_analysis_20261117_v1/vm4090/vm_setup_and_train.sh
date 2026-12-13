#!/usr/bin/env bash
# 4090 track (VM LLM_auric). Run on the VM after the project data is copied:  bash vm_setup_and_train.sh <workdir_on_ssd>
# 1) refuses a workdir on a rotational disk (HDD is too slow for training I/O)
# 2) creates a venv with torch (CUDA) + ultralytics 8.4.216
# 3) launches YOLO-seg training in the background (nohup), EO then IR, fold f0 first (validation G01+G02), logs in <workdir>/logs
set -euo pipefail
WD="${1:?usage: vm_setup_and_train.sh <workdir_on_ssd>}"
mkdir -p "$WD/logs"
DEV=$(df --output=source "$WD" | tail -1); BASE=$(lsblk -no pkname "$DEV" 2>/dev/null || true); BASE=${BASE:-$(basename "$DEV")}
ROTA=$(lsblk -dno ROTA "/dev/$BASE" 2>/dev/null | tr -d " " || echo "?")
echo "workdir $WD on $DEV (disk $BASE, ROTA=$ROTA)"; df -h "$WD" | tail -1
if [ "$ROTA" != "0" ]; then echo "REFUSING: $WD is not on an SSD (ROTA=$ROTA)"; exit 2; fi
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || echo "nvidia-smi unavailable (NVML mismatch); using torch check"
if [ ! -d "$WD/venv" ]; then
  python3 -m venv "$WD/venv"
  "$WD/venv/bin/pip" install -q --upgrade pip
  "$WD/venv/bin/pip" install -q torch torchvision --index-url https://download.pytorch.org/whl/cu124
  "$WD/venv/bin/pip" install -q ultralytics==8.4.216
fi
"$WD/venv/bin/python" -c 'import torch, ultralytics; print("torch", torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), "ultralytics", ultralytics.__version__)'
# dataset yaml paths point at the Windows copy; rewrite to the VM location
for mod in EO IR; do for fold in f0 all; do
  sed -i "s#^path: .*#path: $WD/yolo_data/$mod#" "$WD/yolo_data/$mod/${mod}_${fold}.yaml"; done; done
cd "$WD"
cat > run_queue.sh << 'EOF'
#!/usr/bin/env bash
set -u
PY="$(pwd)/venv/bin/yolo"
# EO: modules are large in 1920x1080 frames; cracks need detail -> imgsz 1536, medium model (24 GB fits batch 4)
$PY segment train model=yolo11m-seg.pt data=yolo_data/EO/EO_f0.yaml imgsz=1536 epochs=80 batch=4 workers=8 cos_lr=True close_mosaic=10 project=runs_vm name=EO_f0_m1536 exist_ok=True > logs/EO_f0.log 2>&1
# IR: 640x512 frames -> imgsz 640 (native) and 1024 (small modules in dense scenes)
$PY segment train model=yolo11m-seg.pt data=yolo_data/IR/IR_f0.yaml imgsz=1024 epochs=100 batch=8 workers=8 cos_lr=True close_mosaic=10 project=runs_vm name=IR_f0_m1024 exist_ok=True > logs/IR_f0.log 2>&1
echo queue_done > logs/queue_done
EOF
chmod +x run_queue.sh
nohup ./run_queue.sh > logs/queue.log 2>&1 &
echo "launched queue pid $!"

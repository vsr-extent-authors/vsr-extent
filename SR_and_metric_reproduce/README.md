# 1. Build images
cd to_run_methods/rvrt_vsr_x4 && docker build -t sr_rvrt:latest . && cd -
cd to_run_metrics/vmaf        && docker build -t metric_vmaf:latest . && cd -

# 2. Prepare data
mkdir -p run/inputs/scene run/inputs_gt/scene run/outputs/sr run/outputs/metrics
cp my_video_lr.mp4 run/inputs/scene/clip.mp4
cp my_video_hr.mp4 run/inputs_gt/scene/clip.mp4

# 3. SR manifest
cat > run/outputs/sr_manifest.jsonl <<'EOF'
{"input_hash":"clip","input_type":"video","rel_path":"scene/clip.mp4","input_path":"/mnt/in_root/scene/clip.mp4","output_path":"/mnt/out_root/sr/scene/clip.mp4"}
EOF

# 4. Run SR
docker run --rm --gpus all \
  -v "$PWD/run/inputs:/mnt/in_root:ro" \
  -v "$PWD/run/outputs:/mnt/out_root" \
  sr_rvrt:latest \
  --manifest /mnt/out_root/sr_manifest.jsonl \
  --status-out /mnt/out_root/sr_status.jsonl

# 5. Metric manifest
cat > run/outputs/metric_manifest.jsonl <<'EOF'
{"input_hash":"clip","input_type":"video","rel_path":"scene/clip.mp4","input_path":"/mnt/in_root/scene/clip.mp4","sr_method_name":"rvrt_vsr_x4","sr_method_image_id":"local","sr_output_path":"/mnt/out_root/sr/scene/clip.mp4","metric_json_path":"/mnt/out_root/metrics/scene/clip/metrics.json","metric_visual_path":"/mnt/out_root/metrics/scene/clip/mask.mp4","gt_path":"/mnt/in_gt/scene/clip.mp4"}
EOF

# 6. Run metric (CPU is fine for VMAF)
docker run --rm \
  -v "$PWD/run/inputs:/mnt/in_root:ro" \
  -v "$PWD/run/inputs_gt:/mnt/in_gt:ro" \
  -v "$PWD/run/outputs:/mnt/out_root" \
  metric_vmaf:latest \
  --manifest /mnt/out_root/metric_manifest.jsonl \
  --status-out /mnt/out_root/metric_status.jsonl

# 7. Inspect results
cat run/outputs/sr_status.jsonl
cat run/outputs/metric_status.jsonl
cat run/outputs/metrics/scene/clip/metrics.json
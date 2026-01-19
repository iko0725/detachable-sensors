#!/usr/bin/env bash
set -euo pipefail

# =======================
# EASY CONTROLS
# =======================
NUM_TRIALS=8
TRIAL_DURATION_SEC=2000
SAMPLE_SEC=1

START_MAX_C=56.0
COOL_CHECK_SEC=1

OUTDIR="$HOME/Desktop/temp_logs"

# ---- Camera (ffmpeg) command settings ----
V4L2_DEV="/dev/video4"
FRAMERATE=30
VIDEO_SIZE="640x480"
INPUT_FORMAT="yuyv422"
UDP_DEST="udp://192.168.2.118:5001?pkt_size=1316"
# =======================

mkdir -p "$OUTDIR"

get_temp_c() {
  vcgencmd measure_temp | sed -E 's/[^0-9.]+//g'
}

stop_camera() {
  # Stop ffmpeg if running
  if [[ -n "${CAM_PID:-}" ]] && kill -0 "$CAM_PID" 2>/dev/null; then
    kill -TERM "$CAM_PID" 2>/dev/null || true
    sleep 1
    kill -KILL "$CAM_PID" 2>/dev/null || true
    wait "$CAM_PID" 2>/dev/null || true
  fi
}

cleanup() {
  echo ""
  echo "Stopping (Ctrl+C caught)..."
  stop_camera
  echo "Done."
  exit 0
}
trap cleanup INT TERM

echo "Trials: $NUM_TRIALS"
echo "Trial duration: ${TRIAL_DURATION_SEC}s"
echo "Start when temp <= ${START_MAX_C}C"
echo "Logs -> $OUTDIR"
echo ""

for TRIAL in $(seq 1 "$NUM_TRIALS"); do
  echo "=============================="
  echo "Preparing trial $TRIAL"
  echo "Waiting for cooling..."

  while true; do
    TEMP="$(get_temp_c)"
    echo "cooling... temp=${TEMP}C (need <= ${START_MAX_C}C)"

    if awk -v t="$TEMP" -v max="$START_MAX_C" 'BEGIN{ exit !(t<=max) }'; then
      break
    fi

    sleep "$COOL_CHECK_SEC"
  done

  TS="$(date +%Y%m%d_%H%M%S)"
  CSV="$OUTDIR/trial_${TRIAL}_pi_temp_${TS}.csv"
  echo "unix_ts,elapsed_s,temp_c,count,trial" > "$CSV"

  echo "Starting camera (ffmpeg) quietly for trial $TRIAL"
  ffmpeg -stats -loglevel error \
    -f v4l2 -framerate "$FRAMERATE" -video_size "$VIDEO_SIZE" -input_format "$INPUT_FORMAT" -i "$V4L2_DEV" \
    -vf format=yuv420p \
    -c:v libx264 -preset ultrafast -tune zerolatency \
    -x264-params keyint=15:min-keyint=15:scenecut=0:bframes=0 \
    -b:v 2M -maxrate 2M -bufsize 2M \
    -f mpegts "$UDP_DEST" \
    > /dev/null 2>&1 &
  CAM_PID=$!
  echo "ffmpeg PID: $CAM_PID"

  START_TS=$(date +%s)
  COUNT=0

  while true; do
    NOW_TS=$(date +%s)
    ELAPSED=$((NOW_TS - START_TS))

    if (( ELAPSED >= TRIAL_DURATION_SEC )); then
      echo "trial $TRIAL reached ${TRIAL_DURATION_SEC}s"
      break
    fi

    TEMP="$(get_temp_c)"
    COUNT=$((COUNT + 1))

    echo "${NOW_TS},${ELAPSED},${TEMP},${COUNT},${TRIAL}" >> "$CSV"

    echo "trial ${TRIAL}  count=${COUNT}  elapsed=${ELAPSED}s  temp=${TEMP}C"

    sleep "$SAMPLE_SEC"
  done

  echo "Stopping camera for trial $TRIAL"
  stop_camera

  echo "Trial $TRIAL saved -> $CSV"
done

echo ""
echo "All trials complete."

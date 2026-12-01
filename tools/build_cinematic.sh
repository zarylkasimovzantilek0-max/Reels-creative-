#!/usr/bin/env bash
# Cinematic dolly reel from a locked-off phone clip.
#   tools/build_cinematic.sh SRC.MOV projects/clinic-cinematic/shot.json output/clinic_cinematic_4k.mp4
# Writes the 4K master to OUT and a phone-size 1080x1920 copy next to it (*_phone.mp4).
set -euo pipefail
SRC=$1
SHOT=$2
OUT=$3
BUILD=build/$(basename "$(dirname "$SHOT")")
MODEL=models/depth-anything-v2-small/onnx/model.onnx
mkdir -p "$BUILD" "$(dirname "$OUT")"

if [ ! -f "$MODEL" ]; then
  python3 -c "from huggingface_hub import hf_hub_download as d; d('onnx-community/depth-anything-v2-small', 'onnx/model.onnx', local_dir='models/depth-anything-v2-small')"
fi

python3 tools/cinematic_dolly.py "$SRC" "$SHOT" "$BUILD/video_only.mp4"

# dialogue: rumble cut, light broadband denoise, gentle compression, two-pass -14 LUFS
DUR=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$BUILD/video_only.mp4")
PRE="highpass=f=80,afftdn=nf=-28,acompressor=threshold=-20dB:ratio=2.5:attack=8:release=150:makeup=2"
STATS=$(ffmpeg -hide_banner -nostats -i "$SRC" -vn -af "$PRE,loudnorm=I=-14:TP=-1.5:LRA=9:print_format=json" -f null - 2>&1 | sed -n '/^{/,/^}/p')
get() { echo "$STATS" | python3 -c "import sys, json; print(json.load(sys.stdin)['$1'])"; }
LN="loudnorm=I=-14:TP=-1.5:LRA=9:measured_I=$(get input_i):measured_TP=$(get input_tp):measured_LRA=$(get input_lra):measured_thresh=$(get input_thresh):offset=$(get target_offset):linear=true"
FADE_OUT=$(python3 -c "print(max(0.0, $DUR - 0.25))")
ffmpeg -v error -y -i "$SRC" -vn -af "$PRE,$LN,afade=t=in:d=0.08,afade=t=out:st=$FADE_OUT:d=0.25" \
  -ar 48000 -c:a pcm_s16le "$BUILD/dialogue.wav"

ffmpeg -v error -y -i "$BUILD/video_only.mp4" -i "$BUILD/dialogue.wav" -map 0:v -map 1:a \
  -c:v copy -c:a aac -b:a 256k -ar 48000 -shortest -movflags +faststart "$OUT"

PHONE="${OUT%_4k.mp4}_phone.mp4"
[ "$PHONE" = "$OUT" ] && PHONE="${OUT%.mp4}_phone.mp4"
ffmpeg -v error -y -i "$OUT" -vf "scale=1080:1920:flags=lanczos" \
  -c:v libx264 -preset slow -crf 19 -maxrate 12M -bufsize 24M -profile:v high -pix_fmt yuv420p \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv \
  -c:a copy -movflags +faststart "$PHONE"
echo "done -> $OUT  +  $PHONE"

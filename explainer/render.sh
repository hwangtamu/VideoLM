#!/usr/bin/env bash
# Render every scene and join them into fps_explainer.mp4.
#
#   ./render.sh                  # 1920x1080 at 30 fps, 4 scenes in parallel
#   FPS=60 JOBS=8 ./render.sh    # smoother, if you have the cores
#   DIVING48_CLIP=clip.mp4 ./render.sh   # open with a real Diving48 clip
set -euo pipefail
cd "$(dirname "$0")"

RES="${RES:-1920,1080}"
FPS="${FPS:-30}"
JOBS="${JOBS:-4}"
MEDIA="${MEDIA:-media}"
SCENES=(S1_Hook S2_Budget S3_Aliasing S4_Uneven S5_Cost S5b_Redundancy S5c_Attention S6_Question S6b_Bottleneck S7_Adaptive S8_Guardrails S9_Recap)

render() {
  manim --resolution "$RES" --frame_rate "$FPS" --disable_caching --progress_bar none \
        --media_dir "$MEDIA" fps_explainer.py "$1"
}
export -f render
export RES FPS MEDIA

# Parallel scenes share Manim's LaTeX cache and can race on a cold cache,
# so any scene that fails is retried once, serially, at the end.
FAILED="$(mktemp)"
printf "%s\n" "${SCENES[@]}" | xargs -P "$JOBS" -I{} bash -c 'render {} || echo {} >> '"$FAILED"
while read -r s; do
  echo "retrying $s"
  render "$s"
done < "$FAILED"
rm -f "$FAILED"

HEIGHT="${RES#*,}"
OUT_DIR="$MEDIA/videos/fps_explainer/${HEIGHT}p${FPS}"
LIST="$(mktemp)"
for s in "${SCENES[@]}"; do
  echo "file '$(cd "$OUT_DIR" && pwd)/$s.mp4'" >> "$LIST"
done
ffmpeg -v error -y -f concat -safe 0 -i "$LIST" -c copy fps_explainer.mp4
rm -f "$LIST"
echo "wrote $(pwd)/fps_explainer.mp4"

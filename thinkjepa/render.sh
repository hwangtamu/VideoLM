#!/usr/bin/env bash
# Render every scene and join them into thinkjepa.mp4.
#
#   ./render.sh                  # 1920x1080 at 30 fps, 4 scenes in parallel
#   FPS=60 JOBS=8 ./render.sh    # smoother, if you have the cores
set -euo pipefail
cd "$(dirname "$0")"

RES="${RES:-1920,1080}"
FPS="${FPS:-30}"
JOBS="${JOBS:-4}"
MEDIA="${MEDIA:-media}"
mapfile -t SCENES < scenes.txt  # scene order, one per line

render() {
  manim --resolution "$RES" --frame_rate "$FPS" --disable_caching --progress_bar none \
        --media_dir "$MEDIA" thinkjepa.py "$1"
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
OUT_DIR="$MEDIA/videos/thinkjepa/${HEIGHT}p${FPS}"
LIST="$(mktemp)"
for s in "${SCENES[@]}"; do
  echo "file '$(cd "$OUT_DIR" && pwd)/$s.mp4'" >> "$LIST"
done
ffmpeg -v error -y -f concat -safe 0 -i "$LIST" -c copy thinkjepa.mp4
rm -f "$LIST"
echo "wrote $(pwd)/thinkjepa.mp4"

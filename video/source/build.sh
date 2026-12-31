#!/usr/bin/env bash
# Builds the whole film and its stills: build.sh <work folder>
# Needs Blender, ffmpeg, a Python with pillow and numpy (set PYTHON),
# and the fonts folder of the geist npm package (set GEIST_FONTS).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$1 out=$(dirname "$here")
blender=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender} python=${PYTHON:-python3}
mkdir -p "$work/scenes" "$work/titles"

jobs=()
for job in "hook 1/1" "cpu 1/2" "cpu 2/2" "gpu 1/2" "gpu 2/2" "token 1/2" "token 2/2" "close 1/1"; do
  read -r shot part <<< "$job"
  "$blender" -b --factory-startup --python-exit-code 1 -P "$here/film.py" -- "$shot" "$work/scenes" "$part" > "$work/$shot-${part%/*}.log" 2>&1 & jobs+=($!)
done
"$python" "$here/titles.py" "$work/titles" & jobs+=($!)
"$python" "$here/sound.py" "$work/sound.wav" & jobs+=($!)
for job in "${jobs[@]}"; do wait "$job"; done
test "$(find "$work/scenes" -name '*.png' | wc -l)" -eq "$(cd "$here" && "$python" -c "import timing; print(timing.FRAMES)")"

glow="format=gbrp,split[a][b];[b]gblur=sigma=16[g];[a][g]blend=all_mode=screen:all_opacity=0.55"
ffmpeg -loglevel error -y -framerate 30 -i "$work/scenes/%04d.png" -framerate 30 -i "$work/titles/%04d.png" -i "$work/sound.wav" \
  -filter_complex "[0:v][1:v]overlay=format=gbrp,$glow,noise=alls=5:allf=t,format=yuv420p[v]" \
  -map "[v]" -map 2:a -c:v libx264 -crf 19 -preset medium -pix_fmt yuv420p \
  -color_primaries bt709 -color_trc bt709 -colorspace bt709 -c:a aac -b:a 192k -movflags +faststart -shortest "$out/benchmark-or-belief.mp4"

still() {
  frame=$(cd "$here" && "$python" -c "import timing; print(f'{round(timing.screen($1) * timing.FPS):04d}')")
  ffmpeg -loglevel error -y -i "$work/scenes/$frame.png" -i "$work/titles/$frame.png" -filter_complex "[0:v][1:v]overlay=format=gbrp,$glow" -frames:v 1 "$out/$2.png"
}
still 30 java-or-rust
still 245 cpu-language-matters
still 415 gpu-nearly-vanishes
still 595 java-sliver

cover() { # size, output name
  mkdir -p "$work/$2"
  SIZE=$1 "$blender" -b --factory-startup --python-exit-code 1 -P "$here/film.py" -- hook "$work/$2" 86 > "$work/$2.log" 2>&1
  ffmpeg -loglevel error -y -i "$work/$2/0086.png" -filter_complex "[0:v]$glow" -frames:v 1 "$out/$2.png"
}
cover 2000x800 cover-x
cover 1920x1080 cover-linkedin

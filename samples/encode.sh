#!/usr/bin/env bash
# Run from the repository root with Basile Morin's original WebM. See CREDITS.md.
set -euo pipefail
src=${1:?Please supply the Wikimedia Commons source video}
echo "d6b663956b4ba8e2fe846359f2f6adc197e57ccf  $src" | sha1sum -c -
# Keep the original cuts and timeline. Enlarge the crossing in the wide shots.
wide='lt(t,12.48)+between(t,36.16,39.11)+between(t,45.76,51.99)+gte(t,54.36)'
filter="scale=w='if($wide,1920,if(lt(t,30.68),960,640))':h=-2:eval=frame:flags=lanczos,crop=640:360:'if(eq(iw,1920),916,(iw-640)/2)':'if(eq(iw,1920),424,(ih-360)/2)',setsar=1,fps=12"
ffmpeg -nostdin -y -v error -i "$src" -an -vf "$filter" -c:v libx264 -threads 2 -pix_fmt yuv420p -b:v 680k -maxrate 960k -bufsize 1360k -g 24 -movflags +faststart samples/crossing.mp4
ffmpeg -nostdin -y -v error -ss 52.25 -i samples/crossing.mp4 -frames:v 1 -quality 86 samples/crossing.webp
ffmpeg -nostdin -y -v error -i "$src" -an -vf "$filter" -c:v libvpx-vp9 -threads 2 -row-mt 1 -speed 4 -pix_fmt yuv420p -b:v 640k -g 24 samples/crossing.webm

#!/usr/bin/env bash
set -euo pipefail
src=${1:?Specify the 4K Japan Travel Rec WebM}
dst=${2:-samples}
echo "20713a219b89a305ee04ecd4fae3600e603cceb73967194adf19cbe507968469  $src" | sha256sum -c -
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
shot(){
 ffmpeg -nostdin -y -v error -ss "$1" -threads 1 -filter_threads 1 -i "$src" -t "$2" -an -vf "crop=1920:1080:$3:$4,fps=25,setsar=1" -pix_fmt yuv420p -c:v libx264 -preset veryfast -threads 1 -x264-params rc-lookahead=5:ref=1:bframes=2 -crf 19 -maxrate 4750k -bufsize 7200k -g 50 -movflags +faststart "$tmp/$5.mp4"
 echo "file '$tmp/$5.mp4'" >>"$tmp/shots"
}
for i in {94..122..4}; do shot "$i" 4 1920 698 east$i; done
for i in {11..39..4}; do shot "$i" 4 0 512 west$i; done
shot 43 2 0 512 west43
ffmpeg -nostdin -y -loglevel error -f concat -safe 0 -i "$tmp/shots" -c:v copy -an -movflags +faststart "$dst/crossing.mp4"
ffmpeg -nostdin -y -loglevel error -threads 1 -filter_threads 1 -i "$dst/crossing.mp4" -frames:v 1 -quality 90 "$dst/crossing.webp"
ffmpeg -nostdin -y -v error -threads 1 -filter_threads 1 -i "$dst/crossing.mp4" -an -vf scale=1280:720:flags=lanczos -c:v libvpx-vp9 -threads 2 -deadline realtime -cpu-used 6 -row-mt 1 -b:v 2650k -g 50 "$dst/crossing.webm"
mkdir -p "$dst/shibuya"
ffmpeg -nostdin -y -loglevel error -i "$dst/crossing.mp4" -map 0:v:0 -c:v copy -an -f hls -hls_time 6 -hls_playlist_type vod -hls_segment_type fmp4 -hls_fmp4_init_filename init.mp4 -hls_flags independent_segments -hls_segment_filename "$dst/shibuya/view%02d.m4s" "$dst/shibuya/index.m3u8"
split -b 4500000 -d "$dst/crossing.webm" "$dst/shibuya/alt-"

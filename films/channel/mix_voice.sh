#!/bin/sh
# Mix the quiet procedural bed with the Vietnamese narration track.
# Run from the go-satori repo root after mix_short.mjs and make_voice.py:
#   sh films/channel/mix_voice.sh
set -eu
ffmpeg -y -v error \
  -i out/channel_soundtrack.wav \
  -i out/channel_voice/voice_track.wav \
  -filter_complex "[1:a]loudnorm=I=-16:TP=-1.5:LRA=9,pan=stereo|c0=c0|c1=c0,aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[voice][key];[0:a]aformat=sample_rates=48000:channel_layouts=stereo[bed];[bed][key]sidechaincompress=threshold=0.018:ratio=5:attack=25:release=450:makeup=1[m0];[m0]volume=0.55,apad=whole_dur=321[music];[voice][music]amix=inputs=2:normalize=0,alimiter=limit=0.89,loudnorm=I=-16:TP=-1.2:LRA=10,aformat=sample_rates=48000:channel_layouts=stereo[out]" \
  -map '[out]' -t 321 -c:a pcm_s24le out/channel_final.wav
echo out/channel_final.wav

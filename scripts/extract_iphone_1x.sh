#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <archive.zip> <sequence-name> <destination-root>" >&2
  exit 2
fi

archive=$1
sequence=$2
destination=$3

mkdir -p "${destination}"
unzip -q "${archive}" \
  "${sequence}/rgb/1x/*" \
  "${sequence}/flow3d_preprocessed/2d_tracks/1x/*" \
  "${sequence}/flow3d_preprocessed/aligned_depth_anything_colmap/1x/*" \
  "${sequence}/flow3d_preprocessed/track_anything/1x/*" \
  "${sequence}/flow3d_preprocessed/covisible/1x/*" \
  "${sequence}/flow3d_preprocessed/colmap/sparse/*" \
  "${sequence}/flow3d_preprocessed/colmap/scale.npy" \
  "${sequence}/keypoint/2x/train/*" \
  "${sequence}/splits/*" \
  "${sequence}/extra.json" \
  -d "${destination}"

echo "extracted ${sequence} 1x data to ${destination}/${sequence}"

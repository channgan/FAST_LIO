#!/usr/bin/env bash
# Materialize the pinned HKU sources with the workspace output and correctness fixes.
set -euo pipefail
source_dir=$(cd "$(dirname "$0")/.." && pwd)
dest=$1
commit=cc3c9e8b1469b33b8072764d6db2348ed6dc597f
mkdir -p "$dest"
git -C "$source_dir" archive "$commit" include src config/mid360.yaml | tar -x -C "$dest"
tree=$(git -C "$source_dir" rev-parse "$commit:include/ikd-Tree")
git -C "$source_dir/include/ikd-Tree" archive "$tree" | tar -x -C "$dest/include/ikd-Tree"
for patch_file in output.patch covariance-fix.patch preprocess-fixes.patch prediction.patch fc-imu-coverage.patch; do
    patch --quiet --batch -d "$dest" -p1 < "$source_dir/hku/$patch_file"
done

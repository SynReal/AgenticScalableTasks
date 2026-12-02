#!/usr/bin/env bash
# Project-local native simulation subset; never installs drivers or policy weights.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
runtime_root="$project_root/.synreal/runtime"
venv_dir="$runtime_root/.venv-openpi"
source_dir="$runtime_root/robocasa"
suite_dir="$runtime_root/robosuite"
assets_dir="$runtime_root/assets/robocasa"
revision=b4684e6ee37d377cc392e98302a6b916d588b415
suite_revision=5ce6643f3092639d08f7b0f90ed1c6a84f50552c
mkdir -p "$runtime_root"
uv python install 3.11.15
if [[ ! -x "$venv_dir/bin/python" ]]; then uv venv "$venv_dir" --python 3.11.15; fi
if [[ ! -d "$source_dir/.git" ]]; then
  git clone --filter=blob:none --no-checkout https://github.com/robocasa/robocasa.git "$source_dir"
fi
if [[ -f "$source_dir/setup.py" && -n "$(git -C "$source_dir" status --porcelain --untracked-files=no)" ]]; then
  echo 'RoboCasa source has local changes; refusing to replace it.' >&2
  exit 1
fi
git -C "$source_dir" fetch --depth 1 origin "$revision"
git -C "$source_dir" checkout --detach "$revision"
if [[ ! -d "$suite_dir/.git" ]]; then
  git clone --filter=blob:none --no-checkout https://github.com/ARISE-Initiative/robosuite.git "$suite_dir"
fi
if [[ -f "$suite_dir/setup.py" && -n "$(git -C "$suite_dir" status --porcelain --untracked-files=no)" ]]; then
  echo 'RoboSuite source has local changes; refusing to replace it.' >&2
  exit 1
fi
git -C "$suite_dir" fetch --depth 1 origin "$suite_revision"
git -C "$suite_dir" checkout --detach "$suite_revision"
uv pip install --python "$venv_dir/bin/python" -r "$project_root/scripts/requirements-robocasa-collection.txt" -c "$project_root/scripts/constraints-linux-py311.txt"
uv pip install --python "$venv_dir/bin/python" --no-deps -e "$suite_dir" -e "$source_dir"
# Existing external downloads live here; keep tracked assets in the checkout.
mkdir -p "$(dirname "$assets_dir")"
if [[ ! -e "$assets_dir" && ! -L "$assets_dir" ]]; then
  ln -s "$source_dir/robocasa/models/assets" "$assets_dir"
fi
echo "RoboCasa's actual asset root is $source_dir/robocasa/models/assets"
MUJOCO_GL=egl "$venv_dir/bin/python" -c 'import robocasa, robosuite, mujoco, numpy; print(robocasa.__version__, robosuite.__version__, mujoco.__version__, numpy.__version__)'
echo 'Native imports verified. External RoboCasa asset archives are separate; task reset must still be tested.'

#!/usr/bin/env bash
# Ubuntu/Debian host setup, based on the official NVIDIA Container Toolkit guide:
# https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
set -euo pipefail

if [[ "$EUID" -ne 0 ]]; then
  echo 'Run this script with sudo.' >&2
  exit 1
fi

apt-get update
apt-get install -y --no-install-recommends ca-certificates curl gnupg2

work_dir=$(mktemp -d)
trap 'rm -rf -- "$work_dir"' EXIT
curl --fail --silent --show-error --location \
  https://nvidia.github.io/libnvidia-container/gpgkey > "$work_dir/key.asc"
gpg --batch --yes --dearmor --output "$work_dir/key.gpg" "$work_dir/key.asc"
install -m 0644 "$work_dir/key.gpg" /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl --fail --silent --show-error --location \
  https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  > "$work_dir/toolkit.list"
install -m 0644 "$work_dir/toolkit.list" /etc/apt/sources.list.d/nvidia-container-toolkit.list

apt-get update
toolkit_version=1.20.2-1
apt-get install -y \
  "nvidia-container-toolkit=$toolkit_version" \
  "nvidia-container-toolkit-base=$toolkit_version" \
  "libnvidia-container-tools=$toolkit_version" \
  "libnvidia-container1=$toolkit_version"

if [[ -f /etc/docker/daemon.json ]]; then
  cp -p /etc/docker/daemon.json "/etc/docker/daemon.json.before-nvidia-$(date +%Y%m%d-%H%M%S)"
fi
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker
nvidia-ctk --version
docker info --format '{{range $name, $value := .Runtimes}}{{$name}} {{end}}'
echo 'NVIDIA Container Toolkit installed; Docker restarted.'

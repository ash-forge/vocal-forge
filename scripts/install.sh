#!/usr/bin/env bash
# Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial
#
# Vocal Forge Linux x64 Installer (CLI + Headless Web Studio + OpenAI /v1/audio/speech Server)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/ash-forge/vocal-forge/main/scripts/install.sh | bash

set -euo pipefail

REPO="ash-forge/vocal-forge"
VERSION="${VOCALFORGE_VERSION:-latest}"
SYSTEM_INSTALL=0
UNINSTALL=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version) VERSION="${2:?Missing value for --version}"; shift 2 ;;
    --system) SYSTEM_INSTALL=1; shift ;;
    --uninstall) UNINSTALL=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [ "$SYSTEM_INSTALL" -eq 1 ]; then
  BIN_DIR="/usr/local/bin"
  SHARE_DIR="/usr/local/share/vocal-forge"
else
  BIN_DIR="${HOME}/.local/bin"
  SHARE_DIR="${HOME}/.local/share/vocal-forge/app"
fi

if [ "$UNINSTALL" -eq 1 ]; then
  rm -f "${BIN_DIR}/vocal-forge"
  rm -rf "${SHARE_DIR}"
  echo "[Vocal Forge] Uninstalled cleanly."
  exit 0
fi

OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$OS" != "Linux" ] || [ "$ARCH" != "x86_64" ]; then
  echo "[Vocal Forge] Prebuilt zip targets Linux x86_64 (detected ${OS} ${ARCH})." >&2
  echo "Build from source with .NET 10: git clone https://github.com/${REPO}.git && dotnet run -- serve" >&2
  exit 1
fi

if [ "$VERSION" = "latest" ]; then
  VERSION="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" | sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  if [ -z "$VERSION" ]; then
    echo "[Vocal Forge] Could not resolve latest release tag. Pass --version v0.3.0 explicitly." >&2
    exit 1
  fi
fi

ASSET="VocalForge-${VERSION}-linux-x64.zip"
BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[Vocal Forge] Downloading ${ASSET} and SHA256SUMS.txt..."
curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

echo "[Vocal Forge] Verifying SHA-256 checksum..."
(cd "$TMP_DIR" && grep "  ${ASSET}$" SHA256SUMS.txt | sha256sum -c -)

mkdir -p "$BIN_DIR" "$SHARE_DIR"
unzip -o -q "${TMP_DIR}/${ASSET}" -d "$SHARE_DIR"
chmod +x "${SHARE_DIR}/vocal-forge"
ln -sf "${SHARE_DIR}/vocal-forge" "${BIN_DIR}/vocal-forge"

echo "[Vocal Forge] Installed! Run:"
echo "  vocal-forge serve --host 127.0.0.1 --port 18940"

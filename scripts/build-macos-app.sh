#!/usr/bin/env bash
# Build a runnable Horizon.app (Dock + menu-bar) for Apple Silicon / Intel Macs.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIST="${ROOT}/dist"
APP="${DIST}/Horizon.app"
CONTENTS="${APP}/Contents"
MACOS="${CONTENTS}/MacOS"
RESOURCES="${CONTENTS}/Resources"
ICON_DIR="${ROOT}/packaging/macos/icons"

echo "==> Generating icons"
python3 "${ROOT}/scripts/generate-macos-icon.py"

echo "==> Assembling app bundle at ${APP}"
rm -rf "${APP}"
mkdir -p "${MACOS}" "${RESOURCES}"

# Info.plist — regular app (Dock icon) with menu-bar extra at runtime.
cat > "${CONTENTS}/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleExecutable</key>
  <string>Horizon</string>
  <key>CFBundleIdentifier</key>
  <string>ai.local.horizon.desktop</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Horizon</string>
  <key>CFBundleDisplayName</key>
  <string>Horizon</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>0.1.0</string>
  <key>CFBundleVersion</key>
  <string>0.1.0</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSPrincipalClass</key>
  <string>NSApplication</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
</dict>
</plist>
PLIST

if [[ -f "${ICON_DIR}/AppIcon.icns" ]]; then
  cp "${ICON_DIR}/AppIcon.icns" "${RESOURCES}/AppIcon.icns"
elif [[ -f "${ICON_DIR}/horizon-512.png" ]]; then
  cp "${ICON_DIR}/horizon-512.png" "${RESOURCES}/AppIcon.png"
  echo "warning: AppIcon.icns missing; Dock may show a generic icon until iconutil is available"
fi

# Menu-bar glyph also lives in the Python package; copy into Resources as a fallback path.
STATUS_PNG="${ROOT}/src/horizon/macos/resources/StatusItem.png"
if [[ -f "${STATUS_PNG}" ]]; then
  cp "${STATUS_PNG}" "${RESOURCES}/StatusItem.png"
fi

# Bundle a full CPython prefix INSIDE the .app (no symlinks to ~/.local).
# A bash `exec python` / outside-symlink launcher leaves
# NSBundle.bundleIdentifier=None; macOS 26 Control Center then refuses to host
# the menu-bar NSStatusItem (AppKit still returns a phantom window).
PYTHON_PREFIX="${RESOURCES}/python"
APP_PACKAGES="${RESOURCES}/app-packages"
LAUNCHER_SRC="${ROOT}/packaging/macos/horizon_launcher.c"

echo "==> Locating CPython prefix"
if command -v uv >/dev/null 2>&1; then
  UV_PY="$(cd "${ROOT}" && uv python find 3.15)"
else
  UV_PY="$(command -v python3)"
fi
UV_PY_REAL="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "${UV_PY}")"
CPYTHON_PREFIX="$(dirname "$(dirname "${UV_PY_REAL}")")"
if [[ ! -f "${CPYTHON_PREFIX}/include/python3.15/Python.h" ]]; then
  # Fallback: common uv layout / framework
  if [[ -f "${CPYTHON_PREFIX}/include/python3.15/Python.h" ]]; then
    :
  else
    echo "error: Python.h not found under ${CPYTHON_PREFIX}" >&2
    exit 1
  fi
fi
echo "    using ${CPYTHON_PREFIX}"

echo "==> Copying CPython into Resources/python"
mkdir -p "${PYTHON_PREFIX}"
# Exclude bulky/cache paths; keep stdlib + libpython dylib.
rsync -a \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude 'test/' \
  --exclude 'tests/' \
  --exclude 'Idle.app' \
  "${CPYTHON_PREFIX}/" "${PYTHON_PREFIX}/"

echo "==> Installing Horizon + deps into Resources/app-packages"
mkdir -p "${APP_PACKAGES}"
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "${PYTHON_PREFIX}/bin/python3.15" --target "${APP_PACKAGES}" "${ROOT}"
else
  "${PYTHON_PREFIX}/bin/python3.15" -m pip install --target "${APP_PACKAGES}" "${ROOT}"
fi

echo "==> Compiling Contents/MacOS/Horizon launcher (keeps NSBundle identity)"
clang -o "${MACOS}/Horizon" "${LAUNCHER_SRC}" \
  -I"${PYTHON_PREFIX}/include/python3.15" \
  -L"${PYTHON_PREFIX}/lib" \
  -lpython3.15 \
  -Wl,-rpath,@executable_path/../Resources/python/lib \
  -framework CoreFoundation
chmod +x "${MACOS}/Horizon"
# Ensure libpython is referenced via @rpath
install_name_tool -change \
  "$(otool -L "${MACOS}/Horizon" | awk '/libpython/{print $1; exit}')" \
  "@rpath/libpython3.15.dylib" \
  "${MACOS}/Horizon" 2>/dev/null || true

# PkgInfo
echo -n "APPL????" > "${CONTENTS}/PkgInfo"

echo "==> Done"
echo "App bundle: ${APP}"
echo
echo "Install to Applications + Dock:"
echo "  cp -R \"${APP}\" /Applications/"
echo "  open /Applications/Horizon.app"
echo "  # then right-click the Dock icon → Options → Keep in Dock"
echo
echo "Note: the app is ad-hoc unsigned. Gatekeeper may require:"
echo "  xattr -dr com.apple.quarantine /Applications/Horizon.app"
echo "  # or right-click → Open the first time"
echo "Code signing / notarization are not included in this build script."

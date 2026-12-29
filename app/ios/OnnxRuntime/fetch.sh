#!/bin/bash
# Get Microsoft's ONNX Runtime for iPhone from NuGet. The CocoaPods download
# host (download.onnxruntime.ai) served a certificate for another name on
# 2026-12-29, so the same version comes from here, pinned by SHA-512.
set -euo pipefail
cd "$(dirname "$0")"
[ -d onnxruntime.xcframework ] && exit 0
V=1.23.0
SHA='/gLCW+eWUXyjPJkrEmlGkRn9cdHd62s2MrJCq96WLixCXgyUK8xQi50r6uNS1+4FSTuYGrWxFDoFI6IPoJMHAA=='
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
if [ $# -gt 0 ]; then cp "$1" "$T/ort.zip"; else
  curl -fL -o "$T/ort.zip" "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$V/microsoft.ml.onnxruntime.$V.nupkg"
fi
[ "$(openssl dgst -sha512 -binary "$T/ort.zip" | base64 | tr -d '\n')" = "$SHA" ] || { echo 'ONNX Runtime checksum mismatch' >&2; exit 1; }
unzip -q "$T/ort.zip" runtimes/ios/native/onnxruntime.xcframework.zip -d "$T"
unzip -q "$T/runtimes/ios/native/onnxruntime.xcframework.zip" -d "$T/out"
mv "$(find "$T/out" -name onnxruntime.xcframework -type d | head -1)" .

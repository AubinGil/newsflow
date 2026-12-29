# Stands in for the onnxruntime-objc pod that onnxruntime_v2 asks for. The app
# only calls the C library through FFI, so the Objective-C wrapper is not needed.
Pod::Spec.new do |s|
  s.name = 'onnxruntime-objc'
  s.version = '1.23.0'
  s.summary = 'ONNX Runtime C library for iOS'
  s.homepage = 'https://github.com/microsoft/onnxruntime'
  s.license = 'MIT'
  s.author = 'Microsoft'
  s.source = { :path => '.' }
  s.platform = :ios, '15.1'
  s.static_framework = true
  s.vendored_frameworks = 'onnxruntime.xcframework'
  s.libraries = 'c++'
  # Nothing refers to the C API at link time, so ask the linker to keep it.
  s.user_target_xcconfig = { 'OTHER_LDFLAGS' => '$(inherited) -Wl,-u,_OrtGetApiBase' }
end

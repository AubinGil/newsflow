# NewsFlow reader

NewsFlow is a lightweight, intelligent recommendation engine that runs locally. The Flutter app runs on Windows with shared Dart code for Android and iOS. Physical phone builds remain untested. The app runs its bundled EmbeddingGemma 2 text model on the CPU. It requires no server.

## Run on this workstation

From the newsflow repository, with the existing local checkpoint and data in place, use PowerShell.

```powershell
.\.venv\Scripts\python.exe app\export_reader.py
.\.venv\Scripts\python.exe app\export_terms.py
Set-Location app
# Skip the next three lines when encoder/ has already been exported.
uv pip install --target build/encoder-tools transformers==5.27.1 onnx==1.24.0
$env:PYTHONPATH='build/encoder-tools'
..\.venv\Scripts\python.exe export_encoder.py
flutter pub get
flutter test
flutter build windows --release
```

The encoder export needs the cached google/embeddinggemma-2 snapshot under HF_HOME, a PyTorch environment with ONNX Runtime, and the project dependencies. It generates a local ONNX model and BPE tables in encoder/. The snapshot and generated assets are excluded from Git. To change models, regenerate both ONNX files and the tokenizer, and bump the vector cache version in semantic.dart. The export checks the quantized output against the original text tower. Use a fresh build directory for a new model.

To run the additional native Windows tests, put the onnxruntime_v2 package's windows directory on PATH and run `flutter test --dart-define=CHECK_ENCODER=true`. After the Windows reader completes indexing, add `--dart-define=CHECK_CACHE=true` to check the actual local edition. Build an ARM64 Android package with `flutter build apk --release --target-platform android-arm64`. Release APKs currently use the development signing key.

The first export bundles the offline starting edition, projected vectors, reader model and PyTorch test scores. The second uses scikit-learn and the existing MIND vectors to fit a title-based approximation for new articles. Both exports are local and excluded from Git. Refreshing the news requires no rebuild. Keep the executable in build/windows/x64/runner/Release with its data folder and DLLs.

To test a live sample, run `dart check_feeds.dart` in app, then `flutter test --dart-define=CHECK_RSS=true`. The check writes a sample under build and requires connectivity.

## Reading and privacy

Top stories checks 17 public RSS feeds at launch, every 30 minutes while running, and on manual refresh. Requests are the same for every reader. Feed providers see network requests. Opening a headline launches the publisher in your browser. Full articles require connectivity. The cache contains headlines, links and available short descriptions. The archive accumulates up to 30 days of available RSS stories. A fresh installation only gets articles still listed by the feeds. Failed refreshes leave the previous edition available.

Each Top stories page lists 14 stories and opens with a five-story slideshow. The page's leading story comes first. The other four slides prefer stories with a publisher photo, so the order can differ slightly from the ranking. In the grid, stories without a photo share compact rows, which can also change the order slightly. The slideshow advances every seven seconds and holds still under the pointer. It has arrows on wide windows, position dots and a pause button whose setting is remembered. It doesn't advance when the system asks for reduced motion.

NewsFlow keeps up to 50 distinct recently opened article IDs, bookmarks, topic choices and display settings on the device. A successful browser launch counts as an open. Older stories retained for reading history or bookmarks stay out of the main feed. Clearing history resets ranking. Preferences and the cache are separate from the web demo.

For you uses direct and semantic matches for selected topics. After indexing, a second ranking based on the ten most recent reads contributes to the final order via weighted reciprocal rank fusion. The existing SASRec checkpoint continues to use its original input features. Returning to the tab ranks unread stories using the SASRec reader and shows five at a time. The title lookup approximates the original projection. Its ranking quality has not been benchmarked against the full encoder. Headline overlap groups similar reports across publishers, so some related stories can appear separately.
Publisher photos load as stories enter the scrolling list. Requests go directly to approved image hosts, which can see the requesting IP and image URL. The app checks for cached images older than three days at launch. Offline images depend on the temporary cache.

The top search box matches the downloaded edition locally. Choose Follow to add the search to For you, or tap Following to remove it. Music includes Pitchfork and The Guardian Music. Custom searches show whole-word matches first. The encoder uses a title and short summary excerpt (up to 80 tokens including the prompt) to create a normalized 256-dimensional vector. An isolate caches vectors by content in gemma2-256-v1.bin alongside the edition. New or changed content is indexed on refresh. Queries stay local. Up to 15 related results can follow after removing duplicate groups. The similarity cutoffs are heuristics calibrated on a small RSS sample. Relevance and performance on physical phones still need evaluation. Keyword search stays available while indexing and on encoder failure. Followed terms are saved locally even if there are no current results.

Deals loads US offers from TechBargains and 9to5Toys while the tab is open. Deal keywords are saved separately from news interests. Prices and stock are set by the retailer.

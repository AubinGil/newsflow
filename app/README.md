# NewsFlow reader

The Flutter app runs on Windows with shared Dart code for Android and iOS. Physical phone builds remain untested. The app requires neither a server nor a language model.

## Run on this workstation

From the newsflow repository, with the existing local checkpoint and data in place, use PowerShell.

```powershell
.\.venv\Scripts\python.exe app\export_reader.py
.\.venv\Scripts\python.exe app\export_terms.py
Set-Location app
flutter pub get
flutter test
flutter build windows --release
```

The first export bundles the offline starting edition, projected vectors, reader model and PyTorch test scores. The second uses scikit-learn and the existing MIND vectors to fit a title-based approximation for new articles. Both exports are local and excluded from Git. Refreshing the news requires no rebuild. Keep the executable in build/windows/x64/runner/Release with its data folder and DLLs.

To test a live sample, run `dart check_feeds.dart` in app, then `flutter test --dart-define=CHECK_RSS=true`. The check writes a sample under build and requires connectivity.

## Reading and privacy

Top stories checks ten public RSS feeds at launch, every 30 minutes while running, and on manual refresh. Requests are the same for every reader. Feed providers see network requests. Opening a headline launches the publisher in your browser. Full articles require connectivity. The cache contains headlines, links and available short descriptions. Failed refreshes leave the previous edition available.

NewsFlow keeps up to 50 distinct recently opened article IDs, bookmarks, topic choices and display settings on the device. A successful browser launch counts as an open. Older stories retained for reading history or bookmarks stay out of the main feed. Clearing history resets ranking. Preferences and the cache are separate from the web demo.

For you filters by selected topics using local keywords and publisher names. Returning to the tab ranks unread stories using the SASRec reader and shows five at a time. The title lookup approximates the original projection. Its ranking quality has not been benchmarked against the full encoder. Headline overlap groups similar reports across publishers, so some related stories can appear separately.
Publisher photos load as stories enter the scrolling list. Requests go directly to approved image hosts, which can see the requesting IP and image URL. The app checks for cached images older than three days at launch. Offline images depend on the temporary cache.

The top search box matches the downloaded edition locally. Choose Follow to add the search to For you, or tap Following to remove it. Music includes Pitchfork and The Guardian Music. Custom searches match all terms in the headline, publisher name and feed description. Followed terms are saved locally even if there are no current results.

Deals loads US offers from TechBargains and 9to5Toys while the tab is open. Deal keywords are saved separately from news interests. Prices and stock are set by the retailer.

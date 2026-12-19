import 'dart:convert';
import 'dart:io';
import 'dart:isolate';
import 'dart:math';
import 'dart:typed_data';
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';
import 'edition.dart';
import 'feeds.dart';
import 'ranker.dart';

Future<File> cacheFile() async {
  final dir = await getApplicationSupportDirectory();
  return File('${dir.path}/edition-v1.json');
}

Future<Edition> startEdition() async {
  final base = await Edition.load();
  try {
    final rows = (jsonDecode(await (await cacheFile()).readAsString()) as List)
        .cast<RowData>();
    if (rows.isNotEmpty) return await assemble(base, rows);
  } catch (_) {
    /* First launch or invalid cache. */
  }
  return base;
}

Future<Edition> refreshEdition(Edition current) async {
  final fresh = await Isolate.run(fetchFeeds);
  if (fresh.isEmpty) throw StateError('No publishers available');
  final rows = merge(current, fresh);
  final updated = await assemble(current, rows);
  final target = await cacheFile();
  final tmp = File('${target.path}.tmp');
  await tmp.writeAsString(jsonEncode(rows), flush: true);
  await tmp.rename(target.path);
  return updated;
}

List<RowData> merge(Edition current, List<RowData> fresh) {
  final retained = {...current.history, ...current.saved};
  final byId = {for (final r in fresh) r['news_id']: r};
  for (final s in current.byId.values) {
    if (byId.containsKey(s.id)) continue;
    final recent = DateTime.now().difference(s.seen) < const Duration(days: 30);
    if (!recent && !retained.contains(s.id)) continue;
    byId[s.id] = {
      'news_id': s.id,
      'url': s.url,
      'image': s.image,
      'title': s.title,
      'abstract': s.summary,
      'source': s.source,
      'first_seen': s.seen.toUtc().toIso8601String(),
      'hidden': !recent,
    };
  }
  return byId.values.toList()
    ..sort((a, b) => b['first_seen'].compareTo(a['first_seen']));
}

Future<Edition> assemble(Edition current, List<RowData> rows) async {
  final words =
      (jsonDecode(await rootBundle.loadString('assets/terms.json')) as List)
          .cast<String>();
  final weights = Float32List.sublistView(
    await rootBundle.load('assets/terms.bin'),
  );
  final ranker = current.ranker;
  final result = await Isolate.run(() {
    groupHeadlines(rows.where((r) => r['hidden'] != true).toList());
    final stories = List.generate(rows.length, (i) => Story(i, rows[i]));
    return (
      stories,
      ranker.withArticles(encodeTitles(stories, words, weights), rows.length),
    );
  });
  return Edition(result.$1, current.prefs, result.$2);
}

// Apply the title-only TF-IDF ridge approximation exported by export_terms.py.
Float32List encodeTitles(
  List<Story> stories,
  List<String> words,
  Float32List weights,
) {
  final dict = {for (int i = 0; i < words.length; i++) words[i]: i};
  final matrix = Float32List(stories.length * width);
  final tokens = RegExp('[a-z0-9]{2,}');
  for (final s in stories) {
    final terms = tokens
        .allMatches(s.title.toLowerCase())
        .map((m) => dict[m[0]])
        .whereType<int>()
        .toSet();
    final norm = sqrt(
      terms.fold<double>(0, (sum, t) => sum + pow(weights[width + t], 2)),
    );
    final start = s.index * width;
    matrix.setRange(start, start + width, weights);
    for (final t in terms) {
      final scale = weights[width + t] / norm;
      final offset = width + words.length + t * width;
      for (int j = 0; j < width; j++) {
        matrix[start + j] += scale * weights[offset + j];
      }
    }
  }
  return matrix;
}

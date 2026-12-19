import 'dart:async';
import 'dart:isolate';
import 'dart:math';
import 'dart:typed_data';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:path_provider/path_provider.dart';
import 'edition.dart';
import 'encoder.dart';
import 'ranker.dart';

class SemanticSearch {
  final void Function() notify;
  SemanticSearch(this.notify);
  final documents = <String, Float32List>{};
  final queries = <String, Float32List>{};
  final pending = <String>{};
  final results = <String, Set<String>>{};
  final events = ReceivePort();
  SendPort? worker;
  int version = 0;
  bool failed = false, closed = false;
  Documents texts = {};

  Future<void> start() async {
    events.listen((message) {
      if (message is SendPort) {
        worker = message;
        if (closed) {
          message.send(null);
          events.close();
          return;
        }
        message.send((version, texts));
        for (final q in pending) {
          message.send(q);
        }
      } else if (message is (int, Vectors)) {
        if (message.$1 != version) return;
        documents.addAll(message.$2);
        results.clear();
      } else if (message is (String, Float32List)) {
        pending.remove(message.$1);
        queries[message.$1] = message.$2;
        if (queries.length > 100) queries.remove(queries.keys.first);
      } else {
        debugPrint('Local encoder unavailable: $message');
        failed = true;
        worker = null;
      }
      if (!closed) notify();
    });
    try {
      final dir = await getApplicationSupportDirectory();
      if (closed) {
        events.close();
        return;
      }
      await Isolate.spawn(encoderWorker, (
        await TextEncoder.assets(),
        events.sendPort,
        '${dir.path}/gemma2-256-v1.bin',
      ), onError: events.sendPort);
    } catch (_) {
      failed = true;
      if (!closed) notify();
    }
  }

  void update(Edition edition) {
    version++;
    final next = {
      for (final s in edition.stories)
        if (!s.hidden || edition.history.contains(s.id))
          s.id: 'title: ${s.title} | text: ${s.summary}',
    };
    documents.removeWhere((key, v) => next[key] != texts[key]);
    texts = next;
    results.clear();
    worker?.send((version, texts));
    for (final name in edition.interests) {
      request(name);
    }
  }

  void request(String term) {
    if (failed ||
        term.isEmpty ||
        queries.containsKey(term) ||
        !pending.add(term)) {
      return;
    }
    worker?.send(term);
  }

  Set<String> related(String term) {
    final vector = queries[term];
    if (vector == null || documents.isEmpty) return {};
    if (results.length > 100) results.clear();
    return results.putIfAbsent(term, () {
      final scores = <String, double>{};
      double total = 0, squares = 0, best = 0;
      for (final e in documents.entries) {
        final score = dot(vector, e.value, 0, 0, 256);
        scores[e.key] = score;
        total += score;
        squares += score * score;
        best = max(best, score);
      }
      // Guard against filling a sparse search with weak nearest neighbours.
      final mean = total / scores.length;
      final sigma = sqrt(max(0, squares / scores.length - mean * mean));
      final floor = max(
        .70,
        max(best - .035, scores.length > 40 ? mean + 2 * sigma : 0.0),
      );
      final hits = scores.keys.where((k) => scores[k]! >= floor).toList()
        ..sort((a, b) => scores[b]!.compareTo(scores[a]!));
      return hits.take(15).toSet();
    });
  }

  List<Story> search(Edition data, String query) {
    final direct = data.search(query);
    final seen = direct.map((s) => s.group).toSet();
    for (final id in related(data.topicName(query))) {
      final story = data.byId[id];
      if (story != null && !story.hidden && seen.add(story.group)) {
        direct.add(story);
      }
    }
    return direct;
  }

  List<Story> personalize(Edition data, List<Story> ranked) {
    final relatedIds = data.interests.expand(related).toSet();
    final allowed = data.interests.isEmpty
        ? ranked
        : ranked
              .where(
                (s) =>
                    relatedIds.contains(s.id) ||
                    data.interests.any(s.matchesTopic),
              )
              .toList();
    final recent = data.history.reversed
        .map((id) => documents[id])
        .whereType<Float32List>()
        .take(10)
        .toList();
    if (recent.isEmpty || documents.length < texts.length) return allowed;
    // Keep the trained reader in its original space and blend ranks only.
    final affinity = <Story, double>{};
    for (final s in allowed) {
      final v = documents[s.id];
      if (v != null) {
        affinity[s] = recent.map((h) => dot(h, v, 0, 0, 256)).reduce(max);
      }
    }
    final semantic = affinity.keys.toList()
      ..sort((a, b) => affinity[b]!.compareTo(affinity[a]!));
    final scores = {
      for (var i = 0; i < allowed.length; i++) allowed[i]: 1 / (20 + i),
    };
    for (var i = 0; i < semantic.length; i++) {
      final s = semantic[i];
      scores[s] = scores[s]! + .4 / (20 + i);
    }
    return [...allowed]..sort((a, b) => scores[b]!.compareTo(scores[a]!));
  }

  void dispose() {
    closed = true;
    worker?.send(null);
    if (worker != null || failed) events.close();
  }
}

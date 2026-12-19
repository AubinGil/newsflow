import 'dart:convert';
import 'package:crypto/crypto.dart';
import 'package:newsflow/encoder.dart';
import 'dart:io';
import 'dart:typed_data';
import 'package:flutter_test/flutter_test.dart';
import 'package:newsflow/edition.dart';
import 'package:newsflow/feeds.dart';
import 'package:newsflow/refresh.dart';
import 'package:newsflow/semantic.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  test(
    'Direct matches precede semantic matches and reject embedded words',
    () async {
      SharedPreferences.setMockInitialValues({
        'interests': ['Anthropic'],
      });
      final base = await Edition.load();
      final now = DateTime.now().toUtc();
      final rows = <RowData>[
        for (final name in [
          'Philanthropic event',
          'Anthropic research',
          'Claude release',
          'Old post',
        ])
          {
            'news_id': name,
            'url': 'https://example.org',
            'source': 'NPR',
            'title': name,
            'first_seen': now
                .subtract(Duration(days: name == 'Old post' ? 31 : 10))
                .toIso8601String(),
          },
      ];
      final data = await assemble(base, rows);
      final index = SemanticSearch(() {})..update(data);
      addTearDown(index.dispose);
      index.events.close();
      index.queries['Anthropic'] = Float32List.fromList([
        1,
        ...List.filled(255, 0.0),
      ]);
      index.documents['Claude release'] = index.queries['Anthropic']!;
      expect(index.search(data, 'anthropic').map((s) => s.id), [
        'Anthropic research',
        'Claude release',
      ]);
      expect(index.personalize(data, data.stories).map((s) => s.id), [
        'Anthropic research',
        'Claude release',
      ]);
      expect(merge(data, []).length, 3);
    },
  );
  if (const bool.fromEnvironment('CHECK_CACHE')) {
    test('Search actual cached news and on-device vectors', () async {
      SharedPreferences.setMockInitialValues({});
      final root = Directory(
        '${Platform.environment["APPDATA"]}/NewsFlow/NewsFlow',
      );
      final rows =
          (jsonDecode(File('${root.path}/edition-v1.json').readAsStringSync())
                  as List)
              .cast<RowData>();
      final data = await assemble(await Edition.load(), rows);
      final index = SemanticSearch(() {})..update(data);
      addTearDown(index.dispose);
      index.events.close();
      await checkCache(index, root, data);
    });
  }
}

Future<void> checkCache(
  SemanticSearch index,
  Directory root,
  Edition data,
) async {
  final enc = await TextEncoder.load();
  addTearDown(enc.dispose);
  final file = File('${root.path}/gemma2-256-v1.bin').readAsBytesSync();
  final cache = {
    for (int i = 0; i < file.length; i += 1056)
      base64Encode(file.sublist(i, i + 32)): Float32List.view(
        file.buffer,
        i + 32,
        256,
      ),
  };
  for (final e in index.texts.entries) {
    index.documents[e.key] =
        cache[base64Encode(sha256.convert(utf8.encode(e.value)).bytes)]!;
  }
  for (final q in ['rocket', 'Anthropic', 'video games', 'zzqxxzz']) {
    index.queries[data.topicName(q)] = enc.encode(
      'task: search result | query: ${data.topicName(q)}',
    );
    final list = index.search(data, q);
    final n = data.search(q).length;
    stdout.writeln(
      '$q $n direct ${list.length - n} related ${list.skip(n).take(3).map((s) => s.title)}',
    );
    if (q == 'rocket') expect(list.length, greaterThan(n));
    if (q == 'Anthropic') {
      expect(list.any((s) => s.title.contains('Harvey Goldsmith')), isFalse);
    }
  }
}

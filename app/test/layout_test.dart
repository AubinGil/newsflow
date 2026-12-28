import 'dart:math';
import 'package:flutter_test/flutter_test.dart';
import 'package:newsflow/edition.dart';
import 'package:newsflow/layout.dart';

// 'P' is a photo story and 'T' a text-only one.
List<Story> stories(String kinds) => [
  for (var i = 0; i < kinds.length; i++)
    Story(i, {
      'news_id': 'n$i',
      'title': 'Story $i',
      'source': 'Wire',
      'url': 'https://example.com/$i',
      'first_seen': '2026-12-18T12:00:00Z',
      'image': kinds[i] == 'P' ? 'https://example.com/$i.jpg' : null,
    }),
];

List<List<List<int>>> pack(String kinds, int columns) => [
  for (final row in packRows(stories(kinds), columns))
    [
      for (final slot in row) [for (final s in slot) s.index],
    ],
];

void main() {
  test('Photo and text-only stories get their own rows', () {
    expect(pack('PTPTTP', 3), [
      [
        [0],
        [2],
        [5],
      ],
      [
        [1],
        [3],
        [4],
      ],
    ]);
  });

  test('A lone headline keeps its place and spans the row', () {
    expect(pack('T${'P' * 30}T', 3).first, [
      [0],
    ]);
  });

  test('The last photos are joined by stacked headlines', () {
    expect(pack('PPTT', 3), [
      [
        [0],
        [1],
        [2, 3],
      ],
    ]);
    expect(pack('PPPP', 3).last, [
      [3],
      [],
      [],
    ]);
    expect(pack('TTTT', 3).last, [
      [3],
      [],
      [],
    ]);
  });

  test('The final row mixes the last photos with nearby headlines', () {
    expect(pack('PPPTTP', 3).last, [
      [3],
      [4],
      [5],
    ]);
    expect(pack('PPPTTTTP', 3).last, [
      [3, 4],
      [5, 6],
      [7],
    ]);
  });

  test('One column keeps the ranked order', () {
    expect(pack('PTP', 1), [
      [
        [0],
      ],
      [
        [1],
      ],
      [
        [2],
      ],
    ]);
  });

  test('Every story appears once, close to its rank, with no gaps', () {
    final random = Random(1);
    for (var round = 0; round < 500; round++) {
      final columns = 2 + random.nextInt(2);
      final share = random.nextDouble();
      final kinds = [
        for (var i = random.nextInt(60); i > 0; i--)
          random.nextDouble() < share ? 'P' : 'T',
      ].join();
      final rows = pack(kinds, columns);
      final order = rows.expand((r) => r).expand((s) => s).toList();
      expect([...order]..sort(), List.generate(kinds.length, (i) => i));
      final lastPhoto = kinds.lastIndexOf('P');
      for (final row in rows) {
        final all = row.expand((s) => s);
        final mixed = {for (final i in all) kinds[i]}.length > 1;
        if (mixed) expect(all, contains(lastPhoto));
      }
      // A row starts with the best story left.
      final left = {for (var i = 0; i < kinds.length; i++) i};
      for (final row in rows) {
        expect(row.first.first, left.reduce(min));
        left.removeAll(row.expand((s) => s));
      }
    }
  });
}

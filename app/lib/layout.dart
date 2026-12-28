import 'edition.dart';

/// One grid row. Each slot holds a story, a stack of text-only stories, or
/// nothing at the end of the list.
typedef StoryRow = List<List<Story>>;

/// Arranges ranked stories so a short text-only story never sits beside a tall
/// photo one with blank space below it. The highest-ranked story left always
/// starts the next row, which keeps the order close to the ranking.
List<StoryRow> packRows(List<Story> stories, int columns) {
  if (columns == 1) {
    return [
      for (final s in stories)
        [
          [s],
        ],
    ];
  }
  final photos = <int>[], texts = <int>[];
  for (var i = 0; i < stories.length; i++) {
    (stories[i].image == null ? texts : photos).add(i);
  }
  final rows = <List<List<int>>>[];
  var p = 0, t = 0;
  while (p < photos.length || t < texts.length) {
    final row = <List<int>>[];
    // Slots left over once every remaining photo is placed.
    final open = columns - (photos.length - p);
    final last = p < photos.length && open > 0 && texts.length - t <= open * 3;
    if (!last &&
        (p == photos.length || (t < texts.length && texts[t] < photos[p]))) {
      // Only nearby stories join. A shorter row stretches to the full width.
      final limit = texts[t] + columns * 3;
      while (row.length < columns && t < texts.length && texts[t] < limit) {
        row.add([texts[t++]]);
      }
      if (p == photos.length) {
        while (row.length < columns) {
          row.add([]);
        }
      }
    } else {
      while (row.length < columns && p < photos.length) {
        row.add([photos[p++]]);
      }
      if (open > 0) {
        // Stack the next headlines beside the last photos, best story first.
        final rest = texts.skip(t).take(open * 3).toList();
        final size = (rest.length / open).ceil();
        for (var k = 0; k < open; k++) {
          row.add(rest.skip(k * size).take(size).toList());
        }
        t += rest.length;
        int rank(List<int> slot) => slot.firstOrNull ?? stories.length;
        row.sort((a, b) => rank(a).compareTo(rank(b)));
      }
    }
    rows.add(row);
  }
  return [
    for (final row in rows)
      [
        for (final slot in row) [for (final i in slot) stories[i]],
      ],
  ];
}

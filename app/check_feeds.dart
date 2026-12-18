import 'lib/feeds.dart';
import 'dart:convert';
import 'dart:io';

Future<void> main() async {
  final rows = await fetchFeeds();
  rows.sort((a, b) => b['first_seen'].compareTo(a['first_seen']));
  groupHeadlines(rows);
  for (final name in feeds.keys) {
    final matches = rows.where((r) => r['source'] == name);
    stdout.writeln('$name ${matches.length} ${matches.firstOrNull?['first_seen']}');
  }
  stdout.writeln('Grouped ${rows.where((r) => r['news_id'] != r['cluster_id']).length}');
  File('build/checked.json').writeAsStringSync(jsonEncode(rows));
}

import 'dart:io';
import 'dart:convert';
import 'lib/offers.dart';

Future<void> main() async {
  final offers = await fetchOffers();
  for (final name in dealFeeds.keys) {
    final items = offers.where((e) => e['source'] == name);
    stdout.writeln(
      '$name ${items.length}, with photos ${items.where((r) => r["image"] != null).length}',
    );
  }
  for (final term in [
    'Apple',
    'SSD',
    'laptop',
    'monitor',
    'gaming',
    'headphones',
  ]) {
    stdout.writeln(
      '$term ${offers.where((e) => matches(e["title"], [term]).isNotEmpty).length}',
    );
  }
  await File('build/offers.json').writeAsString(jsonEncode(offers));
}

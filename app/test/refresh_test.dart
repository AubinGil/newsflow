import 'dart:convert';
import 'dart:io';
import 'package:flutter_test/flutter_test.dart';
import 'package:newsflow/edition.dart';
import 'package:newsflow/feeds.dart';
import 'package:newsflow/refresh.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  test(
    'Gaming searches and followed interests include consoles and games coverage',
    () async {
      SharedPreferences.setMockInitialValues({
        'interests': ['video games'],
      });
      final data = await assemble(await Edition.load(), [
        for (final title in ['Xbox PC app', '007 sequel', 'Olympic Games'])
          {
            'news_id': title,
            'title': title,
            'source': title == '007 sequel' ? 'The Guardian Games' : 'BBC News',
            'first_seen': DateTime.now().toUtc().toIso8601String(),
            'url': 'https://example.org/story',
          },
      ]);
      for (final query in ['video games', 'Gaming', 'video game', 'games']) {
        expect(
          data.search(query).map((s) => s.title),
          unorderedEquals(['Xbox PC app', '007 sequel']),
        );
      }
      expect(data.filter(data.stories).length, 2);
      expect(data.search('Xbox').single.title, 'Xbox PC app');
    },
  );
  test(
    'Choose high resolution publisher images and reject tracking pixels',
    () {
      final now = DateTime.utc(2026, 12, 18, 17);
      final feed = parseFeed(
        'The Guardian',
        '''<rss xmlns:media="http://search.yahoo.com/mrss/"><channel><item>
      <link>https://www.theguardian.com/world/example</link><title>Example</title>
      <pubDate>Fri, 18 Dec 2026 12:00:00 GMT</pubDate>
      <media:content width="140" url="https://i.guim.co.uk/small.jpg"/>
      <media:content width="700" url="https://i.guim.co.uk/large.jpg"/>
      <media:content width="800" url="https://i.guim.co.uk/pixel.jpg"/>
      <media:content width="900" url="https://example.org/remote.jpg"/>
      </item></channel></rss>''',
        now,
      );
      expect(feed.single['image'], 'https://i.guim.co.uk/large.jpg');
    },
  );
  test(
    'Only recent publisher links accepted with publication time normalized',
    () {
      final now = DateTime.utc(2026, 12, 18, 17);
      final rows = parseFeed(
        'NPR',
        '<rss><channel>${['https://www.npr.org/path/', 'https://npr.org.bad.com/path', 'javascript:alert(1)', 'https://npr.org@bad.com/path'].map((u) => '<item><title>Cybersecurity &amp; privacy</title><link>$u</link><pubDate>Fri, 18 Dec 2026 10:53:15 -0500</pubDate></item>').join()}</channel></rss>',
        now,
      );
      expect(rows.single['url'], 'https://www.npr.org/path/');
      expect(rows.single['first_seen'], '2026-12-18T15:53:15.000Z');
      expect(rows.single['title'], 'Cybersecurity & privacy');
    },
  );
  test(
    'New edition retains saved and opened stories and ranks new titles',
    () async {
      SharedPreferences.setMockInitialValues({
        'interests': ['Cybersecurity'],
      });
      final base = await Edition.load();
      base.saved.add(base.top.first.id);
      await base.read(base.top.last);
      final rows = merge(base, [
        for (final name in ['Cybersecurity news', 'Sports news'])
          {
            'news_id': name,
            'title': name,
            'first_seen': DateTime.now().toUtc().toIso8601String(),
            'source': 'BBC News',
            'url': 'https://www.bbc.co.uk/news/example',
          },
      ]);
      final updated = await assemble(base, rows);
      expect(
        updated.byId.keys,
        containsAll([base.top.first.id, base.top.last.id]),
      );
      expect(
        updated.filter(await updated.recommend()).first.title,
        'Cybersecurity news',
      );
      expect(updated.search('cybersecurity').first.title, 'Cybersecurity news');
    },
  );
  if (const bool.fromEnvironment('CHECK_RSS')) {
    test('Real titles are ranked on device', () async {
      SharedPreferences.setMockInitialValues({});
      final rows =
          (jsonDecode(File('build/checked.json').readAsStringSync()) as List)
              .cast<RowData>();
      final data = await assemble(await Edition.load(), rows);
      await data.read(data.top.first);
      final list = await data.recommend();
      expect(list.length, greaterThan(40));
      expect(data.search('cybersecurity'), isNotEmpty);
    });
  }
}

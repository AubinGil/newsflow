import 'dart:typed_data';
import 'photo_urls.dart';
import 'dart:convert';
import 'dart:io';
import 'package:crypto/crypto.dart';
import 'package:html/parser.dart' as html;
import 'package:xml/xml.dart';

typedef RowData = Map<String, dynamic>;
const feeds = {
  'SpaceNews': ('https://spacenews.com/feed/', 'spacenews.com'),
  'Spaceflight Now': ('https://spaceflightnow.com/feed/', 'spaceflightnow.com'),
  'Space.com': ('https://www.space.com/feeds/all', 'space.com'),
  'TechCrunch AI': (
    'https://techcrunch.com/category/artificial-intelligence/feed/',
    'techcrunch.com',
  ),
  'The Guardian AI': (
    'https://www.theguardian.com/technology/artificialintelligenceai/rss',
    'theguardian.com',
  ),
  'PC Gamer': ('https://www.pcgamer.com/rss/', 'pcgamer.com'),
  'The Guardian Games': (
    'https://www.theguardian.com/games/rss',
    'theguardian.com',
  ),
  'Pitchfork': ('https://pitchfork.com/feed/feed-news/rss', 'pitchfork.com'),
  'The Guardian Music': (
    'https://www.theguardian.com/music/rss',
    'theguardian.com',
  ),
  'BBC News': ('https://feeds.bbci.co.uk/news/rss.xml', 'bbc.co.uk'),
  'NPR': ('https://feeds.npr.org/1001/rss.xml', 'npr.org'),
  'The Guardian': ('https://www.theguardian.com/world/rss', 'theguardian.com'),
  'Al Jazeera': ('https://www.aljazeera.com/xml/rss/all.xml', 'aljazeera.com'),
  'Ars Technica': (
    'https://feeds.arstechnica.com/arstechnica/index',
    'arstechnica.com',
  ),
  'The Hacker News': (
    'https://feeds.feedburner.com/TheHackersNews',
    'thehackernews.com',
  ),
  'Krebs on Security': (
    'https://krebsonsecurity.com/feed/',
    'krebsonsecurity.com',
  ),
  'NASA': ('https://www.nasa.gov/news-release/feed/', 'nasa.gov'),
};

DateTime? publication(String value) {
  final zone = RegExp(r'([+-])(\d\d)(\d\d)$').firstMatch(value);
  final offset = zone == null
      ? 0
      : (zone[1] == '-' ? -1 : 1) *
            (int.parse(zone[2]!) * 60 + int.parse(zone[3]!));
  final raw = value
      .replaceFirst(RegExp(r'[+-]\d{4}$'), 'GMT')
      .replaceFirstMapped(RegExp(r', (\d) '), (m) => ', 0${m[1]!} ');
  try {
    return HttpDate.parse(raw).subtract(Duration(minutes: offset));
  } on HttpException {
    return DateTime.tryParse(value)?.toUtc();
  }
}

List<RowData> parseFeed(String source, String xml, DateTime now) {
  final result = <RowData>[];
  final domain = feeds[source]!.$2;
  for (final item in XmlDocument.parse(xml).findAllElements('item').take(80)) {
    String field(String name) => item.getElement(name)?.innerText.trim() ?? '';
    final uri = Uri.tryParse(field('link'));
    if (uri == null ||
        uri.scheme != 'https' ||
        uri.userInfo.isNotEmpty ||
        uri.hasPort ||
        !(uri.host == domain || uri.host.endsWith('.$domain')) ||
        uri.path.length < 2) {
      continue;
    }
    final url = uri.removeFragment().toString();
    final title = html.parseFragment(field('title')).text?.trim() ?? '';
    final stamp = publication(field('pubDate'));
    if (title.isEmpty ||
        stamp == null ||
        stamp.isAfter(now.add(const Duration(minutes: 15))) ||
        now.difference(stamp) > const Duration(days: 30)) {
      continue;
    }
    final key = uri
        .replace(path: uri.path.replaceFirst(RegExp(r'/$'), ''))
        .removeFragment();
    final id =
        'LIVE-${sha256.convert(utf8.encode(key.toString())).toString().substring(0, 16)}';
    final summary = (html.parseFragment(field('description')).text ?? '')
        .replaceAll(RegExp(r'\s+'), ' ')
        .trim();
    result.add({
      'news_id': id,
      'image': feedPhoto(item, source),
      'title': title,
      'abstract': summary.length > 600 ? '' : summary,
      'url': url,
      'source': source,
      'first_seen': stamp.toUtc().toIso8601String(),
    });
  }
  return result;
}

Future<List<RowData>> download(String source) =>
    downloadFeed(source, feeds[source]!.$1, parseFeed);

Future<List<RowData>> downloadFeed(
  String source,
  String endpoint,
  List<RowData> Function(String, String, DateTime) parse,
) async {
  final client = HttpClient()
    ..connectionTimeout = const Duration(seconds: 6)
    ..userAgent = 'NewsFlow/1.0 RSS reader';
  Future<List<RowData>> request() async {
    final req = await client.getUrl(Uri.parse(endpoint));
    final response = await req.close();
    if (response.statusCode != 200) throw HttpException('Feed unavailable');
    final bytes = BytesBuilder(copy: false);
    await for (final chunk in response) {
      bytes.add(chunk);
      if (bytes.length > 3000000) throw FormatException('Oversized feed');
    }
    return parse(
      source,
      utf8.decode(bytes.takeBytes()),
      DateTime.now().toUtc(),
    );
  }

  try {
    return await request().timeout(const Duration(seconds: 14));
  } catch (_) {
    return [];
  } finally {
    client.close(force: true);
  }
}

Future<List<RowData>> fetchFeeds() async {
  final lists = await Future.wait(feeds.keys.map(download));
  return lists.expand((rows) => rows).toList();
}

// Only group headlines with substantial shared terms across publishers.
void groupHeadlines(List<RowData> rows) {
  final seeds = <({Set<String> words, RowData story})>[];
  final postings = <String, List<int>>{};
  for (final row in rows) {
    final words =
        RegExp('[a-z0-9]{3,}')
            .allMatches((row['title'] as String).toLowerCase())
            .map((m) => m[0]!)
            .toSet()
          ..removeAll([
            'the',
            'and',
            'for',
            'from',
            'after',
            'with',
            'says',
            'how',
            'why',
            'new',
            'are',
            'this',
            'that',
            'over',
            'into',
          ]);
    row['cluster_id'] = row['news_id'];
    // Only seeds sharing at least four distinct words can match.
    final counts = <int, int>{};
    for (final word in words) {
      for (final i in postings[word] ?? const <int>[]) {
        counts[i] = (counts[i] ?? 0) + 1;
      }
    }
    final candidates = counts.keys.where((i) => counts[i]! >= 4).toList()
      ..sort();
    for (final i in candidates) {
      final seed = seeds[i];
      if (seed.story['source'] == row['source']) continue;
      final common = words.intersection(seed.words).length;
      if (common >= 4 &&
          common * 2 / (words.length + seed.words.length) >= .60) {
        row['cluster_id'] = seed.story['news_id'];
        break;
      }
    }
    if (row['cluster_id'] == row['news_id']) {
      for (final word in words) {
        (postings[word] ??= []).add(seeds.length);
      }
      seeds.add((words: words, story: row));
    }
  }
}

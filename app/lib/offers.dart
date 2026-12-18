import 'package:html/parser.dart' as html;
import 'package:xml/xml.dart';
import 'feeds.dart';
import 'photo_urls.dart';

const dealFeeds = {
  'TechBargains': 'https://www.techbargains.com/rss.xml',
  '9to5Toys': 'https://9to5toys.com/feed/',
};

const merchants = {
  'amazon.com',
  'woot.com',
  'bestbuy.com',
  'costco.com',
  'walmart.com',
  'ebay.com',
  'dell.com',
  'lenovo.com',
  'newegg.com',
  'target.com',
  'adidas.com',
  'nike.com',
  'macys.com',
  'homedepot.com',
  'bhphotovideo.com',
  'apple.com',
  'samsung.com',
  'techbargains.com',
};

List<RowData> parseDeals(String source, String xml, DateTime now) {
  final offers = <RowData>[];
  for (final item in XmlDocument.parse(xml).findAllElements('item').take(650)) {
    String field(String key) => item.getElement(key)?.innerText.trim() ?? '';
    final uri = Uri.tryParse(field('link'));
    if (uri == null ||
        uri.scheme != 'https' ||
        uri.hasPort ||
        uri.userInfo.isNotEmpty ||
        uri.path.length < 2) {
      continue;
    }
    final hosts = source == '9to5Toys' ? {'9to5toys.com'} : merchants;
    if (!hosts.any((host) => uri.host == host || uri.host.endsWith('.$host'))) {
      continue;
    }
    final stamp = publication(field('pubDate'));
    if (stamp == null ||
        stamp.isAfter(now.add(const Duration(minutes: 10))) ||
        now.difference(stamp) > const Duration(hours: 72)) {
      continue;
    }
    final title = html.parseFragment(field('title')).text?.trim() ?? '';
    if (title.isEmpty ||
        RegExp(r'\bexpired\b', caseSensitive: false).hasMatch(title)) {
      continue;
    }
    final link = uri.removeFragment().toString();
    offers.add({
      'news_id': link,
      'url': link,
      'title': title,
      'source': source,
      'first_seen': stamp.toIso8601String(),
      'image': feedPhoto(item, source),
    });
  }
  return offers;
}

Future<List<RowData>> fetchOffers() async {
  final results = await Future.wait(
    dealFeeds.entries.map((e) => downloadFeed(e.key, e.value, parseDeals)),
  );
  final rows = results.expand((l) => l).toList()
    ..sort((a, b) => b['first_seen'].compareTo(a['first_seen']));
  final urls = <String>{}, titles = <String>{};
  return rows
      .where(
        (r) =>
            urls.add(r['url']) &&
            titles.add(r['title'].toString().toLowerCase()),
      )
      .toList();
}

Set<String> tokens(String text) => RegExp(
  '[a-z0-9]+',
).allMatches(text.toLowerCase()).map((m) => m[0]!).toSet();

// Every word within a keyword must match. Separate keywords are alternatives.
List<String> matches(String title, Iterable<String> keywords) {
  final words = tokens(title);
  return keywords.where((keyword) {
    final terms = tokens(keyword);
    return terms.isNotEmpty &&
        terms.every(
          (term) =>
              words.contains(term) ||
              words.contains('${term}s') ||
              (term.length > 3 &&
                  term.endsWith('s') &&
                  words.contains(term.substring(0, term.length - 1))),
        );
  }).toList();
}

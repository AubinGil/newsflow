import 'package:html/parser.dart' as html;

import 'package:xml/xml.dart';

const photoHosts = {
  'The Guardian AI': {'i.guim.co.uk'},
  'TechCrunch AI': {'techcrunch.com'},
  'Space.com': {'cdn.mos.cms.futurecdn.net'},
  'PC Gamer': {'cdn.mos.cms.futurecdn.net'},
  'The Guardian Games': {'i.guim.co.uk'},
  'Pitchfork': {'media.pitchfork.com'},
  'The Guardian Music': {'i.guim.co.uk'},
  'TechBargains': {'www.techbargains.com'},
  '9to5Toys': {'9to5toys.com'},
  'BBC News': {'ichef.bbci.co.uk'},
  'NPR': {'npr.brightspotcdn.com'},
  'The Guardian': {'i.guim.co.uk'},
  'Ars Technica': {'cdn.arstechnica.net'},
  'NASA': {'www.nasa.gov', 'assets.science.nasa.gov', 'images-assets.nasa.gov'},
  'The Hacker News': {'blogger.googleusercontent.com'},
  'Krebs on Security': {'krebsonsecurity.com'},
  // The WordPress image proxy, limited to SpaceNews paths in allowedPhoto.
  'SpaceNews': {'i0.wp.com'},
};

bool allowedPhoto(String source, Uri uri) =>
    uri.scheme == 'https' &&
    (photoHosts[source]?.contains(uri.host) ?? false) &&
    (uri.host != 'i0.wp.com' || uri.path.startsWith('/spacenews.com/')) &&
    !uri.hasPort &&
    uri.userInfo.isEmpty &&
    !RegExp(
      r'pixel|tracking|spacer\.gif',
      caseSensitive: false,
    ).hasMatch(uri.path);

String? feedPhoto(XmlElement item, String source) {
  if (!photoHosts.containsKey(source)) return null;
  String? best;
  int largest = 0;
  void consider(String? url, String? width) {
    final uri = Uri.tryParse(url ?? '');
    if (uri == null || !allowedPhoto(source, uri)) return;
    final pixels = int.tryParse(width ?? '') ?? 600;
    if (pixels < 120 || pixels <= largest) return;
    best = uri.toString();
    largest = pixels;
  }

  for (final tag in item.descendantElements) {
    if ([
      'media:content',
      'media:thumbnail',
      'enclosure',
    ].contains(tag.name.qualified)) {
      final type = tag.getAttribute('type');
      if (type != null && !type.startsWith('image/')) continue;
      consider(tag.getAttribute('url'), tag.getAttribute('width'));
    }
  }
  if (best == null) {
    for (final tag in item.childElements.where(
      (e) => ['encoded', 'description'].contains(e.name.local),
    )) {
      for (final img
          in html.parseFragment(tag.innerText).querySelectorAll('img')) {
        consider(img.attributes['src'], img.attributes['width']);
        if (best != null) break;
      }
    }
  }
  return best
      ?.replaceFirst(
        'ichef.bbci.co.uk/ace/standard/240/',
        'ichef.bbci.co.uk/ace/standard/976/',
      )
      // NPR links full camera resolution, which can exceed the download limit.
      .replaceFirstMapped(
        RegExp(r'(?<=npr\.brightspotcdn\.com/.*/resize/)(\d+)x(\d+)(?=!/)'),
        (m) {
          final width = int.parse(m[1]!), height = int.parse(m[2]!);
          if (width <= 1400) return m[0]!;
          return '1400x${(height * 1400 / width).round()}';
        },
      );
}

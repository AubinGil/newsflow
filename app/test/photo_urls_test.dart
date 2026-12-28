import 'package:flutter_test/flutter_test.dart';
import 'package:newsflow/photo_urls.dart';
import 'package:xml/xml.dart';

void main() {
  String? photo(String source, String url) => feedPhoto(
    XmlDocument.parse(
      '<item><description><![CDATA[<img src="$url" width="900">]]>'
      '</description></item>',
    ).rootElement,
    source,
  );

  test('SpaceNews photos come only from its own proxy path', () {
    const good = 'https://i0.wp.com/spacenews.com/wp-content/a.jpg?ssl=1';
    expect(photo('SpaceNews', good), good);
    expect(photo('SpaceNews', 'https://i0.wp.com/example.com/a.jpg'), isNull);
    expect(photo('NASA', good), isNull);
  });

  test('NASA photos can come from its image servers', () {
    for (final host in [
      'www.nasa.gov',
      'assets.science.nasa.gov',
      'images-assets.nasa.gov',
    ]) {
      expect(photo('NASA', 'https://$host/a.jpg'), 'https://$host/a.jpg');
    }
    expect(photo('NASA', 'https://nasa.gov.example.com/a.jpg'), isNull);
  });

  test('Large NPR photos are requested at a display size', () {
    String url(String size) =>
        'https://npr.brightspotcdn.com/dims3/default/crop/7865x5243+0+0'
        '/resize/$size!/quality/85/?url=https%3A%2F%2Fnpr.org%2Fa.jpg';
    expect(photo('NPR', url('7865x5243')), url('1400x933'));
    expect(photo('NPR', url('1200x800')), url('1200x800'));
  });
}

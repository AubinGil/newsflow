import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart' hide matches;
import 'package:newsflow/deals.dart';
import 'package:newsflow/edition.dart';
import 'package:newsflow/offers.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  test('multi-word matches, plural forms and unrelated products', () {
    expect(
      matches('Gaming laptops with RTX 5070', [
        'gaming laptop',
        'RTX',
        'mouse',
      ]),
      ['gaming laptop', 'RTX'],
    );
    expect(matches('Pineapple juice', ['Apple']), isEmpty);
  });
  test('Filter stale and off-domain offers', () {
    final xml =
        '<rss><channel>${['www.amazon.com', 'www.amazon.com.example.com'].map((host) => '<item><title>Gaming monitor</title><link>https://$host/example</link><pubDate>Fri, 18 Dec 2026 14:30:00 GMT</pubDate></item>').join()}</channel></rss>';
    expect(
      parseDeals('TechBargains', xml, DateTime.utc(2026, 12, 18, 15)),
      hasLength(1),
    );
    expect(
      parseDeals('TechBargains', xml, DateTime.utc(2026, 12, 22)),
      isEmpty,
    );
  });
  for (final w in [320, 1200]) {
    testWidgets('Save and filter keywords at $w', (t) async {
      SharedPreferences.setMockInitialValues({});
      final prefs = await SharedPreferences.getInstance();
      t.view.physicalSize = Size(w.toDouble(), 840);
      t.view.devicePixelRatio = 1;
      addTearDown(t.view.resetPhysicalSize);
      addTearDown(t.view.resetDevicePixelRatio);
      final deals = [
        for (final title in ['Mouse', 'Gaming laptop', 'Laptop stand'])
          Story(0, {
            'news_id': title,
            'title': title,
            'source': 'TechBargains',
            'url': 'https://www.amazon.com/example',
            'first_seen': DateTime.now().toIso8601String(),
          }),
      ];
      await t.pumpWidget(
        MaterialApp(
          home: Scaffold(body: Deals(prefs, load: () async => deals)),
        ),
      );
      await t.pumpAndSettle();
      await t.enterText(find.byType(TextField), 'gaming laptop');
      await t.tap(find.text('Add'));
      await t.pumpAndSettle();
      expect(find.text('1 matching deal'), findsOneWidget);
      expect(find.text('Mouse'), findsNothing);
      await prefs.reload();
      expect(prefs.getStringList('deal-keywords'), ['gaming laptop']);
      await t.tap(find.byType(InputChip).first, warnIfMissed: false);
      await t.pumpWidget(const SizedBox());
    });
  }
}

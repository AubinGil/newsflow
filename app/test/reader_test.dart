import 'dart:io';
import 'dart:ui' as ui;
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:newsflow/main.dart';
import 'package:newsflow/edition.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  for (final width in [1200, 390, 320]) {
    testWidgets('Read, compare, save and search at $width', (tester) async {
      SharedPreferences.setMockInitialValues({});
      final data = await tester.runAsync(Edition.load);
      expect(data, isNotNull);
      tester.view.devicePixelRatio = 1;
      tester.view.physicalSize = Size(width.toDouble(), 840);
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      final key = GlobalKey();
      await tester.pumpWidget(
        RepaintBoundary(
          key: key,
          child: MaterialApp(home: Reader(data!, () {})),
        ),
      );
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
      if (const bool.fromEnvironment('PREVIEW')) {
        await tester.runAsync(() async {
          final boundary =
              key.currentContext!.findRenderObject() as RenderRepaintBoundary;
          final image = await boundary.toImage();
          final png = await image.toByteData(format: ui.ImageByteFormat.png);
          File(
            'build/preview-$width.png',
          ).writeAsBytesSync(png!.buffer.asUint8List());
        });
      }
      expect(find.text('4'), findsNothing);
      await tester.tap(find.text('3').first);
      await tester.pumpAndSettle();
      expect(find.text(data.top[2 * pageSize].title), findsOneWidget);
      expect(
        tester
            .widget<IconButton>(
              find.widgetWithIcon(IconButton, Icons.chevron_right).first,
            )
            .onPressed,
        isNull,
      );
      await tester.tap(find.text('1').first);
      await tester.pumpAndSettle();
      await tester.tap(find.byTooltip('Next page').first);
      await tester.pumpAndSettle();
      expect(find.text(data.top[pageSize].title), findsOneWidget);
      expect(find.text(data.top.first.title), findsNothing);
      await tester.tap(find.byTooltip('Previous page').first);
      await tester.pumpAndSettle();
      expect(find.text(data.top.first.title), findsOneWidget);
      await tester.tap(find.textContaining('Compare ').first);
      await tester.pumpAndSettle();
      expect(find.text('Compare coverage'), findsOneWidget);
      Navigator.pop(tester.element(find.text('Compare coverage')));
      await tester.pumpAndSettle();
      await tester.tap(find.byTooltip('Save story').first);
      await tester.pumpAndSettle();
      await tester.tap(find.text('Saved').first);
      await tester.pumpAndSettle();
      expect(find.text(data.top.first.title), findsOneWidget);
      if (width < 860) await tester.tap(find.byTooltip('Search'));
      await tester.pumpAndSettle();
      await tester.enterText(find.byType(TextField), 'zzzzzzz');
      await tester.pumpAndSettle();
      expect(find.text('No stories match this search.'), findsOneWidget);
      await tester.enterText(find.byType(TextField), 'music');
      await tester.pumpAndSettle();
      await tester.tap(find.text('Follow Music'));
      await tester.pumpAndSettle();
      expect(data.interests, contains('Music'));
      await tester.tap(find.text('Following Music'));
      await tester.pumpAndSettle();
      await tester.enterText(find.byType(TextField), 'Afrobeats');
      await tester.pumpAndSettle();
      await tester.tap(find.text('Follow Afrobeats'));
      await tester.pumpAndSettle();
      expect(data.prefs.getStringList('interests'), ['Afrobeats']);
      await tester.tap(find.text('Following Afrobeats'));
      await tester.pumpAndSettle();
      await tester.tap(find.byTooltip('Close search'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('For you').first);
      await tester.pumpAndSettle();
      expect(find.textContaining('Open a story'), findsOneWidget);
      await tester.tap(find.text('Choose topics'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Cybersecurity'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Apply'));
      await tester.pumpAndSettle();
      expect(data.prefs.getStringList('interests'), ['Cybersecurity']);
      expect(find.text('Edit topics'), findsOneWidget);
    });
  }
  test('Recommendations omit opened events', () async {
    SharedPreferences.setMockInitialValues({});
    final data = await Edition.load();
    await data.read(data.top.first);
    final ranked = await data.recommend();
    expect(ranked, isNotEmpty);
    expect(ranked.map((s) => s.group), isNot(contains(data.top.first.group)));
  });
}

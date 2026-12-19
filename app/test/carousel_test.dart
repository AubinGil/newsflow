import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:newsflow/carousel.dart';
import 'package:newsflow/edition.dart';

Story story(int i, {bool photo = false}) => Story(i, {
  'news_id': 'n$i',
  'title': 'Story $i',
  'source': 'Wire',
  'url': 'https://example.com/$i',
  'first_seen': '2026-12-18T12:00:00Z',
  'image': photo ? 'https://example.com/$i.jpg' : null,
});

Widget host({bool autoplay = true, ValueChanged<bool>? onAutoplay}) =>
    MaterialApp(
      home: Scaffold(
        body: Carousel(
          count: 5,
          autoplay: autoplay,
          onAutoplay: onAutoplay,
          builder: (context, i) => Center(child: Text('Slide ${i + 1}')),
        ),
      ),
    );

void main() {
  test('The leader opens the slideshow and photographed stories follow', () {
    final page = [
      story(0),
      story(1),
      story(2, photo: true),
      story(3),
      story(4, photo: true),
      story(5, photo: true),
      story(6, photo: true),
      story(7, photo: true),
    ];
    expect(pickSlides(page).map((s) => s.index), [0, 2, 4, 5, 6]);
    expect(pickSlides(page.take(4).toList()).map((s) => s.index), [0, 2, 1, 3]);
    expect(pickSlides([story(0)]).map((s) => s.index), [0]);
  });

  testWidgets('Arrows and dots move between five slides and wrap around', (
    tester,
  ) async {
    await tester.pumpWidget(host(autoplay: false));
    expect(find.text('Slide 1'), findsOneWidget);
    await tester.tap(find.byTooltip('Previous story'));
    await tester.pumpAndSettle();
    expect(find.text('Slide 5'), findsOneWidget);
    await tester.tap(find.byTooltip('Next story'));
    await tester.pumpAndSettle();
    expect(find.text('Slide 1'), findsOneWidget);
    await tester.tap(find.bySemanticsLabel('Show story 4 of 5'));
    await tester.pumpAndSettle();
    expect(find.text('Slide 4'), findsOneWidget);
    expect(find.text('Slide 1'), findsNothing);
  });

  testWidgets('Advances by itself until paused', (tester) async {
    final changes = <bool>[];
    await tester.pumpWidget(host(onAutoplay: changes.add));
    await tester.pump(const Duration(seconds: 7));
    await tester.pumpAndSettle();
    expect(find.text('Slide 2'), findsOneWidget);
    await tester.tap(find.byTooltip('Pause slideshow'));
    await tester.pump();
    await tester.pump(const Duration(seconds: 30));
    await tester.pumpAndSettle();
    expect(find.text('Slide 2'), findsOneWidget);
    expect(changes, [false]);
    await tester.tap(find.byTooltip('Play slideshow'));
    await tester.pump();
    await tester.pump(const Duration(seconds: 7));
    await tester.pumpAndSettle();
    expect(find.text('Slide 3'), findsOneWidget);
    expect(changes, [false, true]);
  });

  testWidgets('Stays put when the system asks for reduced motion', (
    tester,
  ) async {
    await tester.pumpWidget(
      MediaQuery(
        data: const MediaQueryData(disableAnimations: true),
        child: host(),
      ),
    );
    await tester.pump(const Duration(seconds: 30));
    await tester.pumpAndSettle();
    expect(find.text('Slide 1'), findsOneWidget);
    expect(find.byTooltip('Pause slideshow'), findsNothing);
    await tester.tap(find.byTooltip('Next story'));
    await tester.pump();
    expect(find.text('Slide 2'), findsOneWidget);
  });
}

import 'dart:async';
import 'dart:ui' show PointerDeviceKind;
import 'package:flutter/material.dart';
import 'edition.dart';

/// Chooses the stories for the slideshow from one page of ranked stories.
/// The page's leading story always opens it. The other slides prefer stories
/// that carry a photo, in ranked order.
List<Story> pickSlides(List<Story> page, {int count = 5}) {
  if (page.length < 2) return [...page];
  final rest = page.skip(1);
  return [
    page.first,
    ...rest.where((s) => s.image != null),
    ...rest.where((s) => s.image == null),
  ].take(count).toList();
}

/// A looping slideshow with arrows, position dots and a pause control.
class Carousel extends StatefulWidget {
  final int count;
  final IndexedWidgetBuilder builder;
  final String label;
  final double aspectRatio;
  final double maxHeight;
  final bool arrows;
  final bool autoplay;
  final ValueChanged<bool>? onAutoplay;
  final Duration interval;
  const Carousel({
    super.key,
    required this.count,
    required this.builder,
    this.label = 'Featured stories',
    this.aspectRatio = 1.94,
    this.maxHeight = 460,
    this.arrows = true,
    this.autoplay = true,
    this.onAutoplay,
    this.interval = const Duration(seconds: 7),
  });
  @override
  State<Carousel> createState() => _CarouselState();
}

class _CarouselState extends State<Carousel> {
  // Starting far from zero lets the previous arrow wrap around as well.
  late final controller = PageController(initialPage: widget.count * 1000);
  late bool playing = widget.autoplay;
  int index = 0;
  bool hovering = false;
  bool reduced = false;
  ModalRoute<Object?>? route;
  Timer? timer;

  @override
  void initState() {
    super.initState();
    arm();
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    reduced = MediaQuery.disableAnimationsOf(context);
    route = ModalRoute.of(context);
  }

  @override
  void dispose() {
    timer?.cancel();
    controller.dispose();
    super.dispose();
  }

  // Restarting the timer keeps a slide the reader just chose on screen for a
  // full interval.
  void arm() {
    timer?.cancel();
    timer = !playing
        ? null
        : Timer.periodic(widget.interval, (_) {
            // Hold still under the pointer, behind a sheet or dialog, and
            // when the system asks for reduced motion.
            if (hovering || reduced || !(route?.isCurrent ?? true)) return;
            step(1, restart: false);
          });
  }

  void step(int delta, {bool restart = true}) {
    if (delta == 0 || !controller.hasClients) return;
    if (restart) arm();
    final target = controller.page!.round() + delta;
    if (reduced) {
      controller.jumpToPage(target);
    } else {
      controller.animateToPage(
        target,
        duration: const Duration(milliseconds: 450),
        curve: Curves.easeInOut,
      );
    }
  }

  Widget arrow(int delta) => Align(
    alignment: delta < 0 ? Alignment.centerLeft : Alignment.centerRight,
    child: Padding(
      padding: const EdgeInsets.symmetric(horizontal: 10),
      child: IconButton(
        tooltip: delta < 0 ? 'Previous story' : 'Next story',
        onPressed: () => step(delta),
        style: IconButton.styleFrom(
          backgroundColor: Colors.black45,
          foregroundColor: Colors.white,
        ),
        icon: Icon(delta < 0 ? Icons.arrow_back : Icons.arrow_forward),
      ),
    ),
  );

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Semantics(
      container: true,
      label: widget.label,
      child: LayoutBuilder(
        builder: (context, box) => Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            MouseRegion(
              onEnter: (_) => hovering = true,
              onExit: (_) => hovering = false,
              child: SizedBox(
                height: (box.maxWidth / widget.aspectRatio).clamp(
                  0.0,
                  widget.maxHeight,
                ),
                child: Stack(
                  fit: StackFit.expand,
                  children: [
                    ClipRRect(
                      borderRadius: BorderRadius.circular(15),
                      child: NotificationListener<ScrollStartNotification>(
                        onNotification: (note) {
                          if (note.dragDetails != null) arm();
                          return false;
                        },
                        child: ScrollConfiguration(
                          // Desktop readers can drag the slides with a mouse.
                          behavior: ScrollConfiguration.of(context).copyWith(
                            scrollbars: false,
                            dragDevices: PointerDeviceKind.values.toSet(),
                          ),
                          child: PageView.builder(
                            controller: controller,
                            onPageChanged: (i) =>
                                setState(() => index = i % widget.count),
                            itemBuilder: (context, i) =>
                                widget.builder(context, i % widget.count),
                          ),
                        ),
                      ),
                    ),
                    if (widget.arrows) ...[arrow(-1), arrow(1)],
                  ],
                ),
              ),
            ),
            const SizedBox(height: 6),
            Row(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                for (int i = 0; i < widget.count; i++)
                  Semantics(
                    selected: i == index,
                    label: 'Show story ${i + 1} of ${widget.count}',
                    child: InkWell(
                      customBorder: const CircleBorder(),
                      onTap: () => step(i - index),
                      child: SizedBox.square(
                        dimension: 28,
                        child: Center(
                          child: AnimatedContainer(
                            duration: const Duration(milliseconds: 200),
                            width: i == index ? 20 : 8,
                            height: 8,
                            decoration: BoxDecoration(
                              color: i == index
                                  ? colors.primary
                                  : colors.outline,
                              borderRadius: BorderRadius.circular(4),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                if (!reduced)
                  IconButton(
                    tooltip: playing ? 'Pause slideshow' : 'Play slideshow',
                    visualDensity: VisualDensity.compact,
                    iconSize: 20,
                    onPressed: () {
                      setState(() => playing = !playing);
                      arm();
                      widget.onAutoplay?.call(playing);
                    },
                    icon: Icon(playing ? Icons.pause : Icons.play_arrow),
                  ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

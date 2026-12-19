import 'dart:io';
import 'package:flutter/material.dart';
import 'edition.dart';
import 'photos.dart';

class Picture extends StatefulWidget {
  final Story story;

  /// Shown instead of the plain icon tile when the story has no usable photo.
  final Widget? fallback;
  const Picture(this.story, {super.key, this.fallback});
  @override
  State<Picture> createState() => _PictureState();
}

class _PictureState extends State<Picture> {
  late Future<File?> file;
  void resolve() {
    final s = widget.story;
    file = s.image == null ? Future.value() : Photos.load(s.source, s.image!);
  }

  @override
  void initState() {
    super.initState();
    resolve();
  }

  @override
  void didUpdateWidget(Picture oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.story.image != widget.story.image) resolve();
  }

  @override
  Widget build(BuildContext context) {
    final s = widget.story;
    final placeholder =
        RegExp(
          r'hormuz|tanker|shipping',
          caseSensitive: false,
        ).hasMatch(s.title)
        ? Image.asset('assets/strait.png', fit: BoxFit.cover)
        : widget.fallback ??
              ColoredBox(
                color: Theme.of(context).colorScheme.surfaceContainerHighest,
                child: Center(
                  child: Icon(
                    s.source == 'NASA'
                        ? Icons.rocket_launch_outlined
                        : Icons.public,
                    size: 40,
                    color: Theme.of(context).colorScheme.primary,
                  ),
                ),
              );
    return LayoutBuilder(
      builder: (context, box) {
        final pixels = (box.maxWidth * MediaQuery.devicePixelRatioOf(context))
            .ceil()
            .clamp(180, 1400);
        return FutureBuilder<File?>(
          future: file,
          builder: (context, snap) {
            if (snap.connectionState != ConnectionState.done ||
                snap.data == null) {
              return placeholder;
            }
            return Image.file(
              snap.data!,
              fit: BoxFit.cover,
              cacheWidth: pixels,
              excludeFromSemantics: true,
              errorBuilder: (_, _, _) => placeholder,
            );
          },
        );
      },
    );
  }
}

import 'dart:convert';
import 'dart:io';
import 'package:crypto/crypto.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:newsflow/photos.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  test(
    'Concurrent readers receive a cached photo and the next request completes',
    () async {
      final temp = await Directory.systemTemp.createTemp(
        'newsflow-photo-test-',
      );
      const channel = MethodChannel('plugins.flutter.io/path_provider');
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      messenger.setMockMethodCallHandler(channel, (call) async => temp.path);
      addTearDown(() async {
        messenger.setMockMethodCallHandler(channel, null);
        await temp.delete(recursive: true);
      });
      const url = 'https://i.guim.co.uk/example.jpg';
      final name = sha256.convert(utf8.encode(url));
      final image = File('${temp.path}/newsflow-photos/$name.photo');
      await image.create(recursive: true);
      await File('assets/logo.png').copy(image.path);
      final first = Photos.load('The Guardian', url);
      final second = Photos.load('The Guardian', url);
      expect(identical(first, second), isTrue);
      expect(
        (await first.timeout(const Duration(seconds: 3)))?.path,
        image.path,
      );
      final again = Photos.load('The Guardian', url);
      expect(identical(first, again), isFalse);
      expect(
        (await again.timeout(const Duration(seconds: 3)))?.path,
        image.path,
      );
    },
  );
}

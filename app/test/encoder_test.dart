import 'package:flutter_test/flutter_test.dart';
import 'package:newsflow/encoder.dart';
import 'package:newsflow/ranker.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  if (const bool.fromEnvironment('CHECK_ENCODER')) {
    test('Bundled Gemma tokenizer and ONNX session', () async {
      final encoder = await TextEncoder.load();
      addTearDown(encoder.dispose);
      expect(encoder.tokenizer.encode('task: search result | query: rocket'), [
        2,
        8071,
        236787,
        3927,
        1354,
        1109,
        7609,
        236787,
        35305,
        1,
      ]);
      final q = encoder.encode('task: search result | query: rocket');
      final a = encoder.encode(
        'title: SpaceX launches a satellite into orbit | text: Falcon 9',
      );
      final b = encoder.encode('title: World Cup football | text: Finals');
      expect(dot(q, a, 0, 0, 256), greaterThan(dot(q, b, 0, 0, 256)));
    });
  }
}

import 'dart:io';
import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter_test/flutter_test.dart';
import 'package:newsflow/ranker.dart';

void main() {
  test('Dart SASRec agrees with PyTorch on all article scores', () {
    final refs =
        jsonDecode(File('test/reference.json').readAsStringSync()) as Map;
    final ranker = Ranker(
      Float32List.sublistView(File('assets/reader.bin').readAsBytesSync()),
      refs.values.first.length,
    );
    for (final entry in refs.entries) {
      final scores = ranker.scores(
        List.generate(int.parse(entry.key), (i) => i),
      );
      for (int i = 0; i < scores.length; i++) {
        expect(scores[i], closeTo(entry.value[i], 0.001));
      }
    }
  });
}

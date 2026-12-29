import 'dart:convert';
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';
import 'package:crypto/crypto.dart';
import 'package:flutter/services.dart';
import 'package:onnxruntime_v2/onnxruntime_v2.dart';

// Integer pairs avoid retaining half a million strings in the tokenizer.
class GemmaTokenizer {
  final Map<String, int> chars;
  final merges = <int, int>{};
  GemmaTokenizer(String alphabet, ByteData data)
    : chars = (jsonDecode(alphabet) as Map).cast<String, int>() {
    final words = Uint32List.view(
      data.buffer,
      data.offsetInBytes,
      data.lengthInBytes ~/ 4,
    );
    for (var i = 0; i < words.length; i += 3) {
      merges[(words[i] << 20) | words[i + 1]] = (i << 20) | words[i + 2];
    }
  }
  Int64List encode(String input) {
    final ids = <int>[];
    for (final rune in input.replaceAll(' ', '▁').runes.take(600)) {
      final char = String.fromCharCode(rune);
      final id = chars[char];
      if (id != null) {
        ids.add(id);
      } else {
        for (final byte in utf8.encode(char)) {
          final hex = byte.toRadixString(16).toUpperCase().padLeft(2, '0');
          ids.add(chars['<0x$hex>'] ?? 3);
        }
      }
    }
    final ranks = List<int>.filled(ids.length, -1, growable: true);
    void update(int i) {
      if (i >= 0 && i + 1 < ids.length) {
        ranks[i] = merges[(ids[i] << 20) | ids[i + 1]] ?? -1;
      }
    }

    for (var i = 0; i < ids.length; i++) {
      update(i);
    }
    while (ids.length > 1) {
      var best = -1;
      for (var i = 0; i < ids.length - 1; i++) {
        if (ranks[i] >= 0 && (best < 0 || ranks[i] < ranks[best])) best = i;
      }
      if (best < 0) break;
      ids[best] = ranks[best] & 0xfffff;
      ids.removeAt(best + 1);
      ranks.removeAt(best + 1);
      update(best - 1);
      update(best);
    }
    return Int64List.fromList([2, ...ids.take(78), 1]);
  }
}

// iOS keeps assets as plain files beside the executable. Opening the model there
// avoids several 262 MB copies at launch, when the system may stop the app.
File? bundledModel() {
  if (!Platform.isIOS) return null;
  final app = File(Platform.resolvedExecutable).parent.path;
  final file = File(
    '$app/Frameworks/App.framework/flutter_assets/encoder/text.onnx',
  );
  return file.existsSync() ? file : null;
}

class TextEncoder {
  final GemmaTokenizer tokenizer;
  final OrtSession session;
  final options = OrtRunOptions();
  TextEncoder(this.tokenizer, this.session);
  static Future<Map<String, TransferableTypedData>> assets() async {
    final result = <String, TransferableTypedData>{};
    for (final name in [
      'encoder/chars.json',
      'encoder/bpe.bin',
      if (bundledModel() == null) 'encoder/text.onnx',
    ]) {
      result[name] = TransferableTypedData.fromList([
        await rootBundle.load(name),
      ]);
    }
    return result;
  }

  static Future<TextEncoder> load([
    Map<String, TransferableTypedData>? files,
  ]) async {
    final data = files ?? await assets();
    ByteData asset(String name) =>
        data.remove(name)!.materialize().asByteData();

    final tokenizer = GemmaTokenizer(
      utf8.decode(Uint8List.sublistView(asset('encoder/chars.json'))),
      asset('encoder/bpe.bin'),
    );
    OrtEnv.instance.init();
    final opts = OrtSessionOptions()..setIntraOpNumThreads(3);
    try {
      final file = bundledModel();
      if (file != null) {
        return TextEncoder(tokenizer, OrtSession.fromFile(file, opts));
      }
      final bytes = asset('encoder/text.onnx');
      return TextEncoder(
        tokenizer,
        OrtSession.fromBuffer(Uint8List.sublistView(bytes), opts),
      );
    } finally {
      opts.release();
    }
  }

  Float32List encode(String text) {
    final ids = tokenizer.encode(text);
    final input = OrtValueTensor.createTensorWithDataList(ids, [1, ids.length]);
    OrtValue? output;
    try {
      output = session.run(options, {'tokens': input}).single!;
      final result = Float32List.fromList(
        ((output.value as List).single as List).cast<double>(),
      );
      if (result.length != 256 || result.any((x) => !x.isFinite)) {
        throw StateError('Invalid embedding');
      }
      return result;
    } finally {
      input.release();
      output?.release();
    }
  }

  void dispose() {
    options.release();
    session.release();
    OrtEnv.instance.release();
  }
}

typedef Documents = Map<String, String>;
typedef Vectors = Map<String, Float32List>;

// One persistent worker. Each document yields to pending searches and refreshes.
Future<void> encoderWorker(
  (Map<String, TransferableTypedData>, SendPort, String) args,
) async {
  final (files, reply, path) = args;
  final encoder = await TextEncoder.load(files);
  final port = ReceivePort();
  reply.send(port.sendPort);
  final cache = File(path);
  final vectors = <String, Float32List>{};
  try {
    final bytes = await cache.readAsBytes();
    for (int i = 0; i + 1056 <= bytes.length; i += 1056) {
      final v = Float32List.view(
        bytes.buffer,
        bytes.offsetInBytes + i + 32,
        256,
      );
      if (v.every((x) => x.isFinite)) {
        vectors[base64Encode(bytes.sublist(i, i + 32))] = v;
      }
    }
  } on FileSystemException {
    /* First launch or unreadable cache. */
  }
  int generation = 0;
  Future<void> index(int version, Documents docs) async {
    final hashes = {
      for (final e in docs.entries)
        e.key: base64Encode(sha256.convert(utf8.encode(e.value)).bytes),
    };
    final active = hashes.values.toSet();
    final before = vectors.length;
    vectors.removeWhere((k, v) => !active.contains(k));
    var changed = before != vectors.length;
    final ready = <String, Float32List>{};
    for (final e in hashes.entries) {
      final v = vectors[e.value];
      if (v != null) ready[e.key] = v;
    }
    reply.send((version, ready));
    var batch = <String, Float32List>{};
    for (final e in hashes.entries) {
      if (version != generation) return;
      if (ready.containsKey(e.key)) continue;
      changed = true;
      batch[e.key] = vectors[e.value] ??= encoder.encode(docs[e.key]!);
      if (batch.length >= 20) {
        reply.send((version, batch));
        batch = <String, Float32List>{};
      }
      await Future<void>.delayed(Duration.zero);
    }
    if (version != generation) return;
    reply.send((version, batch));
    if (!changed) return;
    final buffer = BytesBuilder(copy: false);
    for (final e in vectors.entries) {
      buffer.add(base64Decode(e.key));
      buffer.add(Uint8List.sublistView(e.value));
    }
    try {
      final tmp = File('$path.tmp')
        ..writeAsBytesSync(buffer.takeBytes(), flush: true);
      tmp.renameSync(path);
    } on FileSystemException {
      /* Keep the in-memory index available. */
    }
  }

  await for (final message in port) {
    if (message == null) {
      generation++;
      break;
    }
    if (message is String) {
      reply.send((
        message,
        encoder.encode('task: search result | query: $message'),
      ));
    } else {
      final (version, docs) = message as (int, Documents);
      generation = version;
      index(version, docs);
    }
  }
  port.close();
  encoder.dispose();
}

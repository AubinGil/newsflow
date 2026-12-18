import 'dart:math';
import 'dart:typed_data';

typedef Vector = Float32List;
const width = 128;

double dot(Vector a, Vector b, int startA, int startB, int size) {
  double sum = 0;
  for (int i = 0; i < size; i++) {
    sum += a[startA + i] * b[startB + i];
  }
  return sum;
}

// Read tensors in export_reader.py order without copying their storage.
class _Weights {
  final Vector data;
  int offset = 0;
  _Weights(this.data);
  Vector take(int n) {
    final result = Vector.sublistView(data, offset, offset + n);
    offset += n;
    return result;
  }
}

class _Linear {
  final Vector weights, bias;
  _Linear(_Weights w, int input, int output)
    : weights = w.take(input * output),
      bias = w.take(output);
  Vector call(Vector x) {
    final y = Vector(bias.length);
    for (int i = 0; i < y.length; i++) {
      y[i] = bias[i] + dot(weights, x, i * x.length, 0, x.length);
    }
    return y;
  }
}

class _Norm {
  final Vector scale, bias;
  _Norm(_Weights w) : scale = w.take(width), bias = w.take(width);
  Vector call(Vector x) {
    final mean = x.reduce((a, b) => a + b) / width;
    double variance = 0;
    for (final v in x) {
      variance += (v - mean) * (v - mean);
    }
    final inv = 1 / sqrt(variance / width + 1e-5);
    final y = Vector(width);
    for (int i = 0; i < width; i++) {
      y[i] = (x[i] - mean) * inv * scale[i] + bias[i];
    }
    return y;
  }
}

class _Block {
  final _Linear qkv, out, expand, reduce;
  final _Norm first, second;
  _Block(_Weights w)
    : qkv = _Linear(w, width, width * 3),
      out = _Linear(w, width, width),
      expand = _Linear(w, width, width * 4),
      reduce = _Linear(w, width * 4, width),
      first = _Norm(w),
      second = _Norm(w);

  void apply(List<Vector> sequence) {
    final projections = [for (final x in sequence) qkv(first(x))];
    for (int t = 0; t < sequence.length; t++) {
      final context = Vector(width);
      // Four independent heads. Only earlier articles and the current one are visible.
      for (int h = 0; h < width; h += 32) {
        final scores = [
          for (int j = 0; j <= t; j++)
            dot(projections[t], projections[j], h, width + h, 32) / sqrt(32),
        ];
        final largest = scores.reduce(max);
        double total = 0;
        for (int j = 0; j <= t; j++) {
          total += scores[j] = exp(scores[j] - largest);
        }
        for (int j = 0; j <= t; j++) {
          final p = scores[j] / total;
          for (int k = h; k < h + 32; k++) {
            context[k] += p * projections[j][2 * width + k];
          }
        }
      }
      final attention = out(context);
      final x = sequence[t];
      for (int i = 0; i < width; i++) {
        x[i] += attention[i];
      }
      final ff = expand(second(x));
      for (int i = 0; i < ff.length; i++) {
        if (ff[i] < 0) ff[i] = 0;
      }
      final y = reduce(ff);
      for (int i = 0; i < width; i++) {
        x[i] += y[i];
      }
    }
  }
}

class Ranker {
  late final Vector articles, positions;
  late final List<_Block> _layers;
  late final _Norm _norm;
  final int count;
  Ranker._replace(Ranker original, Vector vectors, this.count) {
    articles = vectors;
    positions = original.positions;
    _layers = original._layers;
    _norm = original._norm;
  }

  Ranker withArticles(Vector vectors, int size) =>
      Ranker._replace(this, vectors, size);
  Ranker(Vector data, this.count) {
    final w = _Weights(data);
    articles = w.take(count * width);
    positions = w.take(50 * width);
    _layers = [_Block(w), _Block(w)];
    _norm = _Norm(w);
    if (w.offset != data.length) throw FormatException('Mismatched edition');
  }
  List<double> scores(List<int> history) {
    if (history.isEmpty || history.length > 50) {
      throw RangeError('Expected 1–50 articles');
    }
    final sequence = List.generate(history.length, (t) {
      final x = Vector(width);
      for (int i = 0; i < width; i++) {
        x[i] = positions[t * width + i] + articles[history[t] * width + i];
      }
      return x;
    });
    for (final layer in _layers) {
      layer.apply(sequence);
    }
    final user = _norm(sequence.last);
    return [
      for (int i = 0; i < count; i++) dot(user, articles, 0, i * width, width),
    ];
  }
}

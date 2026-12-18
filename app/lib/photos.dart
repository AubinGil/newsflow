import 'package:path_provider/path_provider.dart';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';
import 'package:crypto/crypto.dart';
import 'photo_urls.dart';

class Photos {
  static final _pending = <String, Future<File?>>{};
  static final _http = HttpClient()
    ..maxConnectionsPerHost = 3
    ..connectionTimeout = const Duration(seconds: 6);
  static Future<Directory> _directory() async {
    final root = await getTemporaryDirectory();
    return Directory('${root.path}/newsflow-photos').create(recursive: true);
  }

  static Future<void> prune() async {
    try {
      final dir = await _directory();
      final cutoff = DateTime.now().subtract(const Duration(days: 3));
      await for (final f in dir.list(followLinks: false)) {
        if (f is File &&
            f.path.endsWith('.photo') &&
            (await f.lastModified()).isBefore(cutoff)) {
          await f.delete();
        }
      }
    } on FileSystemException {
      return;
    }
  }

  static Future<File?> load(String source, String url) {
    final uri = Uri.tryParse(url);
    if (uri == null || !allowedPhoto(source, uri)) return Future.value();
    return _pending.putIfAbsent(
      url,
      // Returning the removed Future here would make it wait for itself.
      () => _load(uri).whenComplete(() {
        _pending.remove(url);
      }),
    );
  }

  static Future<File?> _load(Uri uri) async {
    try {
      final dir = await _directory();
      final name = sha256.convert(utf8.encode(uri.toString()));
      final f = File('${dir.path}/$name.photo');
      if (await f.exists()) return f;
      final req = await _http.getUrl(uri);
      req.followRedirects = false;
      final response = await req.close().timeout(const Duration(seconds: 10));
      final bytes = BytesBuilder(copy: false);
      await for (final chunk in response.timeout(const Duration(seconds: 8))) {
        if (response.statusCode != 200 ||
            response.headers.contentType?.primaryType != 'image' ||
            bytes.length + chunk.length > 5000000) {
          return null;
        }
        bytes.add(chunk);
      }
      if (bytes.isEmpty) return null;
      final temp = await File(
        '${f.path}.$pid.tmp',
      ).writeAsBytes(bytes.takeBytes());
      return await temp.rename(f.path);
    } catch (_) {
      return null;
    }
  }
}

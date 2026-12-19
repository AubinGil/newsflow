import 'dart:convert';
import 'dart:isolate';
import 'dart:typed_data';
import 'package:flutter/services.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'ranker.dart';

final topics = <String, RegExp>{
  'Video games': RegExp(
    r'\b(the guardian games|pc gamer|video[ -]?games?|gaming|gamers?|esports|xbox|playstation|ps[45]|nintendo|steam deck|pc games?|game consoles?)\b',
  ),
  'Cybersecurity': RegExp(
    r'\b(cyber\w+|malware|ransomware|phishing|vulnerabilit(?:y|ies)|data breach|hackers?|the hacker news|krebs on security|spyware|zero.day)\b',
  ),
  'Music': RegExp(
    r'\b(music|musicians?|albums?|concerts?|singers?|songs?|rappers?|grammys?|pitchfork|songwriters?|guitarists?|orchestras?)\b',
  ),
  'AI & robotics': RegExp(
    r'\b(ai|artificial intelligence|robots?|robotics|openai|chatgpt|anthropic|machine learning)\b',
  ),
  'Business': RegExp(
    r'\b(business|markets?|investors?|stocks?|econom\w+|trade|bank\w*|inflation|tariffs?)\b',
  ),
  'Space': RegExp(
    r'\b(nasa|spacecraft|space|satellites?|moon|astronauts?|spacex|orbit)\b',
  ),
  'Health': RegExp(
    r'\b(health|cancer|medicine|medical|disease|hospitals?|vaccines?|virus)\b',
  ),
  'Climate': RegExp(
    r'\b(climate|emissions|solar|renewable|warming|wildfires?|flood\w*)\b',
  ),
  'Politics': RegExp(
    r'\b(president|congress|parliament|government|election\w*|politic\w+|senate|minister)\b',
  ),
  'Sports': RegExp(
    r'\b(sports?|football|olympics|soccer|cricket|nba|nfl|tennis|world cup)\b',
  ),
};

bool literalMatch(String name, String text) {
  return name.toLowerCase().split(RegExp(r'\s+')).every((word) {
    if (word.isEmpty) return true;
    return RegExp(
      r'(?:^|[^\p{L}\p{N}])' + RegExp.escape(word) + r'(?![\p{L}\p{N}])',
      unicode: true,
    ).hasMatch(text);
  });
}

class Story {
  late final String text = '$title $source $summary'.toLowerCase();
  bool matchesTopic(String name) {
    final pattern = topics[name];
    if (pattern != null) return pattern.hasMatch(text);
    return literalMatch(name, text);
  }

  final int index;
  final String id, group, title, source, url, summary;
  final DateTime seen;
  final bool hidden;
  final String? image;
  Story(this.index, Map row)
    : image = row['image'],
      hidden = row['hidden'] == true,
      id = row['news_id'],
      group = row['cluster_id'] ?? row['news_id'],
      title = row['title'],
      source = publisher(row['source']),
      url = row['url'],
      summary = row['abstract'] ?? '',
      seen = DateTime.parse(row['first_seen']).toLocal();
  static String publisher(String s) => switch (s) {
    'Just In' => 'ABC News',
    'World news | The Guardian' => 'The Guardian',
    'News (English) - World Health Organization' => 'WHO',
    'Ars Technica - All content' => 'Ars Technica',
    _ => s.split(RegExp(' – | Topics:| [|]')).first,
  };
}

class Edition {
  final List<Story> stories;
  final SharedPreferences prefs;
  final Ranker ranker;
  late final Set<String> interests = (prefs.getStringList('interests') ?? [])
      .where((name) => name.trim().isNotEmpty)
      .map(normalizeTopic)
      .toSet();
  static String normalizeTopic(String query) {
    final name = query.trim().replaceAll(RegExp(r'\s+'), ' ');
    if (RegExp(
      r'^(video[ -]?games?|gaming|games|gamers?)$',
    ).hasMatch(name.toLowerCase())) {
      return 'Video games';
    }
    return name;
  }

  String topicName(String query) {
    final name = normalizeTopic(query);
    for (final option in [...topics.keys, ...interests]) {
      if (option.toLowerCase() == name.toLowerCase()) return option;
    }
    return name;
  }

  List<Story> filter(List<Story> ranked) => interests.isEmpty
      ? ranked
      : ranked.where((s) => interests.any(s.matchesTopic)).toList();
  late final Map<String, Story> byId = {for (final s in stories) s.id: s};
  late final Map<String, List<Story>> groups = {};
  late final List<Story> top;
  late final List<String> saved = prefs.getStringList('saved') ?? [];
  late final List<String> history = (prefs.getStringList('history') ?? [])
      .where(byId.containsKey)
      .toList();
  late final DateTime latest = stories
      .map((s) => s.seen)
      .reduce((a, b) => a.isAfter(b) ? a : b);
  Edition(this.stories, this.prefs, this.ranker) {
    for (final s in stories) {
      (groups[s.group] ??= []).add(s);
    }
    top = groups.values.map((g) => g.first).where((s) => !s.hidden).toList()
      ..sort((a, b) {
        final age =
            latest.difference(a.seen).inHours ~/ 12 -
            latest.difference(b.seen).inHours ~/ 12;
        if (age != 0) return age;
        final n = groups[b.group]!.length.compareTo(groups[a.group]!.length);
        if (n != 0) return n;
        if (groups[a.group]!.length == 1) return b.seen.compareTo(a.seen);
        return a.group.compareTo(b.group);
      });
    // Feature a photographed story from the same half-day when available.
    final hero = top.indexWhere(
      (s) => s.image != null && latest.difference(s.seen).inHours < 12,
    );
    if (hero > 0) top.insert(0, top.removeAt(hero));
  }
  static Future<Edition> load() async {
    final rows =
        jsonDecode(await rootBundle.loadString('assets/edition.json')) as List;
    final data = await rootBundle.load('assets/reader.bin');
    return Edition(
      List.generate(rows.length, (i) => Story(i, rows[i])),
      await SharedPreferences.getInstance(),
      Ranker(Float32List.sublistView(data), rows.length),
    );
  }

  Future<void> read(Story s) async {
    history.remove(s.id);
    history.add(s.id);
    if (history.length > 50) history.removeAt(0);
    await prefs.setStringList('history', history);
  }

  Future<List<Story>> recommend() async {
    if (history.isEmpty) return top;
    final ids = [for (final id in history) byId[id]!.index];
    final model = ranker;
    final scores = await Isolate.run(() => model.scores(ids));
    final seen = {for (final i in ids) stories[i].group};
    final ranked = stories.where((s) => !s.hidden).toList()
      ..sort((a, b) => scores[b.index].compareTo(scores[a.index]));
    return ranked.where((s) => seen.add(s.group)).toList();
  }

  List<Story> search(String text) {
    final name = topicName(text);
    return stories.where((s) => !s.hidden && s.matchesTopic(name)).toList();
  }
}

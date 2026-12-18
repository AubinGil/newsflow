import 'dart:async';
import 'dart:isolate';
import 'package:flutter/material.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:url_launcher/url_launcher.dart';
import 'edition.dart';
import 'offers.dart';
import 'picture.dart';

class Deals extends StatefulWidget {
  final SharedPreferences prefs;
  final Future<List<Story>> Function() load;
  const Deals(this.prefs, {super.key, this.load = loadDeals});
  @override
  State<Deals> createState() => _DealsState();
}

Future<List<Story>> loadDeals() async {
  final rows = await Isolate.run(fetchOffers);
  return List.generate(rows.length, (i) => Story(i, rows[i]));
}

class _DealsState extends State<Deals> {
  late final keywords = widget.prefs.getStringList('deal-keywords') ?? [];
  final input = TextEditingController();
  List<Story> offers = [];
  bool loading = false, failed = false;
  int limit = 6;
  Timer? timer;
  @override
  void initState() {
    super.initState();
    reload();
    timer = Timer.periodic(const Duration(minutes: 30), (_) => reload());
  }

  @override
  void dispose() {
    timer?.cancel();
    input.dispose();
    super.dispose();
  }

  Future<void> reload() async {
    if (loading) return;
    setState(() => loading = true);
    try {
      final next = await widget.load();
      if (!mounted) return;
      if (next.isNotEmpty) offers = next;
      failed = next.isEmpty;
    } catch (_) {
      failed = true;
    } finally {
      if (mounted) setState(() => loading = false);
    }
  }

  void update(String value, {bool remove = false}) {
    final term = value.trim().replaceAll(RegExp(r'\s+'), ' ');
    if (tokens(term).isEmpty) return;
    setState(() {
      if (remove) {
        keywords.remove(term);
      } else if (!keywords.any((k) => k.toLowerCase() == term.toLowerCase())) {
        keywords.add(term);
      }
      limit = 6;
    });
    input.clear();
    widget.prefs.setStringList('deal-keywords', keywords);
  }

  Future<void> open(Story deal) async {
    try {
      if (await launchUrl(
        Uri.parse(deal.url),
        mode: LaunchMode.externalApplication,
      )) {
        return;
      }
    } catch (_) {}
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Couldn’t open this offer.')),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final cutoff = DateTime.now().subtract(const Duration(hours: 72));
    final ranked =
        [
            for (final deal in offers)
              if (deal.seen.isAfter(cutoff))
                (deal: deal, hits: matches(deal.title, keywords)),
          ]
          ..removeWhere((r) => keywords.isNotEmpty && r.hits.isEmpty)
          ..sort((a, b) {
            final diff = b.hits.length.compareTo(a.hits.length);
            return diff != 0 ? diff : b.deal.seen.compareTo(a.deal.seen);
          });
    final phone = MediaQuery.sizeOf(context).width < 620;
    return Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 830),
        child: ListView(
          padding: EdgeInsets.symmetric(
            horizontal: phone ? 16 : 28,
            vertical: 18,
          ),
          children: [
            Row(
              children: [
                Text(
                  'Deals',
                  style: Theme.of(context).textTheme.headlineMedium?.copyWith(
                    fontWeight: FontWeight.bold,
                  ),
                ),
                const Spacer(),
                IconButton(
                  tooltip: 'Refresh deals',
                  onPressed: loading ? null : reload,
                  icon: const Icon(Icons.refresh),
                ),
              ],
            ),
            const SizedBox(height: 12),
            Row(
              children: [
                Expanded(
                  child: TextField(
                    controller: input,
                    onSubmitted: update,
                    maxLength: 48,
                    decoration: const InputDecoration(
                      labelText: 'Follow a keyword',
                      hintText: 'e.g. Apple Watch',
                      counterText: '',
                      border: OutlineInputBorder(),
                    ),
                  ),
                ),
                const SizedBox(width: 10),
                FilledButton(
                  onPressed: () => update(input.text),
                  child: const Text('Add'),
                ),
              ],
            ),
            const SizedBox(height: 10),
            Wrap(
              spacing: 8,
              runSpacing: 5,
              children: [
                if (keywords.isEmpty)
                  for (final term in ['Laptop', 'Apple', 'SSD', 'Headphones'])
                    ActionChip(
                      label: Text(term),
                      avatar: const Icon(Icons.add, size: 16),
                      onPressed: () => update(term),
                    )
                else
                  for (final term in keywords)
                    InputChip(
                      label: Text(term, overflow: TextOverflow.ellipsis),
                      onDeleted: () => update(term, remove: true),
                    ),
              ],
            ),
            const SizedBox(height: 16),
            if (loading) const LinearProgressIndicator(),
            if (failed)
              Text(
                offers.isEmpty
                    ? 'Deals unavailable. Try refreshing.'
                    : 'Showing the last available deals.',
              ),
            if (!loading && offers.isNotEmpty && ranked.isEmpty)
              const Text(
                'No matches in the last three days. Try a broader keyword.',
              ),
            if (ranked.isNotEmpty) ...[
              Text(
                keywords.isEmpty
                    ? 'Latest US deals'
                    : '${ranked.length} matching ${ranked.length == 1 ? "deal" : "deals"}',
                style: Theme.of(
                  context,
                ).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.bold),
              ),
              Text(
                'Listed prices can change. Check the seller before buying.',
                style: Theme.of(context).textTheme.bodySmall,
              ),
            ],
            for (final row in ranked.take(limit)) ...[
              const Divider(height: 28),
              InkWell(
                onTap: () => open(row.deal),
                child: Row(
                  children: [
                    if (row.deal.image != null) ...[
                      ClipRRect(
                        borderRadius: BorderRadius.circular(10),
                        child: SizedBox(
                          width: phone ? 80 : 128,
                          height: phone ? 80 : 105,
                          child: Picture(row.deal),
                        ),
                      ),
                      const SizedBox(width: 14),
                    ],
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            Uri.parse(
                              row.deal.url,
                            ).host.replaceFirst('www.', ''),
                            style: TextStyle(
                              color: colors.primary,
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                          const SizedBox(height: 5),
                          Text(
                            row.deal.title,
                            style: TextStyle(
                              fontWeight: FontWeight.w600,
                              fontSize: phone ? 16 : 19,
                              height: 1.23,
                            ),
                          ),
                          if (row.hits.isNotEmpty)
                            Text(
                              row.hits.join(' · '),
                              style: TextStyle(color: colors.primary),
                            ),
                          const SizedBox(height: 4),
                          Text(
                            '${row.deal.source} · ${MaterialLocalizations.of(context).formatShortDate(row.deal.seen)}',
                            style: Theme.of(context).textTheme.bodySmall,
                          ),
                        ],
                      ),
                    ),
                    if (!phone) const Icon(Icons.north_east, size: 18),
                  ],
                ),
              ),
            ],
            if (ranked.length > limit)
              Padding(
                padding: const EdgeInsets.symmetric(vertical: 20),
                child: OutlinedButton(
                  onPressed: () => setState(() => limit += 6),
                  child: const Text('Show more deals'),
                ),
              ),
          ],
        ),
      ),
    );
  }
}

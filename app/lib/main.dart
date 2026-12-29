import 'package:flutter/material.dart';
import 'package:url_launcher/url_launcher.dart';
import 'carousel.dart';
import 'edition.dart';
import 'deals.dart';
import 'layout.dart';
import 'photos.dart';
import 'picture.dart';
import 'refresh.dart';
import 'semantic.dart';
import 'dart:async';

void main() => runApp(const NewsFlow());

const teal = Color(0xff007769);
const ink = Color(0xff102b38);
const pageSize = 14;
const tabs = ['Top stories', 'For you', 'Saved', 'Deals'];
const icons = [
  Icons.newspaper_outlined,
  Icons.auto_awesome_mosaic_outlined,
  Icons.bookmark_outline,
  Icons.local_offer_outlined,
];
const serif = TextStyle(
  fontFamily: 'Georgia',
  fontFamilyFallback: ['Times New Roman', 'serif'],
  fontWeight: FontWeight.bold,
  height: 1.13,
);

class NewsFlow extends StatefulWidget {
  const NewsFlow({super.key});
  @override
  State<NewsFlow> createState() => _NewsFlowState();
}

class _NewsFlowState extends State<NewsFlow> {
  late Future<Edition> edition = startEdition();
  bool? dark;
  ThemeData theme(Brightness brightness) {
    final day = brightness == Brightness.light;
    final scheme = ColorScheme.fromSeed(seedColor: teal, brightness: brightness)
        .copyWith(
          surface: day ? const Color(0xfffcfdfd) : const Color(0xff101e26),
          primary: day ? teal : const Color(0xff7cdecb),
          onSurface: day ? ink : const Color(0xffe9f3f5),
          outlineVariant: day
              ? const Color(0xffd6e0df)
              : const Color(0xff354750),
        );
    return ThemeData(
      colorScheme: scheme,
      fontFamily: 'Segoe UI',
      useMaterial3: true,
    );
  }

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'NewsFlow',
    debugShowCheckedModeBanner: false,
    theme: theme(Brightness.light),
    darkTheme: theme(Brightness.dark),
    themeMode: dark == null
        ? ThemeMode.system
        : dark!
        ? ThemeMode.dark
        : ThemeMode.light,
    home: FutureBuilder<Edition>(
      future: edition,
      builder: (context, snapshot) {
        if (snapshot.hasError) {
          return Scaffold(
            body: Center(
              child: TextButton(
                onPressed: () => setState(() => edition = startEdition()),
                child: const Text('Couldn’t load the edition. Retry'),
              ),
            ),
          );
        }
        if (!snapshot.hasData) {
          return const Scaffold(
            body: Center(child: CircularProgressIndicator()),
          );
        }
        final data = snapshot.data!;
        final preferred = data.prefs.getBool('dark');
        if (dark == null && preferred != null) {
          WidgetsBinding.instance.addPostFrameCallback((_) {
            if (mounted) setState(() => dark = preferred);
          });
        }
        return Reader(data, () {
          final next = Theme.of(context).brightness == Brightness.light;
          data.prefs.setBool('dark', next);
          setState(() => dark = next);
        }, online: true);
      },
    ),
  );
}

class Reader extends StatefulWidget {
  final Edition data;
  final VoidCallback toggle;
  final bool online;
  const Reader(this.data, this.toggle, {super.key, this.online = false});
  @override
  State<Reader> createState() => _ReaderState();
}

class _ReaderState extends State<Reader> {
  late Edition data = widget.data;
  Timer? timer;
  bool busy = false;
  bool offline = false;
  SemanticSearch? semantic;
  Timer? debounce;
  void scheduleSearch(String value) {
    debounce?.cancel();
    if (value.trim().isEmpty) return;
    debounce = Timer(const Duration(milliseconds: 300), () {
      semantic?.request(data.topicName(value));
    });
  }

  @override
  void initState() {
    super.initState();
    if (widget.online) {
      semantic =
          SemanticSearch(() {
              if (mounted && (searching || tab == 1)) setState(() {});
            })
            ..update(data)
            ..start();
      unawaited(Photos.prune());
      refresh();
      timer = Timer.periodic(const Duration(minutes: 30), (_) => refresh());
    }
  }

  Future<void> refresh() async {
    if (busy) return;
    setState(() => busy = true);
    try {
      final updated = await refreshEdition(data);
      if (!mounted) return;
      final token = ++generation;
      setState(() {
        data = updated;
        semantic?.update(updated);
        page = page.clamp(1, pages);
        offline = false;
        if (tab == 1) personal = null;
      });
      if (tab == 1) {
        final result = await data.recommend();
        if (mounted && token == generation) setState(() => personal = result);
      }
    } catch (e) {
      if (mounted) setState(() => offline = true);
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  ColorScheme get colors => Theme.of(context).colorScheme;
  final query = TextEditingController();
  final scroll = ScrollController();
  int tab = 0;
  int shown = 5;
  int page = 1;
  int get pages => (data.top.length / pageSize).ceil().clamp(1, 3);
  void goToPage(int number) {
    if (number < 1 || number > pages) return;
    if (scroll.hasClients) scroll.jumpTo(0);
    setState(() => page = number);
  }

  Widget pager({required bool footer}) {
    return Padding(
      padding: EdgeInsets.only(top: footer ? 18 : 0, bottom: footer ? 16 : 6),
      child: Row(
        mainAxisAlignment: footer
            ? MainAxisAlignment.center
            : MainAxisAlignment.start,
        children: [
          IconButton(
            tooltip: 'Previous page',
            onPressed: page > 1 ? () => goToPage(page - 1) : null,
            icon: const Icon(Icons.chevron_left),
          ),
          for (int i = 1; i <= pages; i++)
            Semantics(
              selected: page == i,
              label: 'Page $i of $pages',
              child: IconButton(
                onPressed: () => goToPage(i),
                style: IconButton.styleFrom(
                  foregroundColor: page == i
                      ? colors.onPrimary
                      : colors.primary,
                  backgroundColor: page == i
                      ? colors.primary
                      : Colors.transparent,
                ),
                icon: Text(
                  '$i',
                  style: TextStyle(
                    color: page == i ? colors.onPrimary : colors.primary,
                    fontSize: 16,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
            ),
          IconButton(
            tooltip: 'Next page',
            onPressed: page < pages ? () => goToPage(page + 1) : null,
            icon: const Icon(Icons.chevron_right),
          ),
        ],
      ),
    );
  }

  Future<void> chooseTopics() async {
    final selected = {...data.interests};
    final choices = {...topics.keys, ...selected};
    final counts = {
      for (final name in choices)
        name: (personal ?? data.top).where((s) => s.matchesTopic(name)).length,
    };
    final choice = await showDialog<Set<String>>(
      context: context,
      builder: (context) => StatefulBuilder(
        builder: (context, update) => AlertDialog(
          title: const Text('Choose topics'),
          content: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                for (final name in choices)
                  CheckboxListTile(
                    contentPadding: EdgeInsets.zero,
                    title: Text(name),
                    secondary: Text(counts[name].toString()),
                    value: selected.contains(name),
                    onChanged: (flag) => update(() {
                      if (flag == true) {
                        selected.add(name);
                      } else {
                        selected.remove(name);
                      }
                    }),
                  ),
              ],
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => update(selected.clear),
              child: const Text('Clear'),
            ),
            FilledButton(
              onPressed: () => Navigator.pop(context, selected),
              child: const Text('Apply'),
            ),
          ],
        ),
      ),
    );
    if (!mounted || choice == null) return;
    setState(() {
      data.interests
        ..clear()
        ..addAll(choice);
      shown = 5;
    });
    for (final name in choice) {
      semantic?.request(name);
    }
    await data.prefs.setStringList('interests', choice.toList());
  }

  bool searching = false;
  List<Story>? personal;
  int generation = 0;
  @override
  void dispose() {
    timer?.cancel();
    debounce?.cancel();
    semantic?.dispose();
    query.dispose();
    scroll.dispose();
    super.dispose();
  }

  Future<void> change(int i) async {
    final token = ++generation;
    if (scroll.hasClients) scroll.jumpTo(0);
    FocusScope.of(context).unfocus();
    setState(() {
      tab = i;
      shown = 5;
      searching = false;
      query.clear();
      personal = null;
    });
    if (i == 1) {
      final result = await data.recommend();
      if (mounted && token == generation) setState(() => personal = result);
    }
  }

  void save(Story s) {
    setState(() {
      if (!data.saved.remove(s.id)) data.saved.insert(0, s.id);
      data.prefs.setStringList('saved', data.saved);
    });
  }

  Widget bookmark(Story s, {bool onImage = false}) {
    final saved = data.saved.contains(s.id);
    return IconButton(
      tooltip: saved ? 'Remove bookmark' : 'Save story',
      onPressed: () => save(s),
      style: onImage
          ? IconButton.styleFrom(backgroundColor: Colors.black45)
          : null,
      icon: Icon(
        saved ? Icons.bookmark : Icons.bookmark_outline,
        size: 22,
        color: onImage
            ? Colors.white
            : saved
            ? colors.primary
            : colors.onSurfaceVariant,
      ),
    );
  }

  Future<void> open(Story s) async {
    final uri = Uri.tryParse(s.url);
    try {
      if (uri != null &&
          ['https', 'http'].contains(uri.scheme) &&
          await launchUrl(uri, mode: LaunchMode.externalApplication)) {
        await data.read(s);
        return;
      }
    } catch (_) {}
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Couldn’t open this publisher.')),
      );
    }
  }

  void compare(Story s) {
    showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      isScrollControlled: true,
      useSafeArea: true,
      builder: (context) => ConstrainedBox(
        constraints: BoxConstraints(
          maxHeight: MediaQuery.sizeOf(context).height * .75,
        ),
        child: ListView(
          shrinkWrap: true,
          padding: const EdgeInsets.fromLTRB(24, 0, 24, 28),
          children: [
            Text(
              'Compare coverage',
              style: Theme.of(context).textTheme.headlineSmall,
            ),
            const SizedBox(height: 16),
            for (final report in data.groups[s.group]!) ...[
              const Divider(),
              ListTile(
                contentPadding: EdgeInsets.zero,
                onTap: () => open(report),
                title: Text(
                  report.source,
                  style: TextStyle(
                    color: colors.primary,
                    fontWeight: FontWeight.bold,
                  ),
                ),
                subtitle: Text(
                  report.title,
                  style: serif.copyWith(fontSize: 19, color: colors.onSurface),
                ),
                trailing: const Icon(Icons.open_in_new, size: 18),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget article(Story s, {bool lead = false, bool compact = false}) {
    final phone = MediaQuery.sizeOf(context).width < 960;
    final sources = data.groups[s.group]!.map((r) => r.source).toSet();
    final count = sources.length;
    final photo =
        s.image != null ||
        (lead &&
            RegExp(
              r'hormuz|tanker|shipping',
              caseSensitive: false,
            ).hasMatch(s.title));
    final thumbnail = compact || !photo;
    final caption = Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          children: [
            Expanded(
              child: Text(
                s.source,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontSize: 13,
                  fontWeight: FontWeight.w600,
                  color: colors.primary,
                ),
              ),
            ),
            bookmark(s),
          ],
        ),
        Tooltip(
          message: s.title,
          child: Text(
            s.title,
            maxLines: lead ? 4 : 3,
            overflow: TextOverflow.ellipsis,
            style: serif.copyWith(
              fontSize: lead
                  ? (phone ? 26 : 34)
                  : thumbnail
                  ? 18
                  : 21,
              letterSpacing: lead ? -.8 : -.3,
            ),
          ),
        ),
        if (count > 1)
          TextButton.icon(
            style: TextButton.styleFrom(padding: EdgeInsets.zero),
            iconAlignment: IconAlignment.end,
            onPressed: () => compare(s),
            label: Text('Compare $count sources'),
            icon: const Icon(Icons.expand_more, size: 17),
          ),
        const SizedBox(height: 12),
      ],
    );
    final picture = ClipRRect(
      borderRadius: BorderRadius.circular(lead ? 15 : 10),
      child: Picture(s),
    );
    return Padding(
      padding: const EdgeInsets.only(top: 8, bottom: 10),
      child: InkWell(
        borderRadius: BorderRadius.circular(12),
        onTap: () => open(s),
        child: !photo
            ? caption
            : thumbnail
            ? Row(
                crossAxisAlignment: CrossAxisAlignment.center,
                children: [
                  SizedBox(
                    width: phone
                        ? 78
                        : compact
                        ? 116
                        : 92,
                    height: phone
                        ? 82
                        : compact
                        ? 108
                        : 92,
                    child: picture,
                  ),
                  const SizedBox(width: 14),
                  Expanded(child: caption),
                ],
              )
            : Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  AspectRatio(
                    aspectRatio: lead ? (phone ? 1.55 : 1.94) : 1.78,
                    child: picture,
                  ),
                  caption,
                ],
              ),
      ),
    );
  }

  // The headline sits on a dark scrim, so it stays white in both themes.
  Widget slide(Story s) {
    final phone = MediaQuery.sizeOf(context).width < 960;
    final count = data.groups[s.group]!.map((r) => r.source).toSet().length;
    // Wide layouts keep the caption clear of the arrows.
    final edge = phone ? 16.0 : 64.0;
    return Stack(
      fit: StackFit.expand,
      children: [
        Picture(
          s,
          fallback: const DecoratedBox(
            decoration: BoxDecoration(
              gradient: LinearGradient(
                begin: Alignment.topLeft,
                end: Alignment.bottomRight,
                colors: [teal, ink],
              ),
            ),
          ),
        ),
        const DecoratedBox(
          decoration: BoxDecoration(
            gradient: LinearGradient(
              begin: Alignment.topCenter,
              end: Alignment.bottomCenter,
              stops: [.2, .6, 1],
              colors: [Color(0x00000000), Color(0x99000000), Color(0xe6000000)],
            ),
          ),
        ),
        // Above the photo, so hover and keyboard focus stay visible.
        Material(
          type: MaterialType.transparency,
          child: InkWell(onTap: () => open(s)),
        ),
        Positioned(
          left: edge,
          right: edge,
          top: 56,
          bottom: phone ? 10 : 16,
          child: Column(
            mainAxisAlignment: MainAxisAlignment.end,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              IgnorePointer(
                child: Text(
                  s.source,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                    fontSize: 13,
                    fontWeight: FontWeight.w600,
                    color: Colors.white,
                  ),
                ),
              ),
              const SizedBox(height: 6),
              Flexible(
                child: IgnorePointer(
                  child: Text(
                    s.title,
                    maxLines: 3,
                    overflow: TextOverflow.ellipsis,
                    style: serif.copyWith(
                      color: Colors.white,
                      fontSize: phone ? 21 : 30,
                      letterSpacing: phone ? -.3 : -.6,
                    ),
                  ),
                ),
              ),
              if (count > 1)
                TextButton.icon(
                  style: TextButton.styleFrom(
                    padding: EdgeInsets.zero,
                    foregroundColor: Colors.white,
                  ),
                  iconAlignment: IconAlignment.end,
                  onPressed: () => compare(s),
                  label: Text('Compare $count sources'),
                  icon: const Icon(Icons.expand_more, size: 17),
                )
              else
                const SizedBox(height: 8),
            ],
          ),
        ),
        Positioned(top: 8, right: 8, child: bookmark(s, onImage: true)),
      ],
    );
  }

  Widget slideshow(List<Story> slides, bool small) => Padding(
    padding: const EdgeInsets.only(top: 8),
    child: Carousel(
      // A new page or a refreshed edition starts again from the first slide.
      key: ValueKey(slides.map((s) => s.id).join(' ')),
      count: slides.length,
      aspectRatio: small ? 1.25 : 1.94,
      arrows: !small,
      autoplay: data.prefs.getBool('slideshow') ?? true,
      onAutoplay: (on) => data.prefs.setBool('slideshow', on),
      builder: (context, i) => slide(slides[i]),
    ),
  );

  String searchStatus(int count) {
    final engine = semantic!;
    if (engine.failed) return 'Keyword search only · Local encoder unavailable';
    final extra = count - data.search(query.text).length;
    final status = extra > 0
        ? '$extra related ${extra == 1 ? 'story' : 'stories'} after direct matches'
        : 'Searching downloaded stories';
    if (engine.documents.length < engine.texts.length) {
      return '$status · Indexed ${engine.documents.length} of ${engine.texts.length}';
    }
    return engine.queries.containsKey(data.topicName(query.text))
        ? (extra > 0 ? status : 'Local search · Keywords and meaning')
        : 'Checking related stories…';
  }

  Widget followSearch() {
    final name = data.topicName(query.text);
    final following = data.interests.contains(name);
    return Wrap(
      spacing: 10,
      runSpacing: 4,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: [
        FilledButton.tonalIcon(
          icon: Icon(following ? Icons.check : Icons.add, size: 18),
          label: Text(
            following ? 'Following $name' : 'Follow $name',
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
          onPressed: () {
            setState(() {
              if (following) {
                data.interests.remove(name);
              } else {
                data.interests.add(name);
                semantic?.request(name);
              }
              shown = 5;
            });
            data.prefs.setStringList('interests', data.interests.toList());
          },
        ),
        if (following)
          TextButton(
            onPressed: () => change(1),
            child: const Text('View in For you'),
          ),
      ],
    );
  }

  Widget bar(bool small) {
    final night = colors.brightness == Brightness.dark;
    final field = TextField(
      controller: query,
      autofocus: small,
      onChanged: (value) {
        scheduleSearch(value);
        if (scroll.hasClients) scroll.jumpTo(0);
        setState(() => searching = small || value.isNotEmpty);
      },
      decoration: InputDecoration(
        filled: true,
        fillColor: colors.surfaceContainerLow,
        hintText: 'Search stories or topics',
        prefixIcon: const Icon(Icons.search, size: 21),
        suffixIcon: searching
            ? IconButton(
                tooltip: 'Close search',
                onPressed: () => change(tab),
                icon: const Icon(Icons.close),
              )
            : null,
        isDense: true,
        border: OutlineInputBorder(
          borderSide: BorderSide.none,
          borderRadius: BorderRadius.circular(28),
        ),
      ),
    );
    return Container(
      height: small ? 66 : 78,
      decoration: BoxDecoration(
        border: Border(bottom: BorderSide(color: colors.outlineVariant)),
      ),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 1264),
          child: Padding(
            padding: EdgeInsets.symmetric(horizontal: small ? 14 : 24),
            child: Row(
              children: [
                if (!small || !searching) ...[
                  Image.asset('assets/logo.png', width: 32),
                  const SizedBox(width: 9),
                  Flexible(
                    fit: FlexFit.tight,
                    flex: small ? 1 : 0,
                    child: FittedBox(
                      fit: BoxFit.scaleDown,
                      alignment: Alignment.centerLeft,
                      child: Text(
                        'NewsFlow',
                        style: serif.copyWith(
                          fontSize: small ? 24 : 28,
                          letterSpacing: -1,
                        ),
                      ),
                    ),
                  ),
                ],
                if (!small) ...[
                  const SizedBox(width: 34),
                  for (int i = 0; i < tabs.length; i++)
                    TextButton(
                      onPressed: () => change(i),
                      style: TextButton.styleFrom(
                        foregroundColor: tab == i && !searching
                            ? colors.primary
                            : colors.onSurfaceVariant,
                      ),
                      child: Text(
                        tabs[i],
                        style: TextStyle(
                          fontWeight: tab == i
                              ? FontWeight.bold
                              : FontWeight.normal,
                          fontSize: 16,
                        ),
                      ),
                    ),
                  const Spacer(),
                  SizedBox(width: 225, child: field),
                ] else if (searching)
                  Expanded(child: field)
                else ...[
                  IconButton(
                    tooltip: 'Search',
                    onPressed: () => setState(() => searching = true),
                    icon: const Icon(Icons.search),
                  ),
                ],
                IconButton(
                  tooltip: night ? 'Light mode' : 'Dark mode',
                  onPressed: widget.toggle,
                  icon: Icon(
                    night
                        ? Icons.light_mode_outlined
                        : Icons.dark_mode_outlined,
                    size: 21,
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final small = MediaQuery.sizeOf(context).width < 960;
    final forYou = !searching && tab == 1;
    final filtered = forYou && personal != null
        ? (semantic?.personalize(data, personal!) ?? data.filter(personal!))
        : null;
    final more = filtered != null && filtered.length > shown;
    final ranked = searching
        ? (semantic?.search(data, query.text) ?? data.search(query.text))
        : switch (tab) {
            0 => data.top.skip((page - 1) * pageSize).take(pageSize).toList(),
            1 => filtered?.take(shown).toList(),
            _ =>
              data.saved.map((id) => data.byId[id]).whereType<Story>().toList(),
          };
    final front = !searching && tab == 0;
    // Top stories opens with a slideshow. A lone story keeps the plain lead.
    final slides = front && ranked != null && ranked.length > 1
        ? pickSlides(ranked)
        : const <Story>[];
    final list = slides.isEmpty
        ? ranked
        : [...slides, ...ranked!.where((s) => !slides.contains(s))];
    final split =
        slides.isNotEmpty && !small && list!.length >= slides.length + 3;
    final skip = slides.length + (split ? 3 : 0);
    final columns = small || forYou
        ? 1
        : MediaQuery.sizeOf(context).width > 1100
        ? 3
        : 2;
    final paged = front && pages > 1;
    final grid = packRows([...?list?.skip(skip)], columns);
    final rows = grid.length;
    final title = searching ? 'Search' : tabs[tab];
    return Scaffold(
      bottomNavigationBar: small
          ? NavigationBar(
              selectedIndex: tab,
              onDestinationSelected: change,
              destinations: [
                for (int i = 0; i < tabs.length; i++)
                  NavigationDestination(icon: Icon(icons[i]), label: tabs[i]),
              ],
            )
          : null,
      body: SafeArea(
        child: Column(
          children: [
            bar(small),
            if (!searching && tab == 3)
              Expanded(child: Deals(data.prefs))
            else
              Expanded(
                child: Center(
                  child: ConstrainedBox(
                    constraints: BoxConstraints(maxWidth: forYou ? 760 : 1264),
                    child: ListView.builder(
                      controller: scroll,
                      padding: EdgeInsets.symmetric(
                        horizontal: small ? 18 : 24,
                        vertical: 22,
                      ),
                      itemCount: 1 + rows + (more || paged ? 1 : 0),
                      itemBuilder: (context, index) {
                        if (paged && index == rows + 1) {
                          return pager(footer: true);
                        }
                        if (more && index == shown + 1) {
                          return OutlinedButton(
                            onPressed: () => setState(() => shown += 5),
                            child: const Text('Show more'),
                          );
                        }
                        if (index == 0) {
                          return Column(
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: [
                              Wrap(
                                alignment: WrapAlignment.spaceBetween,
                                crossAxisAlignment: WrapCrossAlignment.center,
                                spacing: 12,
                                children: [
                                  Text(
                                    title,
                                    style: TextStyle(
                                      fontWeight: FontWeight.bold,
                                      fontSize: small ? 26 : 32,
                                      letterSpacing: -1,
                                    ),
                                  ),
                                  if (front)
                                    Wrap(
                                      crossAxisAlignment:
                                          WrapCrossAlignment.center,
                                      children: [
                                        Text(
                                          'Edition of ${MaterialLocalizations.of(context).formatMediumDate(data.latest)}, ${data.latest.year}',
                                          style: TextStyle(
                                            color: colors.onSurfaceVariant,
                                            fontSize: 13,
                                          ),
                                        ),
                                        if (widget.online)
                                          IconButton(
                                            tooltip: 'Refresh stories',
                                            onPressed: busy ? null : refresh,
                                            icon: busy
                                                ? const SizedBox.square(
                                                    dimension: 18,
                                                    child:
                                                        CircularProgressIndicator(
                                                          strokeWidth: 2,
                                                        ),
                                                  )
                                                : const Icon(Icons.refresh),
                                          ),
                                      ],
                                    ),
                                  if (tab == 1 &&
                                      !searching &&
                                      data.history.isNotEmpty)
                                    TextButton(
                                      onPressed: () {
                                        data.history.clear();
                                        data.prefs.remove('history');
                                        change(1);
                                      },
                                      child: const Text(
                                        'Clear reading history',
                                      ),
                                    ),
                                ],
                              ),
                              const SizedBox(height: 16),
                              if (forYou)
                                Padding(
                                  padding: const EdgeInsets.only(bottom: 12),
                                  child: Wrap(
                                    spacing: 12,
                                    runSpacing: 8,
                                    crossAxisAlignment:
                                        WrapCrossAlignment.center,
                                    children: [
                                      OutlinedButton.icon(
                                        icon: const Icon(Icons.tune),
                                        label: Text(
                                          data.interests.isEmpty
                                              ? 'Choose topics'
                                              : 'Edit topics',
                                        ),
                                        onPressed: chooseTopics,
                                      ),
                                      if (data.interests.isNotEmpty)
                                        Text(
                                          data.interests.join(' · '),
                                          style: TextStyle(
                                            color: colors.primary,
                                            fontWeight: FontWeight.w600,
                                          ),
                                        ),
                                    ],
                                  ),
                                ),
                              if (searching && query.text.trim().isNotEmpty)
                                followSearch(),
                              if (searching &&
                                  query.text.trim().isNotEmpty &&
                                  semantic != null)
                                Padding(
                                  padding: const EdgeInsets.symmetric(
                                    vertical: 8,
                                  ),
                                  child: Text(
                                    searchStatus(list!.length),
                                    style: Theme.of(
                                      context,
                                    ).textTheme.bodySmall,
                                  ),
                                ),
                              if (paged) pager(footer: false),
                              if (offline)
                                const Text(
                                  'Refresh unavailable. Showing the last downloaded edition.',
                                ),
                              if (!searching &&
                                  tab == 1 &&
                                  data.history.isEmpty)
                                const Text('Open a story to tune your feed.'),
                              if (list == null)
                                const LinearProgressIndicator()
                              else if (list.isEmpty)
                                Text(
                                  searching
                                      ? 'No stories match this search.'
                                      : tab == 2
                                      ? 'Use the bookmark on a story to save it here.'
                                      : 'No matching unread stories. Try changing your topics.',
                                ),
                              if (slides.isNotEmpty && !split)
                                slideshow(slides, small),
                              if (split)
                                Row(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Expanded(
                                      flex: 17,
                                      child: slideshow(slides, small),
                                    ),
                                    const SizedBox(width: 32),
                                    Expanded(
                                      flex: 10,
                                      child: Container(
                                        decoration: BoxDecoration(
                                          border: Border(
                                            left: BorderSide(
                                              color: colors.outlineVariant,
                                            ),
                                          ),
                                        ),
                                        padding: const EdgeInsets.only(
                                          left: 28,
                                        ),
                                        child: Column(
                                          children: [
                                            for (
                                              int i = slides.length;
                                              i < skip;
                                              i++
                                            ) ...[
                                              if (i > slides.length)
                                                const Divider(),
                                              article(list[i], compact: true),
                                            ],
                                          ],
                                        ),
                                      ),
                                    ),
                                  ],
                                ),
                              if (slides.isNotEmpty) ...[
                                const SizedBox(height: 20),
                                if (list!.length > skip)
                                  const Text(
                                    'More coverage',
                                    style: TextStyle(
                                      fontSize: 25,
                                      fontWeight: FontWeight.bold,
                                    ),
                                  ),
                              ],
                            ],
                          );
                        }
                        final row = grid[index - 1];
                        return Row(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            for (final (i, slot) in row.indexed) ...[
                              if (i > 0) const SizedBox(width: 30),
                              Expanded(
                                child: Column(
                                  children: [
                                    for (final s in slot) ...[
                                      if (s != list!.first || !front)
                                        const Divider(),
                                      article(
                                        s,
                                        lead:
                                            (front || forYou) &&
                                            s == list.first,
                                        compact:
                                            forYou && s != list.first && !small,
                                      ),
                                    ],
                                  ],
                                ),
                              ),
                            ],
                          ],
                        );
                      },
                    ),
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }
}

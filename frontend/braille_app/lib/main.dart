import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:crop_your_image/crop_your_image.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';
import 'package:share_plus/share_plus.dart';

const String serverUrl = 'https://tlumacz-braillea-production.up.railway.app';

class _C {
  static const bg = Color(0xFF0B0F19);
  static const surface = Color(0xFF151C2C);
  static const surfaceHigh = Color(0xFF1F2A40);
  static const accent = Color(0xFFFACC15);
  static const muted = Color(0xFF94A3B8);
  static const error = Color(0xFFF87171);
}

const double _kGap = 20;
const double _kRadius = 24;

// trzy style przycisków: główny (żółty), drugorzędny (ciemny) i z obrysem
final ButtonStyle _primaryStyle = FilledButton.styleFrom(
  backgroundColor: _C.accent,
  foregroundColor: Colors.black,
  disabledBackgroundColor: Colors.white12,
  disabledForegroundColor: Colors.white38,
  minimumSize: const Size(48, 56),
  padding: const EdgeInsets.symmetric(horizontal: 24),
  shape: const StadiumBorder(),
  textStyle: const TextStyle(fontSize: 16, fontWeight: FontWeight.w700),
);

final ButtonStyle _tonalStyle = FilledButton.styleFrom(
  backgroundColor: _C.surfaceHigh,
  foregroundColor: Colors.white,
  disabledBackgroundColor: Colors.white10,
  disabledForegroundColor: Colors.white38,
  minimumSize: const Size(48, 56),
  padding: const EdgeInsets.symmetric(horizontal: 24),
  shape: const StadiumBorder(),
  textStyle: const TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
);

final ButtonStyle _outlineStyle = OutlinedButton.styleFrom(
  foregroundColor: Colors.white,
  side: const BorderSide(color: Colors.white24, width: 1.5),
  minimumSize: const Size(48, 52),
  padding: const EdgeInsets.symmetric(horizontal: 22),
  shape: const StadiumBorder(),
  textStyle: const TextStyle(fontSize: 15, fontWeight: FontWeight.w600),
);

class HistoryEntry {
  const HistoryEntry({
    required this.text,
    required this.time,
    this.image,
    this.preview,
  });

  final String text;
  final DateTime time;
  final Uint8List? image;
  final Uint8List? preview;
}

void main() => runApp(const BrailleApp());

void _toast(BuildContext c, String msg) =>
    ScaffoldMessenger.of(c).showSnackBar(SnackBar(content: Text(msg)));

Future<void> _copyToClipboard(BuildContext c, String text) async {
  await Clipboard.setData(ClipboardData(text: text));
  if (c.mounted) _toast(c, 'Skopiowano');
}

Widget _errorText(BuildContext c, String msg) => Padding(
  padding: const EdgeInsets.only(top: _kGap),
  child: Semantics(
    liveRegion: true, // czytnik ekranu od razu odczyta błąd
    child: Container(
      width: double.infinity,
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: _C.error.withValues(alpha: 0.12),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: _C.error.withValues(alpha: 0.5)),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Icon(Icons.error_outline, color: _C.error),
          const SizedBox(width: 12),
          Expanded(
            child: Text(
              msg,
              style: const TextStyle(
                color: _C.error,
                fontSize: 15,
                height: 1.4,
              ),
            ),
          ),
        ],
      ),
    ),
  ),
);

Widget _resultCard(String text, TextStyle style, {String? label}) =>
    _SectionCard(
      label: label,
      child: SelectableText(text, style: style),
    );

Widget _copyButton(VoidCallback onPressed) => OutlinedButton.icon(
  style: _outlineStyle,
  onPressed: onPressed,
  icon: const Icon(Icons.copy, size: 20),
  label: const Text('Kopiuj'),
);

class _Step extends StatelessWidget {
  const _Step({required this.number, required this.text});

  final String number;
  final String text;

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.only(top: 14),
    child: Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Container(
          width: 28,
          height: 28,
          alignment: Alignment.center,
          decoration: const BoxDecoration(
            color: _C.accent,
            shape: BoxShape.circle,
          ),
          child: Text(
            number,
            style: const TextStyle(
              fontSize: 14,
              fontWeight: FontWeight.w800,
              color: Colors.black,
            ),
          ),
        ),
        const SizedBox(width: 14),
        Expanded(
          child: Padding(
            padding: const EdgeInsets.only(top: 3),
            child: Text(
              text,
              style: const TextStyle(fontSize: 16, height: 1.4),
            ),
          ),
        ),
      ],
    ),
  );
}

Widget _howToCard() => _SectionCard(
  label: 'Jak to działa',
  child: Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      const _Step(
        number: '1',
        text: "Zrób zdjęcie kartki z Braille'em lub wybierz je z galerii.",
      ),
      const _Step(number: '2', text: 'Zaznacz ciasno sam fragment z tekstem.'),
      const _Step(
        number: '3',
        text: 'Aplikacja rozpozna kropki i pokaże odczytany tekst.',
      ),
      const SizedBox(height: _kGap),
      Container(
        padding: const EdgeInsets.all(16),
        decoration: BoxDecoration(
          color: Colors.white.withValues(alpha: 0.05),
          borderRadius: BorderRadius.circular(16),
        ),
        child: const Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Icon(Icons.lightbulb_outline, color: _C.accent, size: 22),
            SizedBox(width: 12),
            Expanded(
              child: Text(
                'Wskazówka: zdjęcie prosto z góry, przy równomiernym świetle i bez cieni daje najlepsze wyniki.',
                style: TextStyle(fontSize: 14, height: 1.45, color: _C.muted),
              ),
            ),
          ],
        ),
      ),
    ],
  ),
);

String _permissionMessage(PlatformException e) {
  switch (e.code) {
    case 'camera_access_denied':
    case 'camera_access_denied_without_prompt':
      return 'Brak dostępu do aparatu. Włącz go w ustawieniach aplikacji.';
    case 'photo_access_denied':
    case 'restricted':
      return 'Brak dostępu do galerii. Włącz go w ustawieniach aplikacji.';
    default:
      return 'Nie udało się otworzyć aparatu: ${e.message ?? e.code}';
  }
}

class BrailleApp extends StatelessWidget {
  const BrailleApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Braille',
    debugShowCheckedModeBanner: false,
    theme: _buildTheme(),
    home: const HomeShell(),
  );
}

// cały motyw w jednym miejscu, żeby ekrany nie ustawiały kolorów ręcznie
ThemeData _buildTheme() {
  const scheme = ColorScheme.dark(
    primary: _C.accent,
    onPrimary: Colors.black,
    secondary: _C.accent,
    onSecondary: Colors.black,
    surface: _C.surface,
    onSurface: Colors.white,
    error: _C.error,
  );
  const inputBorder = OutlineInputBorder(
    borderRadius: BorderRadius.all(Radius.circular(20)),
    borderSide: BorderSide(color: Colors.white12),
  );
  return ThemeData(
    useMaterial3: true,
    brightness: Brightness.dark,
    colorScheme: scheme,
    scaffoldBackgroundColor: _C.bg,
    splashFactory: InkRipple.splashFactory,
    appBarTheme: const AppBarTheme(
      backgroundColor: _C.bg,
      surfaceTintColor: Colors.transparent,
      elevation: 0,
      scrolledUnderElevation: 0,
      centerTitle: false,
      titleSpacing: 20,
      titleTextStyle: TextStyle(
        fontSize: 26,
        fontWeight: FontWeight.w800,
        color: Colors.white,
        letterSpacing: -0.5,
      ),
    ),
    navigationBarTheme: NavigationBarThemeData(
      backgroundColor: _C.surface,
      surfaceTintColor: Colors.transparent,
      indicatorColor: _C.accent,
      height: 72,
      iconTheme: WidgetStateProperty.resolveWith(
        (s) => IconThemeData(
          color: s.contains(WidgetState.selected) ? Colors.black : _C.muted,
        ),
      ),
      labelTextStyle: WidgetStateProperty.resolveWith(
        (s) => TextStyle(
          fontSize: 12,
          fontWeight: s.contains(WidgetState.selected)
              ? FontWeight.w700
              : FontWeight.w500,
          color: s.contains(WidgetState.selected) ? _C.accent : _C.muted,
        ),
      ),
    ),
    snackBarTheme: SnackBarThemeData(
      behavior: SnackBarBehavior.floating,
      backgroundColor: _C.surfaceHigh,
      contentTextStyle: const TextStyle(color: Colors.white, fontSize: 15),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
    ),
    inputDecorationTheme: const InputDecorationTheme(
      filled: true,
      fillColor: _C.bg,
      contentPadding: EdgeInsets.all(18),
      border: inputBorder,
      enabledBorder: inputBorder,
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.all(Radius.circular(20)),
        borderSide: BorderSide(color: _C.accent, width: 2),
      ),
      labelStyle: TextStyle(color: _C.muted),
      floatingLabelStyle: TextStyle(color: _C.accent),
    ),
    textSelectionTheme: TextSelectionThemeData(
      cursorColor: _C.accent,
      selectionColor: _C.accent.withValues(alpha: 0.3),
      selectionHandleColor: _C.accent,
    ),
    progressIndicatorTheme: const ProgressIndicatorThemeData(color: _C.accent),
    filledButtonTheme: FilledButtonThemeData(style: _primaryStyle),
    outlinedButtonTheme: OutlinedButtonThemeData(style: _outlineStyle),
  );
}

class HomeShell extends StatefulWidget {
  const HomeShell({super.key});

  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> {
  final GlobalKey<_DecodeScreenState> _decodeKey =
      GlobalKey<_DecodeScreenState>();
  int _index = 0;
  final List<HistoryEntry> _history = [];

  void _addHistory(HistoryEntry entry) => setState(() {
    _history.insert(0, entry);
    if (_history.length > 20) _history.removeLast();
  });

  void _openFromHistory(HistoryEntry entry) {
    setState(() => _index = 0);
    _decodeKey.currentState?.loadHistoryEntry(entry);
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    // IndexedStack, żeby ekrany nie traciły stanu po przełączeniu zakładki
    body: IndexedStack(
      index: _index,
      children: [
        DecodeScreen(key: _decodeKey, onDecoded: _addHistory),
        const EncodeScreen(),
        HistoryScreen(history: _history, onSelect: _openFromHistory),
      ],
    ),
    bottomNavigationBar: NavigationBar(
      selectedIndex: _index,
      onDestinationSelected: (i) => setState(() => _index = i),
      destinations: const [
        NavigationDestination(
          icon: Icon(Icons.photo_camera),
          label: 'Zdjęcie → tekst',
        ),
        NavigationDestination(
          icon: Icon(Icons.keyboard),
          label: 'Tekst → Braille',
        ),
        NavigationDestination(icon: Icon(Icons.history), label: 'Historia'),
      ],
    ),
  );
}

// ekran 1: zdjęcie -> tekst (+ czytanie na głos)
class DecodeScreen extends StatefulWidget {
  const DecodeScreen({super.key, required this.onDecoded});

  final void Function(HistoryEntry) onDecoded;

  @override
  State<DecodeScreen> createState() => _DecodeScreenState();
}

class _DecodeScreenState extends State<DecodeScreen> {
  final _picker = ImagePicker();
  final _tts = FlutterTts();

  Uint8List? _original;
  Uint8List? _imageBytes;
  Uint8List? _preview;
  Completer<void>? _abort; // complete() przerywa request
  String? _text; // null = jeszcze nic, '' = serwer nic nie znalazł
  String? _error;
  bool _loading = false;
  bool _speaking = false;
  bool _plAvailable = true;

  Future<void> loadHistoryEntry(HistoryEntry entry) async {
    _cancel();
    await _tts.stop();
    if (!mounted) return;
    setState(() {
      _loading = false;
      _error = null;
      _imageBytes = entry.image;
      _preview = entry.preview;
      _text = entry.text;
    });
  }

  @override
  void initState() {
    super.initState();
    _initTts();
  }

  Future<void> _initTts() async {
    await _tts.setLanguage('pl-PL');
    await _tts.setSpeechRate(0.5);
    await _tts.setPitch(1.0);
    await _tts.awaitSpeakCompletion(true); // żeby speak() czekało do końca
    // != false, bo isLanguageAvailable zwraca dynamic
    _plAvailable = await _tts.isLanguageAvailable('pl-PL') != false;

    void setSpeaking(bool v) {
      if (mounted) setState(() => _speaking = v);
    }

    _tts.setStartHandler(() => setSpeaking(true));
    _tts.setCompletionHandler(() => setSpeaking(false));
    _tts.setCancelHandler(() => setSpeaking(false));
    _tts.setErrorHandler((msg) {
      setSpeaking(false);
      if (mounted) _toast(context, 'Błąd syntezy mowy: $msg');
    });
  }

  @override
  void dispose() {
    _cancel();
    _tts.stop();
    super.dispose();
  }

  // jeden przycisk na start i stop
  Future<void> _toggleSpeak() async {
    if (_speaking) return _tts.stop();
    final content = (_text ?? '').trim();
    if (content.isEmpty) return;
    if (!_plAvailable && mounted) {
      _toast(
        context,
        'Brak polskiego głosu TTS — używam domyślnego głosu systemowego.',
      );
    }
    await _tts.speak(content);
  }

  Future<void> _pick(ImageSource source) async {
    await _tts.stop();
    try {
      // zmniejszam, bo pełne zdjęcie z aparatu waży za dużo
      final picked = await _picker.pickImage(
        source: source,
        maxWidth: 4096,
        maxHeight: 4096,
      );
      if (picked == null) return;
      _original = await picked.readAsBytes();
      await _cropAndSend();
    } on PlatformException catch (e) {
      if (mounted) _toast(context, _permissionMessage(e));
    } catch (e) {
      if (mounted) _toast(context, 'Nie udało się wybrać zdjęcia: $e');
    }
  }

  Future<void> _cropAndSend() async {
    final source = _original;
    if (source == null || !mounted) return;
    final cropped = await Navigator.of(context).push<Uint8List>(
      MaterialPageRoute(builder: (_) => CropScreen(image: source)),
    );
    if (cropped == null) return; // anulował, zostaje stary wynik
    setState(() {
      _imageBytes = cropped;
      _text = null;
      _preview = null;
    });
    await _decode(cropped);
  }

  void _cancel() {
    final a = _abort;
    if (a != null && !a.isCompleted) a.complete();
  }

  Future<void> _decode(Uint8List bytes) async {
    await _tts.stop();
    final abort = Completer<void>();
    _abort = abort;
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final request =
          http.AbortableMultipartRequest(
              'POST',
              Uri.parse('$serverUrl/decode?preview=true'),
              abortTrigger: abort.future,
            )
            ..files.add(
              http.MultipartFile.fromBytes(
                'file',
                bytes,
                filename: 'zdjecie.png',
              ),
            );

      final streamed = await request.send().timeout(
        const Duration(seconds: 90),
      );
      final res = await http.Response.fromStream(streamed);
      // utf8 ręcznie, bo res.body może zepsuć polskie znaki
      final body = utf8.decode(res.bodyBytes);
      if (res.statusCode != 200) {
        var detail = 'kod ${res.statusCode}';
        // serwer wrzuca opis błędu do "detail"
        try {
          detail = (jsonDecode(body) as Map<String, dynamic>)['detail']
              .toString();
        } catch (_) {}
        throw Exception(detail);
      }
      final data = jsonDecode(body) as Map<String, dynamic>;
      final preview = data['preview'] as Map<String, dynamic>?;
      final jpegBase64 = preview?['jpeg_base64'] as String?;

      if (mounted) {
        final decodedText = (data['text'] as String?) ?? '';
        final decodedPreview = (jpegBase64 != null && jpegBase64.isNotEmpty)
            ? base64Decode(jpegBase64)
            : null;
        setState(() {
          _text = decodedText;
          _preview = decodedPreview;
        });
        widget.onDecoded(
          HistoryEntry(
            text: decodedText,
            time: DateTime.now(),
            image: _imageBytes,
            preview: decodedPreview,
          ),
        );
      }
    } on http.RequestAbortedException {
      if (mounted) _toast(context, 'Anulowano');
    } on TimeoutException {
      _cancel(); // request mógł dalej wisieć
      if (mounted) {
        setState(() => _error = 'Serwer nie odpowiedział w ciągu 90 s.');
      }
    } catch (e) {
      if (mounted) setState(() => _error = 'Nie udało się odczytać zdjęcia: $e');
    } finally {
      _abort = null;
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final text = _text;
    final preview = _preview;
    return Scaffold(
      appBar: AppBar(title: const Text('Zdjęcie → tekst')),
      body: ListView(
        padding: const EdgeInsets.fromLTRB(20, 8, 20, 32),
        children: [
          _SectionCard(
            label: 'Źródło zdjęcia',
            child: Row(
              children: [
                Expanded(
                  child: FilledButton.icon(
                    style: _primaryStyle,
                    onPressed: _loading
                        ? null
                        : () => _pick(ImageSource.camera),
                    icon: const Icon(Icons.photo_camera),
                    label: const Text('Aparat'),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: FilledButton.tonalIcon(
                    style: _tonalStyle,
                    onPressed: _loading
                        ? null
                        : () => _pick(ImageSource.gallery),
                    icon: const Icon(Icons.photo_library),
                    label: const Text('Galeria'),
                  ),
                ),
              ],
            ),
          ),
          if (_original == null && !_loading && text == null) ...[
            const SizedBox(height: _kGap),
            _howToCard(),
          ] else ...[
            const SizedBox(height: 16),
            const Padding(
              padding: EdgeInsets.symmetric(horizontal: 4),
              child: Text(
                "Po wybraniu zdjęcia zaznacz dokładnie fragment z tekstem Braille'a.",
                style: TextStyle(color: _C.muted, fontSize: 14, height: 1.45),
              ),
            ),
          ],
          if (_loading) ...[
            const SizedBox(height: _kGap),
            _SectionCard(
              child: Semantics(
                liveRegion: true,
                label: 'Trwa odczytywanie zdjęcia',
                child: Center(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const SizedBox(height: 4),
                      const CircularProgressIndicator(),
                      const SizedBox(height: 20),
                      OutlinedButton.icon(
                        style: _outlineStyle,
                        onPressed: _cancel,
                        icon: const Icon(Icons.close, size: 20),
                        label: const Text('Anuluj'),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ],
          if (_error != null) _errorText(context, _error!),
          if (_imageBytes != null) ...[
            const SizedBox(height: _kGap),
            _SectionCard(
              label: 'Przycięte zdjęcie',
              child: _ImageFrame(
                image: _imageBytes!,
                semanticLabel: 'Przycięte zdjęcie. Dotknij, aby powiększyć.',
                onTap: () => Navigator.of(context).push(
                  MaterialPageRoute(
                    builder: (_) => PreviewScreen(
                      image: _imageBytes!,
                      title: 'Przycięte zdjęcie',
                    ),
                  ),
                ),
              ),
            ),
          ],
          if (_original != null && !_loading)
            Padding(
              padding: const EdgeInsets.only(top: 16),
              child: Center(
                child: OutlinedButton.icon(
                  style: _outlineStyle,
                  onPressed: _cropAndSend,
                  icon: const Icon(Icons.crop, size: 20),
                  label: const Text('Zaznacz ponownie'),
                ),
              ),
            ),
          if (text != null) ...[
            const SizedBox(height: _kGap),
            _resultCard(
              text.isEmpty ? 'Nie rozpoznano tekstu.' : text,
              TextStyle(
                fontSize: 20,
                height: 1.5,
                color: text.isEmpty ? _C.muted : Colors.white,
              ),
              label: 'Odczytany tekst',
            ),
            if (text.isNotEmpty)
              Padding(
                padding: const EdgeInsets.only(top: 16),
                child: Wrap(
                  spacing: 12,
                  runSpacing: 12,
                  children: [
                    _copyButton(() => _copyToClipboard(context, text)),
                    FilledButton.tonalIcon(
                      style: _tonalStyle,
                      onPressed: _toggleSpeak,
                      icon: Icon(_speaking ? Icons.stop : Icons.volume_up),
                      label: Text(_speaking ? 'Zatrzymaj' : 'Czytaj na głos'),
                    ),
                  ],
                ),
              ),
            if (preview != null) ...[
              const SizedBox(height: _kGap),
              _SectionCard(
                label: 'Wykryte kropki i komórki',
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Wykryte kropki i komórki (dotknij, aby powiększyć):',
                      style: TextStyle(
                        color: _C.muted,
                        fontSize: 14,
                        height: 1.4,
                      ),
                    ),
                    const SizedBox(height: 12),
                    _ImageFrame(
                      image: preview,
                      semanticLabel:
                          'Podgląd wykrytych kropek. Dotknij, aby powiększyć.',
                      onTap: () => Navigator.of(context).push(
                        MaterialPageRoute(
                          builder: (_) => PreviewScreen(
                            image: preview,
                            title: 'Wykryte kropki',
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ],
        ],
      ),
    );
  }
}

// ekran 2: tekst -> braille (+ eksport PEF)
class EncodeScreen extends StatefulWidget {
  const EncodeScreen({super.key});

  @override
  State<EncodeScreen> createState() => _EncodeScreenState();
}

class _EncodeScreenState extends State<EncodeScreen> {
  final _controller = TextEditingController();
  String _braille = '';
  String _pef = '';
  String _skipped = ''; // znaki bez odpowiednika w tabeli
  String? _error;
  bool _loading = false;

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  Future<void> _convert() async {
    final text = _controller.text.trim();
    if (text.isEmpty) return;
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final res = await http
          .post(
            Uri.parse('$serverUrl/encode'),
            headers: {'Content-Type': 'application/json; charset=utf-8'},
            body: jsonEncode({'text': text}),
          )
          .timeout(const Duration(seconds: 15));
      if (res.statusCode != 200) {
        throw Exception('serwer zwrócił kod ${res.statusCode}');
      }
      final data =
          jsonDecode(utf8.decode(res.bodyBytes)) as Map<String, dynamic>;
      setState(() {
        _braille = data['unicode'] as String;
        _pef = data['pef'] as String;
        _skipped = (data['skipped'] as List).cast<String>().join(' ');
      });
    } catch (e) {
      setState(() => _error = 'Nie udało się skonwertować tekstu: $e');
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  // plik PEF ze stringa, bez zapisu na dysk
  Future<void> _sharePef() => SharePlus.instance.share(
    ShareParams(
      files: [
        XFile.fromData(
          Uint8List.fromList(utf8.encode(_pef)),
          mimeType: 'application/xml',
        ),
      ],
      fileNameOverrides: ['braille.pef'],
    ),
  );

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Tekst → Braille')),
      body: ListView(
        padding: const EdgeInsets.fromLTRB(20, 8, 20, 32),
        children: [
          _SectionCard(
            label: 'Tekst do konwersji',
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                TextField(
                  controller: _controller,
                  minLines: 3,
                  maxLines: 8,
                  style: const TextStyle(fontSize: 18, height: 1.4),
                  decoration: const InputDecoration(
                    labelText: 'Wpisz tekst po polsku',
                  ),
                ),
                const SizedBox(height: 16),
                FilledButton(
                  style: _primaryStyle,
                  onPressed: _loading ? null : _convert,
                  child: _loading
                      ? const SizedBox(
                          height: 22,
                          width: 22,
                          child: CircularProgressIndicator(
                            strokeWidth: 2.5,
                            color: Colors.black,
                          ),
                        )
                      : const Text('Konwertuj'),
                ),
              ],
            ),
          ),
          if (_error != null) _errorText(context, _error!),
          if (_braille.isNotEmpty) ...[
            const SizedBox(height: _kGap),
            _resultCard(
              _braille,
              const TextStyle(
                fontSize: 34,
                height: 1.7,
                letterSpacing: 8,
                color: _C.accent,
              ),
              label: "Zapis Braille'a",
            ),
            if (_skipped.isNotEmpty)
              Padding(
                padding: const EdgeInsets.only(top: 16),
                child: Container(
                  padding: const EdgeInsets.all(16),
                  decoration: BoxDecoration(
                    color: Colors.white.withValues(alpha: 0.05),
                    borderRadius: BorderRadius.circular(16),
                  ),
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const Icon(
                        Icons.info_outline,
                        color: _C.muted,
                        size: 20,
                      ),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Text(
                          'Pominięte znaki (brak w tabeli): $_skipped',
                          style: const TextStyle(
                            color: _C.muted,
                            fontSize: 14,
                            height: 1.4,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            const SizedBox(height: 16),
            Wrap(
              spacing: 12,
              runSpacing: 12,
              children: [
                _copyButton(() => _copyToClipboard(context, _braille)),
                FilledButton.tonalIcon(
                  style: _tonalStyle,
                  onPressed: _sharePef,
                  icon: const Icon(Icons.ios_share),
                  label: const Text('Zapisz / udostępnij PEF'),
                ),
              ],
            ),
          ],
        ],
      ),
    );
  }
}

// przycinanie zdjęcia, wynik wraca przez Navigator.pop
class CropScreen extends StatefulWidget {
  const CropScreen({super.key, required this.image});

  final Uint8List image;

  @override
  State<CropScreen> createState() => _CropScreenState();
}

class _CropScreenState extends State<CropScreen> {
  final _controller = CropController();
  bool _busy = false;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text(
          "Zaznacz tekst Braille'a",
          style: TextStyle(fontSize: 20),
        ),
        actions: [
          Padding(
            padding: const EdgeInsets.only(right: 16),
            child: FilledButton(
              // niższy przycisk, żeby zmieścił się w AppBarze
              style: _primaryStyle.copyWith(
                minimumSize: const WidgetStatePropertyAll(Size(48, 48)),
              ),
              onPressed: _busy
                  ? null
                  : () {
                      setState(() => _busy = true);
                      _controller.crop();
                    },
              child: const Text('Gotowe'),
            ),
          ),
        ],
      ),
      body: Column(
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(20, 8, 20, 16),
            child: Container(
              width: double.infinity,
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: _C.surface,
                borderRadius: BorderRadius.circular(20),
                border: Border.all(color: Colors.white10),
              ),
              child: Row(
                children: [
                  const Icon(Icons.crop, color: _C.accent),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Text(
                      "Przytnij do samego tekstu Braille'a — im ciaśniej, tym lepsze rozpoznanie.",
                      style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                        color: _C.muted,
                        height: 1.4,
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
          Expanded(
            child: Crop(
              image: widget.image,
              controller: _controller,
              baseColor: _C.bg,
              maskColor: Colors.black54,
              progressIndicator: const Center(child: CircularProgressIndicator()),
              onCropped: (result) {
                switch (result) {
                  case CropSuccess(:final croppedImage):
                    Navigator.pop(context, croppedImage);
                  case CropFailure():
                    if (mounted) {
                      setState(() => _busy = false);
                      _toast(context, 'Nie udało się przyciąć zdjęcia');
                    }
                }
              },
            ),
          ),
        ],
      ),
    );
  }
}

class PreviewScreen extends StatelessWidget {
  const PreviewScreen({
    super.key,
    required this.image,
    this.title = 'Wykryte kropki',
  });

  final Uint8List image;
  final String title;

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: Text(title)),
    body: InteractiveViewer(
      maxScale: 8,
      child: Center(child: Image.memory(image)),
    ),
  );
}

class HistoryScreen extends StatelessWidget {
  const HistoryScreen({
    super.key,
    required this.history,
    required this.onSelect,
  });

  final List<HistoryEntry> history;
  final void Function(HistoryEntry) onSelect;

  @override
  Widget build(BuildContext context) {
    if (history.isEmpty) {
      return Scaffold(
        appBar: AppBar(title: const Text('Historia')),
        body: const Center(
          child: Padding(
            padding: EdgeInsets.all(32),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(Icons.history, size: 56, color: Colors.white24),
                SizedBox(height: 16),
                Text(
                  'Brak jeszcze rozpoznanych tekstów.',
                  textAlign: TextAlign.center,
                  style: TextStyle(color: _C.muted, fontSize: 16),
                ),
              ],
            ),
          ),
        ),
      );
    }
    return Scaffold(
      appBar: AppBar(title: const Text('Historia')),
      body: ListView.builder(
        padding: const EdgeInsets.fromLTRB(20, 8, 20, 32),
        itemCount: history.length,
        itemBuilder: (context, i) {
          final e = history[i];
          return Padding(
            padding: const EdgeInsets.only(bottom: 16),
            child: Material(
              color: _C.surface,
              clipBehavior: Clip.antiAlias,
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(_kRadius),
                side: const BorderSide(color: Colors.white10),
              ),
              child: ListTile(
                onTap: () => onSelect(e),
                minVerticalPadding: 16,
                contentPadding: const EdgeInsets.fromLTRB(16, 4, 8, 4),
                leading: e.image != null
                    ? ClipRRect(
                        borderRadius: BorderRadius.circular(12),
                        child: Image.memory(
                          e.image!,
                          width: 56,
                          height: 56,
                          fit: BoxFit.cover,
                        ),
                      )
                    : const Icon(Icons.history, color: _C.muted),
                title: Text(
                  e.text.isEmpty ? '(brak rozpoznanego tekstu)' : e.text,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                    fontSize: 17,
                    fontWeight: FontWeight.w600,
                    height: 1.3,
                  ),
                ),
                subtitle: Padding(
                  padding: const EdgeInsets.only(top: 6),
                  child: Text(
                    '${e.time.day}.${e.time.month}.${e.time.year} '
                    '${e.time.hour}:${e.time.minute.toString().padLeft(2, '0')}',
                    style: const TextStyle(color: _C.muted, fontSize: 13),
                  ),
                ),
                trailing: IconButton(
                  icon: const Icon(Icons.copy),
                  color: _C.accent,
                  disabledColor: Colors.white24,
                  // min. 48x48 px pole dotyku
                  constraints: const BoxConstraints(
                    minWidth: 48,
                    minHeight: 48,
                  ),
                  tooltip: 'Kopiuj',
                  onPressed: e.text.isEmpty
                      ? null
                      : () => _copyToClipboard(context, e.text),
                ),
              ),
            ),
          );
        },
      ),
    );
  }
}

// mała etykieta nad treścią karty, wielkie litery żeby odróżnić ją od treści
class _SectionLabel extends StatelessWidget {
  const _SectionLabel(this.text);

  final String text;

  @override
  Widget build(BuildContext context) => Semantics(
    header: true,
    child: Text(
      text.toUpperCase(),
      style: const TextStyle(
        fontSize: 12,
        fontWeight: FontWeight.w700,
        letterSpacing: 1.2,
        color: _C.muted,
      ),
    ),
  );
}

// podstawowy kontener każdej sekcji
class _SectionCard extends StatelessWidget {
  const _SectionCard({
    this.label,
    required this.child,
    this.padding = const EdgeInsets.all(20),
  });

  final String? label;
  final Widget child;
  final EdgeInsetsGeometry padding;

  @override
  Widget build(BuildContext context) => Container(
    width: double.infinity,
    padding: padding,
    decoration: BoxDecoration(
      color: _C.surface,
      borderRadius: BorderRadius.circular(_kRadius),
      border: Border.all(color: Colors.white10),
    ),
    child: Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        if (label != null) ...[_SectionLabel(label!), const SizedBox(height: 16)],
        child,
      ],
    ),
  );
}

// miniatura zdjęcia, dotknięcie otwiera powiększenie
class _ImageFrame extends StatelessWidget {
  const _ImageFrame({
    required this.image,
    required this.onTap,
    required this.semanticLabel,
  });

  final Uint8List image;
  final VoidCallback onTap;
  final String semanticLabel;

  @override
  Widget build(BuildContext context) => Semantics(
    button: true,
    label: semanticLabel,
    child: GestureDetector(
      onTap: onTap,
      child: Container(
        width: double.infinity,
        decoration: BoxDecoration(
          color: _C.bg,
          borderRadius: BorderRadius.circular(16),
          border: Border.all(color: Colors.white10),
        ),
        clipBehavior: Clip.antiAlias,
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxHeight: 220),
          child: Image.memory(image, fit: BoxFit.contain),
        ),
      ),
    ),
  );
}
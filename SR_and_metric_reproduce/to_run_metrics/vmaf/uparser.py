import csv
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path


# ====================================================================
# Pattern matching
# ====================================================================

def _file_matches_patterns(filename, patterns):
    if not patterns:
        return False
    name_lower = filename.lower()
    has_suffix = bool(Path(filename).suffix)
    for pat in patterns:
        if not pat:
            if not has_suffix:
                return True
        else:
            if name_lower.endswith(pat.lower()):
                return True
    return False


def _file_sig_key(filename):
    p = Path(filename)
    return p.suffix.lower() if p.suffix else filename.lower()


def replace_backticks(text):
    return text.replace('`', "'")


# ====================================================================
# Safe FS ops
# ====================================================================

def _safe_stat(path):
    try:
        return path.stat()
    except OSError:
        return None


def _safe_is_dir(path):
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_iterdir(path):
    try:
        return list(path.iterdir())
    except Exception:
        return []


# ====================================================================
# Timestamps & sorting
# ====================================================================

def _get_created_timestamp(stat_result):
    if stat_result is None:
        return None
    if hasattr(stat_result, 'st_birthtime'):
        return stat_result.st_birthtime
    return getattr(stat_result, 'st_ctime', None)


def get_file_timestamps(path):
    stat_result = _safe_stat(path)
    if stat_result is None:
        return None, None
    return (
        _get_created_timestamp(stat_result),
        getattr(stat_result, 'st_mtime', None),
    )


def format_timestamp(ts):
    if ts is None:
        return "N/A"
    try:
        return datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S')
    except (OverflowError, OSError, ValueError):
        return "N/A"


def format_file_time_suffix(path, show_time=True):
    if not show_time:
        return ""
    c, m = get_file_timestamps(path)
    return f" [создан: {format_timestamp(c)}, изменен: {format_timestamp(m)}]"


def sort_paths_by_time(paths, sort_by='modified', descending=True):
    sort_by = (sort_by or 'modified').lower()
    if sort_by not in {'created', 'modified'}:
        sort_by = 'modified'

    def key(path):
        c, m = get_file_timestamps(path)
        c = c if c is not None else 0.0
        m = m if m is not None else 0.0
        if sort_by == 'created':
            primary, secondary = c, m
        else:
            primary, secondary = m, c
        if descending:
            return (-primary, -secondary, path.name.lower())
        return (primary, secondary, path.name.lower())

    return sorted(paths, key=key)


# ====================================================================
# Path filtering
# ====================================================================

def is_system_hidden(path, script_path=None, output_path=None):
    try:
        resolved = path.resolve()
    except Exception:
        resolved = path
    if script_path is not None and resolved == script_path:
        return True
    if output_path is not None and resolved == output_path:
        return True
    if path.name.startswith('.'):
        return True
    return False


def is_in_hidden_list(path, hidden=None):
    if not hidden:
        return False
    hidden_set = set(hidden)
    if path.name in hidden_set:
        return True
    for part in path.parts:
        if part in hidden_set:
            return True
    return False


# ====================================================================
# CSV / TSV preview
# ====================================================================

def _extract_tabular_preview(text, max_rows=2, delimiter=None):
    try:
        if delimiter is None:
            sample = text[:4096]
            try:
                delimiter = csv.Sniffer().sniff(sample).delimiter
            except csv.Error:
                delimiter = ','

        reader = csv.reader(io.StringIO(text), delimiter=delimiter)
        header = next(reader, None)
        if header is None:
            return "# Empty content"

        data_rows = []
        total_rows = 0
        for row in reader:
            if total_rows < max_rows:
                data_rows.append(row)
            total_rows += 1

        result = [delimiter.join(header)]
        for row in data_rows:
            result.append(delimiter.join(row))

        remaining = total_rows - len(data_rows)
        if remaining > 0:
            result.append(
                f"# ... и еще {remaining} строк "
                f"(показаны только заголовок и {len(data_rows)} строки данных)"
            )
        return '\n'.join(result)
    except Exception as e:
        return f"Error reading tabular content: {e}"


def extract_csv_preview_from_text(text, max_rows=2):
    return _extract_tabular_preview(text, max_rows, delimiter=',')


def extract_tsv_preview_from_text(text, max_rows=2):
    return _extract_tabular_preview(text, max_rows, delimiter='\t')


# ====================================================================
# JSON preview
# ====================================================================

def _json_signature(value):
    if isinstance(value, dict):
        items = frozenset((k, _json_signature(v)) for k, v in value.items())
        return ('dict', items)
    if isinstance(value, list):
        return ('list', frozenset(_json_signature(v) for v in value))
    if isinstance(value, bool):
        return 'bool'
    if isinstance(value, (int, float)):
        return 'number'
    if isinstance(value, str):
        return 'string'
    if value is None:
        return 'null'
    return 'other'


def _json_hashable(value):
    if isinstance(value, dict):
        return ('dict', tuple(sorted(
            (k, _json_hashable(v)) for k, v in value.items()
        )))
    if isinstance(value, list):
        return ('list', tuple(_json_hashable(v) for v in value))
    if isinstance(value, bool):
        return ('bool', value)
    if isinstance(value, (int, float)):
        return ('num', value)
    if isinstance(value, str):
        return ('str', value)
    if value is None:
        return ('null',)
    return ('other', repr(value))


def _is_json_container(v):
    return isinstance(v, (dict, list))


def _unlimited(max_val):
    return max_val is None or max_val <= 0


def _collapse_json(value, max_dirs, max_files, consider_first, full_match_pruning=False):
    if isinstance(value, dict):
        return _collapse_json_dict(value, max_dirs, max_files, consider_first, full_match_pruning)
    if isinstance(value, list):
        return _collapse_json_list(value, max_dirs, max_files, consider_first, full_match_pruning)
    return value


def _json_place_dict(k, v, result, full_first, full_match_pruning,
                     max_dirs, max_files, consider_first):
    if full_match_pruning:
        full = _json_hashable(v)
        first = full_first.get(full)
        if first is not None:
            result[k] = f"... полностью совпадает с '{first}'"
            return
        full_first[full] = k
    result[k] = _collapse_json(
        v, max_dirs, max_files, consider_first, full_match_pruning
    )


def _json_place_list(v, result, full_first, full_match_pruning,
                     max_dirs, max_files, consider_first):
    if full_match_pruning:
        full = _json_hashable(v)
        first = full_first.get(full)
        if first is not None:
            result.append(f"... полностью совпадает с [{first}]")
            return
        full_first[full] = len(result)
    result.append(_collapse_json(
        v, max_dirs, max_files, consider_first, full_match_pruning
    ))


def _collapse_json_dict(d, max_dirs, max_files, consider_first, full_match_pruning=False):
    unlimited_d = _unlimited(max_dirs)
    unlimited_f = _unlimited(max_files)
    unlimited_consider = _unlimited(consider_first)

    result = {}
    sig_shown = {}
    sig_skipped = {}
    scalar_shown = 0
    scalar_skipped = []
    full_first = {}

    processed = 0
    consider_triggered = False
    consider_rem = 0
    total = len(d)

    for k, v in d.items():
        if not unlimited_consider and processed >= consider_first:
            remaining = total - processed
            if remaining > 1:
                consider_triggered = True
                consider_rem = remaining
                break
        processed += 1

        if _is_json_container(v):
            sig = _json_signature(v)
            shown = sig_shown.get(sig, 0)
            if unlimited_d or shown < max_dirs:
                _json_place_dict(k, v, result, full_first, full_match_pruning,
                                 max_dirs, max_files, consider_first)
                sig_shown[sig] = shown + 1
            else:
                sig_skipped.setdefault(sig, []).append((k, v))
        else:
            if unlimited_f or scalar_shown < max_files:
                result[k] = v
                scalar_shown += 1
            else:
                scalar_skipped.append((k, v))

    idx = 0
    for sig, items in sig_skipped.items():
        if len(items) == 1:
            k, v = items[0]
            _json_place_dict(k, v, result, full_first, full_match_pruning,
                             max_dirs, max_files, consider_first)
        elif len(items) >= 2:
            idx += 1
            result[f"__preview_collapsed_{idx}__"] = (
                f"... и еще {len(items)} похожих объектов"
            )

    if len(scalar_skipped) == 1:
        k, v = scalar_skipped[0]
        result[k] = v
    elif len(scalar_skipped) >= 2:
        result["__preview_collapsed_scalars__"] = (
            f"... и еще {len(scalar_skipped)} скалярных значений"
        )

    if consider_triggered:
        result["__preview_consider_exit__"] = (
            f"... и еще {consider_rem} элементов (json_consider_first)"
        )
    return result


def _collapse_json_list(lst, max_dirs, max_files, consider_first, full_match_pruning=False):
    unlimited_d = _unlimited(max_dirs)
    unlimited_f = _unlimited(max_files)
    unlimited_consider = _unlimited(consider_first)

    result = []
    sig_shown = {}
    sig_skipped = {}
    scalar_shown = 0
    scalar_skipped = []
    full_first = {}

    processed = 0
    consider_triggered = False
    consider_rem = 0
    total = len(lst)

    for v in lst:
        if not unlimited_consider and processed >= consider_first:
            remaining = total - processed
            if remaining > 1:
                consider_triggered = True
                consider_rem = remaining
                break
        processed += 1

        if _is_json_container(v):
            sig = _json_signature(v)
            shown = sig_shown.get(sig, 0)
            if unlimited_d or shown < max_dirs:
                _json_place_list(v, result, full_first, full_match_pruning,
                                 max_dirs, max_files, consider_first)
                sig_shown[sig] = shown + 1
            else:
                sig_skipped.setdefault(sig, []).append(v)
        else:
            if unlimited_f or scalar_shown < max_files:
                result.append(v)
                scalar_shown += 1
            else:
                scalar_skipped.append(v)

    for sig, items in sig_skipped.items():
        if len(items) == 1:
            _json_place_list(items[0], result, full_first, full_match_pruning,
                             max_dirs, max_files, consider_first)
        elif len(items) >= 2:
            result.append(f"... и еще {len(items)} похожих объектов")

    if len(scalar_skipped) == 1:
        result.append(scalar_skipped[0])
    elif len(scalar_skipped) >= 2:
        result.append(f"... и еще {len(scalar_skipped)} скалярных значений")

    if consider_triggered:
        result.append(f"... и еще {consider_rem} элементов (json_consider_first)")
    return result


def extract_json_preview_from_text(
    text, max_dirs=5, max_files=10, consider_first=None, full_match_pruning=False
):
    try:
        data = json.loads(text)
    except Exception as e:
        return f"Error parsing JSON: {e}"
    collapsed = _collapse_json(data, max_dirs, max_files, consider_first, full_match_pruning)
    try:
        return json.dumps(collapsed, ensure_ascii=False, indent=2)
    except Exception as e:
        return f"Error serializing collapsed JSON: {e}"


# ====================================================================
# Progress
# ====================================================================

class ProgressReporter:
    def __init__(self, enabled=True, interval=0.3, stream=None):
        self.enabled = enabled
        self.interval = interval
        self.stream = stream if stream is not None else sys.stderr
        self.count = 0
        self.last_time = time.time()
        self.last_line_len = 0

    def tick(self, label=""):
        if not self.enabled:
            return
        self.count += 1
        now = time.time()
        if now - self.last_time >= self.interval:
            self.last_time = now
            line = f"[{self.count}] {label}"
            if len(line) > 100:
                line = line[:97] + "..."
            clear = '\r' + ' ' * self.last_line_len + '\r'
            try:
                self.stream.write(clear + line)
                self.stream.flush()
            except Exception:
                pass
            self.last_line_len = len(line)

    def finish(self, message=""):
        if not self.enabled:
            return
        clear = '\r' + ' ' * self.last_line_len + '\r'
        final = message or f"[done, processed {self.count} items]"
        try:
            self.stream.write(clear + final + "\n")
            self.stream.flush()
        except Exception:
            pass


# ====================================================================
# File reading
# ====================================================================

def read_text_with_fallback(path, encodings=('utf-8', 'cp1251')):
    last = None
    for enc in encodings:
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError as e:
            last = e
    if last is not None:
        raise last
    raise UnicodeDecodeError("unknown", b"", 0, 1, "No suitable encoding found")


# ====================================================================
# Scan config
# ====================================================================

def _sanitize_positive_int(value):
    if isinstance(value, bool):
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


class ScanConfig:
    def __init__(
        self,
        extensions,
        collapsable_extensions=None,
        hidden=None,
        script_path=None,
        output_path=None,
        max_dirs=None,
        max_files=None,
        consider_first=None,
        preserve_big=None,
        show_time=True,
        full_match_pruning=False,
        sort_by='modified',
        sort_desc=True,
        csv_preview=False,
        tsv_preview=False,
        json_preview=False,
        json_max_dirs=5,
        json_max_files=10,
        json_consider_first=None,
        progress=None,
    ):
        self.extensions = set(extensions) if extensions else set()
        self.collapsable_extensions = set(collapsable_extensions or ())
        self.dump_extensions = self.extensions | self.collapsable_extensions
        self.hidden = list(hidden or [])
        self.script_path = script_path
        self.output_path = output_path
        self.max_dirs = max_dirs
        self.max_files = max_files
        self.consider_first = _sanitize_positive_int(consider_first)
        self.preserve_big = _sanitize_positive_int(preserve_big)
        self.show_time = show_time
        self.full_match_pruning = full_match_pruning
        self.sort_by = sort_by
        self.sort_desc = sort_desc
        self.csv_preview = csv_preview
        self.tsv_preview = tsv_preview
        self.json_preview = json_preview
        self.json_max_dirs = json_max_dirs
        self.json_max_files = json_max_files
        self.json_consider_first = _sanitize_positive_int(json_consider_first)
        self.progress = progress or ProgressReporter(enabled=False)

        self.folder_info_cache = {}
        self.classification_cache = {}

    def max_dirs_unlimited(self):
        return _unlimited(self.max_dirs)

    def max_files_unlimited(self):
        return _unlimited(self.max_files)

    def consider_first_unlimited(self):
        return self.consider_first is None


# ====================================================================
# Signatures & eligibility
# ====================================================================

def compute_folder_info(path, inside_hidden, config):
    """
    Возвращает (signature, eligible, full_struct, element_count).

    element_count: ТОЧНОЕ рекурсивное число элементов в поддереве
                   (каждый файл = 1, каждая dir = 1 + её содержимое).
                   consider_first НЕ влияет на подсчёт — мы всё
                   равно рекурсивно iterdir'им (без чтения файлов).

    signature / full_struct: используют только первые consider_first
                             элементов (как раньше).

    eligible: учитывает ВСЕ элементы (чтобы расширения/hidden ловили
              совпадения за пределами sig-окна) и наследует ineligible
              от любых видимых детей. preserve_big выключает eligible,
              если element_count >= порога.
    """
    key = (str(path), inside_hidden)
    cached = config.folder_info_cache.get(key)
    if cached is not None:
        return cached

    config.progress.tick(f"analyze: {path.name}")

    raw_items = _safe_iterdir(path)
    visible_all = sorted(
        (
            item for item in raw_items
            if not is_system_hidden(item, config.script_path, config.output_path)
        ),
        key=lambda p: p.name,
    )

    if config.consider_first is None:
        sig_cap = len(visible_all)
    else:
        sig_cap = min(len(visible_all), config.consider_first)

    elements = set()
    full_elements = [] if config.full_match_pruning else None
    eligible = True
    element_count = 0

    for idx, item in enumerate(visible_all):
        child_inside_hidden = inside_hidden or is_in_hidden_list(item, config.hidden)
        in_sig = idx < sig_cap

        if _safe_is_dir(item):
            sub_sig, sub_elig, sub_full, sub_count = compute_folder_info(
                item, child_inside_hidden, config
            )
            element_count += 1 + sub_count
            if not sub_elig:
                eligible = False
            if in_sig:
                elements.add(('dir', sub_sig))
                if full_elements is not None:
                    full_elements.append(('dir', item.name, sub_full))
        else:
            element_count += 1
            if not child_inside_hidden and _file_matches_patterns(item.name, config.extensions):
                eligible = False
            if in_sig:
                sig_key = _file_sig_key(item.name)
                elements.add(('file', sig_key))
                if full_elements is not None:
                    full_elements.append(('file', item.name))

    if config.preserve_big is not None and element_count >= config.preserve_big:
        eligible = False

    if full_elements is not None:
        full_elements.sort(key=lambda e: (e[0], e[1]))
        full_struct = tuple(full_elements)
    else:
        full_struct = None

    result = (frozenset(elements), eligible, full_struct, element_count)
    config.folder_info_cache[key] = result
    return result


def describe_signature(sig, _max_length=200):
    if sig is None:
        return "∅"
    if not isinstance(sig, frozenset):
        return str(sig)
    if not sig:
        return "empty"

    parts = []
    for elem in sig:
        if isinstance(elem, tuple) and len(elem) == 2:
            kind, sub = elem
            if kind == 'file':
                parts.append(sub if sub else '<no ext>')
            elif kind == 'dir':
                parts.append(f"{{{describe_signature(sub, _max_length)}}}/")
            else:
                parts.append(str(elem))
        else:
            parts.append(str(elem))
    result = ', '.join(sorted(parts))
    if len(result) > _max_length:
        result = result[:_max_length - 3] + "..."
    return result


def _format_file_sig(sig):
    if not sig:
        return "<без расширения>"
    return sig


# ====================================================================
# Classification
# ====================================================================

def classify_directory(path, inside_hidden, config):
    key = (str(path), inside_hidden)
    cached = config.classification_cache.get(key)
    if cached is not None:
        return cached

    items = _safe_iterdir(path)
    dirs = []
    files = []
    for item in items:
        if is_system_hidden(item, config.script_path, config.output_path):
            continue
        if _safe_is_dir(item):
            dirs.append(item)
        else:
            files.append(item)

    dirs = sort_paths_by_time(dirs, config.sort_by, config.sort_desc)
    files = sort_paths_by_time(files, config.sort_by, config.sort_desc)

    entries = []
    consider_triggered = False
    consider_rem = 0
    processed = 0
    unlimited_consider = config.consider_first_unlimited()

    # ---- Dirs ----
    sig_shown = {}
    sig_skipped = {}
    sig_order = []
    full_struct_first = {}
    unlimited_d = config.max_dirs_unlimited()

    def _place_dir(d, full_struct):
        if config.full_match_pruning:
            first = full_struct_first.get(full_struct)
            if first is not None:
                entries.append(('dir_match', (d, first)))
                return
            full_struct_first[full_struct] = d
        entries.append(('dir', d))

    for i, d in enumerate(dirs):
        if not unlimited_consider and processed >= config.consider_first:
            remaining = (len(dirs) - i) + len(files)
            if remaining > 1:
                consider_triggered = True
                consider_rem = remaining
                break

        config.progress.tick(f"scan: {d.name}")
        processed += 1

        child_inside_hidden = inside_hidden or is_in_hidden_list(d, config.hidden)
        sig, eligible, full_struct, _ = compute_folder_info(
            d, child_inside_hidden, config
        )

        if not eligible:
            entries.append(('dir', d))
            continue

        shown = sig_shown.get(sig, 0)
        if unlimited_d or shown < config.max_dirs:
            _place_dir(d, full_struct)
            sig_shown[sig] = shown + 1
            if sig not in sig_order:
                sig_order.append(sig)
        else:
            sig_skipped.setdefault(sig, []).append((d, full_struct))

    sig_emit_order = list(sig_order)
    for sig in sig_skipped:
        if sig not in sig_order:
            sig_emit_order.append(sig)
    for sig in sig_emit_order:
        skipped = sig_skipped.get(sig, [])
        if len(skipped) == 1:
            d, full_struct = skipped[0]
            _place_dir(d, full_struct)
        elif len(skipped) >= 2:
            entries.append(('collapsed_dirs', (sig, len(skipped))))

    # ---- Files ----
    if not consider_triggered:
        unlimited_f = config.max_files_unlimited()
        file_sig_shown = {}
        file_sig_skipped = {}
        file_sig_order = []

        for i, f in enumerate(files):
            if not unlimited_consider and processed >= config.consider_first:
                remaining = len(files) - i
                if remaining > 1:
                    consider_triggered = True
                    consider_rem = remaining
                    break

            config.progress.tick(f"scan: {f.name}")
            processed += 1

            if _file_matches_patterns(f.name, config.extensions):
                entries.append(('file', f))
                continue

            fsig = _file_sig_key(f.name)
            shown = file_sig_shown.get(fsig, 0)

            if unlimited_f or shown < config.max_files:
                entries.append(('file', f))
                file_sig_shown[fsig] = shown + 1
                if fsig not in file_sig_order:
                    file_sig_order.append(fsig)
            else:
                file_sig_skipped.setdefault(fsig, []).append(f)

        fsig_emit_order = list(file_sig_order)
        for fsig in file_sig_skipped:
            if fsig not in file_sig_order:
                fsig_emit_order.append(fsig)
        for fsig in fsig_emit_order:
            skipped = file_sig_skipped.get(fsig, [])
            if len(skipped) == 1:
                entries.append(('file', skipped[0]))
            elif len(skipped) >= 2:
                entries.append(('collapsed_files', (fsig, len(skipped))))

    if consider_triggered:
        entries.append(('consider_exit', consider_rem))

    config.classification_cache[key] = entries
    return entries


# ====================================================================
# Tree printing
# ====================================================================

def _format_dir_annotation(count, matched_name, config):
    """
    Аннотация ' # [...]' или пустая строка.
    count показывается только если он достиг preserve_big порога.
    Без тильды — счёт точный.
    """
    parts = []
    if config.preserve_big is not None and count >= config.preserve_big:
        parts.append(f"{count} элементов")
    if matched_name is not None:
        parts.append(f"полностью совпадает с {matched_name}/")
    if parts:
        return f"  # [{', '.join(parts)}]"
    return ""


def print_tree(path, out, config, inside_hidden=False, indent="", is_root=True):
    if is_root:
        try:
            root_name = path.resolve().name or path.name or str(path)
        except Exception:
            root_name = path.name or str(path)
        out.write(f"{root_name}/\n")
        indent = "  "

    entries = classify_directory(path, inside_hidden, config)

    for idx, (kind, payload) in enumerate(entries):
        is_last = (idx == len(entries) - 1)
        prefix = '└── ' if is_last else '├── '
        next_indent = indent + ('    ' if is_last else '│   ')

        if kind == 'dir':
            item = payload
            child_hidden = inside_hidden or is_in_hidden_list(item, config.hidden)
            info = compute_folder_info(item, child_hidden, config)
            count = info[3]
            annotation = _format_dir_annotation(count, None, config)
            out.write(f"{indent}{prefix}{item.name}/{annotation}\n")
            print_tree(
                item, out, config,
                inside_hidden=child_hidden,
                indent=next_indent, is_root=False,
            )
        elif kind == 'dir_match':
            item, matched = payload
            child_hidden = inside_hidden or is_in_hidden_list(item, config.hidden)
            info = compute_folder_info(item, child_hidden, config)
            count = info[3]
            annotation = _format_dir_annotation(count, matched.name, config)
            out.write(f"{indent}{prefix}{item.name}/{annotation}\n")
        elif kind == 'file':
            item = payload
            suffix = format_file_time_suffix(item, config.show_time)
            out.write(f"{indent}{prefix}{item.name}{suffix}\n")
        elif kind == 'collapsed_dirs':
            sig, count = payload
            desc = describe_signature(sig)
            out.write(
                f"{indent}{prefix}... и еще {count} директорий "
                f"с сигнатурой [{desc}]\n"
            )
        elif kind == 'collapsed_files':
            fsig, count = payload
            out.write(
                f"{indent}{prefix}... и еще {count} файлов "
                f"с сигнатурой '{_format_file_sig(fsig)}'\n"
            )
        elif kind == 'consider_exit':
            count = payload
            out.write(
                f"{indent}{prefix}... и еще ~{count} элементов "
                f"(сработал consider_first)\n"
            )


# ====================================================================
# Content writing
# ====================================================================

def _write_file_content(path, out, config, root_path):
    ext = path.suffix.lower() if path.suffix else ''
    try:
        rel = path.relative_to(root_path)
    except Exception:
        rel = path
    suffix = format_file_time_suffix(path, config.show_time)

    out.write(f"## {rel.as_posix()}{suffix}\n\n```\n")

    try:
        text = read_text_with_fallback(path)

        if config.csv_preview and ext == '.csv':
            content = extract_csv_preview_from_text(text, 2)
        elif config.tsv_preview and ext == '.tsv':
            content = extract_tsv_preview_from_text(text, 2)
        elif config.json_preview and ext == '.json':
            content = extract_json_preview_from_text(
                text,
                config.json_max_dirs,
                config.json_max_files,
                config.json_consider_first,
                config.full_match_pruning,
            )
        else:
            content = text

        content = replace_backticks(content)
        out.write(content)
    except Exception as e:
        out.write(f"Error reading file: {e}")

    out.write("\n```\n\n")


def walk_and_write_content(path, out, config, root_path, inside_hidden=False):
    entries = classify_directory(path, inside_hidden, config)

    for kind, payload in entries:
        if kind == 'dir':
            child_hidden = inside_hidden or is_in_hidden_list(payload, config.hidden)
            walk_and_write_content(payload, out, config, root_path, child_hidden)
        elif kind == 'file':
            item = payload
            if inside_hidden or is_in_hidden_list(item, config.hidden):
                continue
            if _file_matches_patterns(item.name, config.dump_extensions):
                config.progress.tick(f"content: {item.name}")
                _write_file_content(item, out, config, root_path)


# ====================================================================
# Entry point
# ====================================================================

def scan_and_write(
    root_dir,
    output_file,
    extensions,
    collapsable_extensions=None,
    hidden=None,
    csv_preview=False,
    tsv_preview=False,
    json_preview=False,
    json_max_dirs=5,
    json_max_files=10,
    json_consider_first=None,
    max_dirs=None,
    max_files=None,
    consider_first=None,
    preserve_big=None,
    show_time=True,
    full_match_pruning=False,
    sort_by='modified',
    sort_desc=True,
    show_progress=True,
):
    """
    preserve_big (int | None): порог числа элементов.
      element_count считается ТОЧНО (рекурсивный обход iterdir),
      независимо от consider_first. Если count >= preserve_big,
      папка становится eligible=False. Распространение на предков
      автоматическое: родительский count включает count потомков.
    """
    root_path = Path(root_dir).resolve()

    try:
        script_path = Path(__file__).resolve()
    except NameError:
        script_path = None

    output_path = Path(output_file).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    progress = ProgressReporter(enabled=show_progress)

    config = ScanConfig(
        extensions=extensions,
        collapsable_extensions=collapsable_extensions,
        hidden=hidden,
        script_path=script_path,
        output_path=output_path,
        max_dirs=max_dirs,
        max_files=max_files,
        consider_first=consider_first,
        preserve_big=preserve_big,
        show_time=show_time,
        full_match_pruning=full_match_pruning,
        sort_by=sort_by,
        sort_desc=sort_desc,
        csv_preview=csv_preview,
        tsv_preview=tsv_preview,
        json_preview=json_preview,
        json_max_dirs=json_max_dirs,
        json_max_files=json_max_files,
        json_consider_first=json_consider_first,
        progress=progress,
    )

    try:
        with output_path.open('w', encoding='utf-8') as out:
            out.write("# Directory Structure\n\n")
            print_tree(root_path, out, config, inside_hidden=False, is_root=True)
            out.write("\n\n# File Contents\n\n")
            walk_and_write_content(root_path, out, config, root_path, inside_hidden=False)
    finally:
        progress.finish(f"Готово. Результат: {output_path}")


# ====================================================================
# Пример
# ====================================================================

if __name__ == "__main__":
    scan_and_write(
        root_dir='.',
        output_file="code.txt",
        extensions={'',  '.py', '.sh', '.json', '.yaml', '.dockerignore', '.md', 'Dockerfile', '.txt'},
        collapsable_extensions={},
        hidden=["libvmaf", "matlab", "test", "tools", "dataset", "third_party", "model", "core"],
        csv_preview=True,
        tsv_preview=True,
        json_preview=True,
        json_max_dirs=1,
        json_max_files=1,
        json_consider_first=20,
        max_dirs=1,
        max_files=1,
        consider_first=50,
        preserve_big=100,
        show_time=False,
        full_match_pruning=True,
        sort_by='modified',
        sort_desc=True,
        show_progress=True,
    )
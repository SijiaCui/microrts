"""Lossless packed storage for runs/<exp>/ directories.

Packs per-game run.log, configs.yaml, and replay.html files into per-experiment
deterministic XZ-compressed JSONL archives, and compresses completed experience
pools (*.jsonl -> *.jsonl.xz):

  runs/<exp>/
    logs.jsonl.xz      # 100% byte-for-byte lossless configs.yaml + run.log (step-RLE)
    replays.jsonl.xz   # 100% byte-for-byte lossless replay.html (unit-delta frames)
    experience/*.jsonl.xz

Every archive is verified bit-for-bit against the source files before any raw
per-game folder is removed, and every original file can be reconstructed
byte-for-byte with `unpack`.

CLI usage:
  python -m benchmark.pack_runs pack runs/<exp> [runs/<exp2> ...] [--all] [--keep-raw]
  python -m benchmark.pack_runs unpack runs/<exp> [--match M] [--run R] [--out DIR]
  python -m benchmark.pack_runs cat runs/<exp> <match>/<run>
  python -m benchmark.pack_runs verify runs/<exp> [...] [--all]
"""
import argparse
import base64
import csv
import json
import lzma
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Iterator, List, Optional, Tuple

import yaml

LOGS_ARCHIVE = "logs.jsonl.xz"
REPLAYS_ARCHIVE = "replays.jsonl.xz"

_STEP_HDR_RE = re.compile(r"^-{20} step-(\d+) -{20}\n", re.M)
_REPLAY_DATA_RE = re.compile(r"const DATA = (\{.*?\});\n", re.S)

_TYPE_TO_ID = {
    "base": 0,
    "barrack": 1,
    "worker": 2,
    "light": 3,
    "heavy": 4,
    "ranged": 5,
}
_ID_TO_TYPE = {v: k for k, v in _TYPE_TO_ID.items()}

_ACT_TO_ID = {
    "noop": 0,
    "move": 1,
    "harvest": 2,
    "return": 3,
    "produce": 4,
    "attack": 5,
}
_ID_TO_ACT = {v: k for k, v in _ACT_TO_ID.items()}

_CONTROL_PREFIXES = ("@@S ", "@@R ", "@@D ")


# ---------------------------------------------------------------------------
# 100% byte-for-byte lossless run.log encoder / decoder (step-RLE + line delta)
# ---------------------------------------------------------------------------


def _escape_lines(lines: List[str]) -> List[str]:
    """Bijective escaping: lines starting with '@@' gain one leading '@'."""
    return [("@" + l if l.startswith("@@") else l) for l in lines]


def _unescape_lines(lines: List[str]) -> List[str]:
    """Inverse of _escape_lines: lines starting with '@@@' lose one leading '@'."""
    return [(l[1:] if l.startswith("@@@") else l) for l in lines]


def encode_log_lossless(text: str) -> Tuple[str, str]:
    """Encode run.log losslessly using consecutive-step RLE + prefix/suffix line delta.

    Returns (encoding_tag, encoded_text) where encoding_tag is "rle1" or "raw".
    """
    matches = list(_STEP_HDR_RE.finditer(text))
    if not matches:
        return "raw", text

    preamble = text[: matches[0].start()]
    out: List[str] = _escape_lines(preamble.splitlines(True)) if preamble else []
    if out and not out[-1].endswith("\n"):
        # Unlikely (regex requires ^), fall back to raw for safety
        return "raw", text

    prev_lines: Optional[List[str]] = None
    run_start: Optional[int] = None
    run_end: Optional[int] = None
    pending_block: Optional[str] = None

    def flush_same() -> None:
        nonlocal run_start, run_end, pending_block
        if pending_block is not None:
            if run_start == run_end:
                out.append(f"@@S {run_start}\n{pending_block}")
            else:
                out.append(f"@@R {run_start} {run_end}\n{pending_block}")
            pending_block = None

    for i, m in enumerate(matches):
        step = int(m.group(1))
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : body_end]
        safe_lines = _escape_lines(body.splitlines(True))

        if (
            prev_lines is not None
            and safe_lines == prev_lines
            and pending_block is not None
            and step == run_end + 1
        ):
            run_end = step
            continue

        flush_same()

        if prev_lines is not None:
            pref = 0
            lim = min(len(prev_lines), len(safe_lines))
            while pref < lim and prev_lines[pref] == safe_lines[pref]:
                pref += 1
            suff = 0
            while (
                suff < lim - pref
                and prev_lines[len(prev_lines) - 1 - suff]
                == safe_lines[len(safe_lines) - 1 - suff]
            ):
                suff += 1
            if pref >= 2 or suff >= 2:
                mid = "".join(safe_lines[pref : len(safe_lines) - suff])
                out.append(f"@@D {step} {pref} {suff}\n{mid}")
                prev_lines = safe_lines
                continue

        pending_block = "".join(safe_lines)
        run_start = run_end = step
        prev_lines = safe_lines

    flush_same()
    return "rle1", "".join(out)


def decode_log_lossless(encoded: str, enc: str = "rle1") -> str:
    """Inverse of encode_log_lossless: restores the exact original run.log text."""
    if enc == "raw":
        return encoded
    if enc != "rle1":
        raise ValueError(f"Unsupported log encoding: {enc!r}")

    lines = encoded.splitlines(True)
    out: List[str] = []
    prev_lines: List[str] = []
    i = 0
    n = len(lines)

    # Preamble before first control header
    preamble_lines: List[str] = []
    while i < n and not lines[i].startswith(_CONTROL_PREFIXES):
        preamble_lines.append(lines[i])
        i += 1
    if preamble_lines:
        out.extend(_unescape_lines(preamble_lines))

    while i < n:
        hdr = lines[i]
        i += 1
        body_lines: List[str] = []
        while i < n and not lines[i].startswith(_CONTROL_PREFIXES):
            body_lines.append(lines[i])
            i += 1

        if hdr.startswith("@@S "):
            step = int(hdr[4:].strip())
            cur_lines = body_lines
            raw = "".join(_unescape_lines(cur_lines))
            out.append(f"-------------------- step-{step} --------------------\n{raw}")
            prev_lines = cur_lines
        elif hdr.startswith("@@R "):
            a_str, b_str = hdr[4:].strip().split()
            a, b = int(a_str), int(b_str)
            cur_lines = body_lines
            raw = "".join(_unescape_lines(cur_lines))
            for s in range(a, b + 1):
                out.append(f"-------------------- step-{s} --------------------\n{raw}")
            prev_lines = cur_lines
        elif hdr.startswith("@@D "):
            s_str, pref_str, suff_str = hdr[4:].strip().split()
            step, pref, suff = int(s_str), int(pref_str), int(suff_str)
            tail = prev_lines[len(prev_lines) - suff :] if suff else []
            cur_lines = prev_lines[:pref] + body_lines + tail
            raw = "".join(_unescape_lines(cur_lines))
            out.append(f"-------------------- step-{step} --------------------\n{raw}")
            prev_lines = cur_lines
        else:
            raise ValueError(f"Unexpected control header in rle1 stream: {hdr!r}")

    return "".join(out)


def decode_log_record_bytes(record: dict) -> bytes:
    """Decode a packed log record back to exact original run.log bytes."""
    enc = record.get("enc", "rle1")
    if enc == "raw_b64":
        return base64.b64decode(record["log"].encode("ascii"))
    return decode_log_lossless(record["log"], enc).encode("utf-8")


def decode_log_record_text(record: dict) -> str:
    """Decode a packed log record back to run.log str."""
    enc = record.get("enc", "rle1")
    if enc == "raw_b64":
        return base64.b64decode(record["log"].encode("ascii")).decode("utf-8", errors="replace")
    return decode_log_lossless(record["log"], enc)


def encode_log_bytes(raw_bytes: bytes) -> Tuple[str, str]:
    """Encode raw run.log bytes into (enc, payload), verified byte-for-byte."""
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return "raw_b64", base64.b64encode(raw_bytes).decode("ascii")
    enc, payload = encode_log_lossless(text)
    if enc == "rle1" and decode_log_lossless(payload, enc) != text:
        return "raw", text
    return enc, payload


# ---------------------------------------------------------------------------
# 100% byte-for-byte lossless replay.html encoder / decoder (unit-delta frames)
# ---------------------------------------------------------------------------


def encode_replay_delta(data: dict) -> dict:
    """Encode replay DATA dict using unchanged-frame elision + unit-level deltas.

    Assumes contiguous integer steps t = t0, t0+1, ..., last_t and units ordered
    by (owner, row, col) (verified on pack; falls back to raw payload if violated).
    """
    frames = data.get("frames", [])
    compact_frames = []
    prev_res = None
    prev_m = None
    prev_u = None

    for fr in frames:
        t = fr["t"]
        res = fr["res"]
        m = fr["m"]
        u = [
            [
                x[0],
                _TYPE_TO_ID.get(x[1], x[1]),
                x[2],
                x[3],
                x[4],
                x[5],
                _ACT_TO_ID.get(x[6], x[6]),
            ]
            for x in fr["u"]
        ]
        if res == prev_res and m == prev_m and u == prev_u:
            continue

        rec: list = [t]
        mask = 0
        fields = []
        if res != prev_res:
            mask |= 1
            fields.append(res)
            prev_res = res
        if m != prev_m:
            mask |= 2
            fields.append(m)
            prev_m = m
        if u != prev_u:
            mask |= 4
            if prev_u is None:
                fields.append(u)
            else:
                prev_set = {tuple(x) for x in prev_u}
                cur_set = {tuple(x) for x in u}
                rem = [x for x in prev_u if tuple(x) not in cur_set]
                add = [x for x in u if tuple(x) not in prev_set]
                if len(rem) + len(add) < len(u):
                    mask |= 8
                    fields.append([rem, add])
                else:
                    fields.append(u)
            prev_u = u
        rec.append(mask)
        rec.extend(fields)
        compact_frames.append(rec)

    return {
        "meta": data.get("meta", {}),
        "t0": frames[0]["t"] if frames else 0,
        "last_t": frames[-1]["t"] if frames else -1,
        "frames": compact_frames,
        "llm": data.get("llm", []),
    }


def decode_replay_delta(encoded: dict) -> dict:
    """Inverse of encode_replay_delta: reconstructs the full DATA dict."""
    compact_frames = encoded.get("frames", [])
    last_t = encoded.get("last_t", -1)
    if not compact_frames or last_t < 0:
        return {
            "meta": encoded.get("meta", {}),
            "frames": [],
            "llm": encoded.get("llm", []),
        }

    # Build sparse timeline of changed states
    keyframes: List[Tuple[int, list, list, list]] = []
    cur_res: list = []
    cur_m: list = []
    cur_u: list = []

    for rec in compact_frames:
        t = rec[0]
        mask = rec[1]
        pos = 2
        if mask & 1:
            cur_res = rec[pos]
            pos += 1
        if mask & 2:
            cur_m = rec[pos]
            pos += 1
        if mask & 4:
            if mask & 8:
                rem, add = rec[pos]
                rem_set = {tuple(x) for x in rem}
                cur_u = [x for x in cur_u if tuple(x) not in rem_set] + add
                cur_u.sort(key=lambda x: (x[0], x[2], x[3]))
            else:
                cur_u = rec[pos]
            pos += 1
        u_expanded = [
            [
                x[0],
                _ID_TO_TYPE.get(x[1], x[1]),
                x[2],
                x[3],
                x[4],
                x[5],
                _ID_TO_ACT.get(x[6], x[6]),
            ]
            for x in cur_u
        ]
        keyframes.append((t, cur_res, cur_m, u_expanded))

    frames = []
    for idx, (t_start, res, m, u_expanded) in enumerate(keyframes):
        t_end = keyframes[idx + 1][0] - 1 if idx + 1 < len(keyframes) else last_t
        for t in range(t_start, t_end + 1):
            frames.append({"t": t, "res": res, "m": m, "u": u_expanded})

    return {
        "meta": encoded.get("meta", {}),
        "frames": frames,
        "llm": encoded.get("llm", []),
    }


def render_replay_html(record: dict) -> str:
    """Reconstruct exact replay.html string from a packed replay record."""
    from benchmark.replay import _HTML_TEMPLATE

    tpl = record.get("tpl", _HTML_TEMPLATE)
    if "raw_payload" in record:
        payload = record["raw_payload"]
    else:
        data = decode_replay_delta(record["d"])
        payload = json.dumps(
            data, ensure_ascii=False, separators=(",", ":")
        ).replace("</", "<\\/")
    return tpl.replace("__REPLAY_DATA__", payload)


def encode_replay_html(html_text: str, match: str, run: str) -> dict:
    """Encode a replay.html string into a verified 100% bit-exact packed record."""
    from benchmark.replay import _HTML_TEMPLATE

    m = _REPLAY_DATA_RE.search(html_text)
    if not m:
        return {"v": 1, "match": match, "run": run, "raw_html": html_text}

    raw_payload = m.group(1)
    tpl = html_text[: m.start(1)] + "__REPLAY_DATA__" + html_text[m.end(1) :]
    rec: dict = {"v": 1, "match": match, "run": run}
    if tpl != _HTML_TEMPLATE:
        rec["tpl"] = tpl

    try:
        # Unescape JS </ escape used by ReplayRecorder.save
        data = json.loads(raw_payload.replace("<\\/", "</"))
        rec["d"] = encode_replay_delta(data)
        if render_replay_html(rec) == html_text:
            return rec
    except Exception:
        pass

    # Lossless fallback if frame timestamps or unit ordering are non-standard
    rec.pop("d", None)
    rec["raw_payload"] = raw_payload
    assert render_replay_html(rec) == html_text
    return rec


def decode_replay_record_html(record: dict) -> str:
    """Decode any packed replay record back to exact replay.html text."""
    if "raw_html" in record:
        return record["raw_html"]
    return render_replay_html(record)


# ---------------------------------------------------------------------------
# Helpers: sorting, atomic XZ writing, reading packed records
# ---------------------------------------------------------------------------


def _run_sort_key(match: str, run: str) -> Tuple[str, str, int, str]:
    """Deterministic sort key grouping same matchup & map in numeric round order."""
    map_name, sep, tail = run.rpartition("_")
    if sep and tail.isdigit():
        return (match, map_name, int(tail), run)
    return (match, run, 0, run)


def _write_jsonl_xz_atomic(path: str, records: List[dict], preset: int = 6) -> None:
    """Write sorted JSONL records to an XZ file atomically and deterministically.

    Preserves dict insertion order (Python 3.7+) so nested replay meta/llm dicts
    round-trip byte-for-byte identically.
    """
    payload = "".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
        for r in records
    ).encode("utf-8")
    compressed = lzma.compress(payload, format=lzma.FORMAT_XZ, preset=preset)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "wb") as f:
            f.write(compressed)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def iter_packed_logs(runs_dir: str) -> Iterator[dict]:
    """Yield every packed log record from runs_dir/logs.jsonl.xz (if present)."""
    path = os.path.join(runs_dir, LOGS_ARCHIVE)
    if not os.path.exists(path):
        return
    with lzma.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def iter_packed_replays(runs_dir: str) -> Iterator[dict]:
    """Yield every packed replay record from runs_dir/replays.jsonl.xz (if present)."""
    path = os.path.join(runs_dir, REPLAYS_ARCHIVE)
    if not os.path.exists(path):
        return
    with lzma.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_packed_log(runs_dir: str, match: str, run: str) -> Optional[dict]:
    """Return the packed log record for (match, run), or None."""
    for rec in iter_packed_logs(runs_dir):
        if rec["match"] == match and rec["run"] == run:
            return rec
    return None


def read_packed_replay(runs_dir: str, match: str, run: str) -> Optional[dict]:
    """Return the packed replay record for (match, run), or None."""
    for rec in iter_packed_replays(runs_dir):
        if rec["match"] == match and rec["run"] == run:
            return rec
    return None


def list_packed_rounds(runs_dir: str, match: str, map_name: str) -> List[int]:
    """Return round indices already stored in runs_dir for (match, map_name).

    Checks results.csv first (O(1) fast path), then logs.jsonl.xz if results.csv
    does not exist yet. Used by make_run_dir to avoid colliding with packed rounds.
    """
    rounds: List[int] = []
    csv_path = os.path.join(runs_dir, "results.csv")
    if os.path.exists(csv_path):
        try:
            with open(csv_path, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("match") == match and row.get("map") == map_name:
                        r = row.get("round", "")
                        if r.isdigit():
                            rounds.append(int(r))
        except OSError:
            pass
    if rounds or not os.path.exists(os.path.join(runs_dir, LOGS_ARCHIVE)):
        return rounds
    prefix = f"{map_name}_"
    for rec in iter_packed_logs(runs_dir):
        if rec["match"] == match and rec["run"].startswith(prefix):
            tail = rec["run"][len(prefix) :]
            if tail.isdigit():
                rounds.append(int(tail))
    return rounds


def _extract_quick_summary(log_text: str, configs_text: Optional[str]) -> dict:
    """Lightweight pre-parsed metadata stored inside each logs.jsonl.xz record."""
    batch = None
    if configs_text:
        try:
            cfg = yaml.safe_load(configs_text)
            if isinstance(cfg, dict):
                batch = cfg.get("batch")
        except yaml.YAMLError:
            pass
    recalled = log_text.count("Recalled ")
    direct_copy = log_text.count("Hybrid gate: direct copy")
    llm_errors = log_text.count("LLM response error")
    return {
        "batch": batch,
        "llm_errors": llm_errors,
        "recalled": recalled,
        "direct_copy": direct_copy,
    }


def _iter_unpacked_game_dirs(runs_dir: str) -> Iterator[Tuple[str, str, str]]:
    """Yield (match, run, run_dir) for every unpacked game folder in runs_dir."""
    if not os.path.isdir(runs_dir):
        return
    for match in sorted(os.listdir(runs_dir)):
        match_dir = os.path.join(runs_dir, match)
        if not os.path.isdir(match_dir) or "_vs_" not in match:
            continue
        for run in sorted(os.listdir(match_dir)):
            run_dir = os.path.join(match_dir, run)
            if not os.path.isdir(run_dir):
                continue
            if any(
                os.path.exists(os.path.join(run_dir, name))
                for name in ("run.log", "configs.yaml", "replay.html")
            ):
                yield match, run, run_dir


def _is_completed_game(run_dir: str) -> bool:
    """True if run_dir/run.log exists and contains a 'Game over' result."""
    log_path = os.path.join(run_dir, "run.log")
    if not os.path.exists(log_path):
        return False
    size = os.path.getsize(log_path)
    with open(log_path, "rb") as f:
        f.seek(max(0, size - 4096))
        tail = f.read().decode("utf-8", errors="replace")
    if "Game over" in tail:
        return True
    if size > 4096:
        with open(log_path, "rb") as f:
            return b"Game over" in f.read()
    return False


# ---------------------------------------------------------------------------
# Pack / Unpack / Verify experiment
# ---------------------------------------------------------------------------


def compress_experience_pools(
    runs_dir: str, *, remove_raw: bool = True, verify: bool = True, preset: int = 3
) -> dict:
    """Compress runs_dir/experience/*.jsonl -> *.jsonl.xz losslessly."""
    exp_dir = os.path.join(runs_dir, "experience")
    stats = {"pools": 0, "raw_bytes": 0, "packed_bytes": 0}
    if not os.path.isdir(exp_dir):
        return stats
    for name in sorted(os.listdir(exp_dir)):
        if not name.endswith(".jsonl"):
            continue
        src = os.path.join(exp_dir, name)
        dst = src + ".xz"
        raw = open(src, "rb").read()
        comp = lzma.compress(raw, format=lzma.FORMAT_XZ, preset=preset)
        if verify and lzma.decompress(comp) != raw:
            raise RuntimeError(f"Experience pool roundtrip verification failed: {src}")
        tmp = f"{dst}.tmp.{os.getpid()}"
        with open(tmp, "wb") as f:
            f.write(comp)
        os.replace(tmp, dst)
        if remove_raw:
            os.remove(src)
        stats["pools"] += 1
        stats["raw_bytes"] += len(raw)
        stats["packed_bytes"] += len(comp)
    return stats


def pack_experiment(
    runs_dir: str,
    *,
    compress_pools: bool = True,
    remove_raw: bool = True,
    verify: bool = True,
    preset: int = 6,
    pool_preset: int = 3,
    include_incomplete: bool = False,
) -> dict:
    """Pack completed games in runs_dir into logs.jsonl.xz and replays.jsonl.xz.

    Merges with any existing packed archives so reruns append cleanly.
    Verifies 100% byte-for-byte roundtrip before removing unpacked directories.
    """
    runs_dir = os.path.normpath(runs_dir)
    if not os.path.isdir(runs_dir):
        raise FileNotFoundError(f"No such runs folder: {runs_dir}")

    # Load any existing packed records so re-packing is idempotent / merge-safe
    logs_by_key: Dict[Tuple[str, str], dict] = {
        (r["match"], r["run"]): r for r in iter_packed_logs(runs_dir)
    }
    replays_by_key: Dict[Tuple[str, str], dict] = {
        (r["match"], r["run"]): r for r in iter_packed_replays(runs_dir)
    }

    packed_dirs: List[Tuple[str, str, str]] = []
    skipped_incomplete: List[str] = []
    raw_log_bytes = 0
    raw_cfg_bytes = 0
    raw_replay_bytes = 0

    for match, run, run_dir in _iter_unpacked_game_dirs(runs_dir):
        if not include_incomplete and not _is_completed_game(run_dir):
            skipped_incomplete.append(run_dir)
            continue

        log_path = os.path.join(run_dir, "run.log")
        cfg_path = os.path.join(run_dir, "configs.yaml")
        rep_path = os.path.join(run_dir, "replay.html")

        if os.path.exists(log_path):
            log_bytes = open(log_path, "rb").read()
            raw_log_bytes += len(log_bytes)
            enc, payload = encode_log_bytes(log_bytes)
            cfg_text = None
            if os.path.exists(cfg_path):
                cfg_bytes = open(cfg_path, "rb").read()
                raw_cfg_bytes += len(cfg_bytes)
                cfg_text = cfg_bytes.decode("utf-8")
            rec = {
                "v": 1,
                "match": match,
                "run": run,
                "enc": enc,
                "log": payload,
                "meta": _extract_quick_summary(
                    log_bytes.decode("utf-8", errors="replace"), cfg_text
                ),
            }
            if cfg_text is not None:
                rec["configs"] = cfg_text
            if verify and decode_log_record_bytes(rec) != log_bytes:
                raise RuntimeError(f"Log roundtrip verification failed: {log_path}")
            logs_by_key[(match, run)] = rec

        if os.path.exists(rep_path):
            html_bytes = open(rep_path, "rb").read()
            raw_replay_bytes += len(html_bytes)
            html_text = html_bytes.decode("utf-8")
            rrec = encode_replay_html(html_text, match, run)
            if verify and decode_replay_record_html(rrec).encode("utf-8") != html_bytes:
                raise RuntimeError(f"Replay roundtrip verification failed: {rep_path}")
            replays_by_key[(match, run)] = rrec

        packed_dirs.append((match, run, run_dir))

    logs_path = os.path.join(runs_dir, LOGS_ARCHIVE)
    replays_path = os.path.join(runs_dir, REPLAYS_ARCHIVE)

    if packed_dirs:
        if logs_by_key:
            sorted_logs = [
                logs_by_key[k]
                for k in sorted(logs_by_key, key=lambda kv: _run_sort_key(kv[0], kv[1]))
            ]
            _write_jsonl_xz_atomic(logs_path, sorted_logs, preset=preset)
        if replays_by_key:
            sorted_replays = [
                replays_by_key[k]
                for k in sorted(
                    replays_by_key, key=lambda kv: _run_sort_key(kv[0], kv[1])
                )
            ]
            _write_jsonl_xz_atomic(replays_path, sorted_replays, preset=preset)

        if verify:
            # Re-read the written archives from disk and verify every newly packed file byte-for-byte
            if logs_by_key:
                disk_logs = {
                    (r["match"], r["run"]): r for r in iter_packed_logs(runs_dir)
                }
                for match, run, run_dir in packed_dirs:
                    log_path = os.path.join(run_dir, "run.log")
                    if os.path.exists(log_path):
                        r = disk_logs.get((match, run))
                        if r is None or decode_log_record_bytes(r) != open(log_path, "rb").read():
                            raise RuntimeError(f"Post-write log verify failed: {log_path}")
                    cfg_path = os.path.join(run_dir, "configs.yaml")
                    if os.path.exists(cfg_path):
                        r = disk_logs.get((match, run))
                        if r is None or r.get("configs", "").encode("utf-8") != open(cfg_path, "rb").read():
                            raise RuntimeError(f"Post-write config verify failed: {cfg_path}")
            if replays_by_key:
                disk_replays = {
                    (r["match"], r["run"]): r for r in iter_packed_replays(runs_dir)
                }
                for match, run, run_dir in packed_dirs:
                    rep_path = os.path.join(run_dir, "replay.html")
                    if os.path.exists(rep_path):
                        r = disk_replays.get((match, run))
                        if (
                            r is None
                            or decode_replay_record_html(r).encode("utf-8")
                            != open(rep_path, "rb").read()
                        ):
                            raise RuntimeError(f"Post-write replay verify failed: {rep_path}")

        if remove_raw:
            match_dirs = set()
            for _, _, run_dir in packed_dirs:
                match_dirs.add(os.path.dirname(run_dir))
                for fname in ("run.log", "configs.yaml", "replay.html"):
                    fpath = os.path.join(run_dir, fname)
                    if os.path.exists(fpath):
                        os.remove(fpath)
                try:
                    os.rmdir(run_dir)
                except OSError:
                    pass  # keep if extra files (e.g. recorded video) are inside
            for mdir in match_dirs:
                try:
                    os.rmdir(mdir)
                except OSError:
                    pass

    pool_stats = (
        compress_experience_pools(
            runs_dir, remove_raw=remove_raw, verify=verify, preset=pool_preset
        )
        if compress_pools
        else {"pools": 0, "raw_bytes": 0, "packed_bytes": 0}
    )

    return {
        "exp": os.path.basename(runs_dir),
        "games_packed": len(packed_dirs),
        "total_logs": len(logs_by_key),
        "total_replays": len(replays_by_key),
        "skipped_incomplete": len(skipped_incomplete),
        "raw_bytes": raw_log_bytes + raw_cfg_bytes + raw_replay_bytes + pool_stats["raw_bytes"],
        "logs_xz_bytes": os.path.getsize(logs_path) if os.path.exists(logs_path) else 0,
        "replays_xz_bytes": os.path.getsize(replays_path) if os.path.exists(replays_path) else 0,
        "pools_packed": pool_stats["pools"],
        "pools_xz_bytes": pool_stats["packed_bytes"],
    }


def unpack_experiment(
    runs_dir: str,
    *,
    out_dir: Optional[str] = None,
    match: Optional[str] = None,
    run: Optional[str] = None,
    include_logs: bool = True,
    include_replays: bool = True,
    include_pools: bool = False,
) -> dict:
    """Restore unpacked configs.yaml, run.log, and replay.html from archives."""
    target_root = out_dir or runs_dir
    counts = {"logs": 0, "configs": 0, "replays": 0, "pools": 0}

    if include_logs:
        for rec in iter_packed_logs(runs_dir):
            if match and rec["match"] != match:
                continue
            if run and rec["run"] != run:
                continue
            dest = os.path.join(target_root, rec["match"], rec["run"])
            os.makedirs(dest, exist_ok=True)
            with open(os.path.join(dest, "run.log"), "wb") as f:
                f.write(decode_log_record_bytes(rec))
            counts["logs"] += 1
            if "configs" in rec:
                with open(os.path.join(dest, "configs.yaml"), "w", encoding="utf-8") as f:
                    f.write(rec["configs"])
                counts["configs"] += 1

    if include_replays:
        for rec in iter_packed_replays(runs_dir):
            if match and rec["match"] != match:
                continue
            if run and rec["run"] != run:
                continue
            dest = os.path.join(target_root, rec["match"], rec["run"])
            os.makedirs(dest, exist_ok=True)
            with open(os.path.join(dest, "replay.html"), "w", encoding="utf-8") as f:
                f.write(decode_replay_record_html(rec))
            counts["replays"] += 1

    if include_pools:
        exp_dir = os.path.join(runs_dir, "experience")
        if os.path.isdir(exp_dir):
            dst_exp = os.path.join(target_root, "experience")
            os.makedirs(dst_exp, exist_ok=True)
            for name in sorted(os.listdir(exp_dir)):
                if name.endswith(".jsonl.xz"):
                    raw = lzma.decompress(open(os.path.join(exp_dir, name), "rb").read())
                    with open(os.path.join(dst_exp, name[:-3]), "wb") as f:
                        f.write(raw)
                    counts["pools"] += 1

    return counts


def verify_experiment(runs_dir: str) -> dict:
    """Verify archive readability and exact parity against results.csv (if present)."""
    from benchmark.extract_results import extract_results

    n_logs = sum(1 for _ in iter_packed_logs(runs_dir))
    n_replays = 0
    for rec in iter_packed_replays(runs_dir):
        _ = decode_replay_record_html(rec)
        n_replays += 1

    csv_path = os.path.join(runs_dir, "results.csv")
    csv_ok = True
    csv_rows = 0
    if os.path.exists(csv_path):
        with open(csv_path, encoding="utf-8") as f:
            expected = list(csv.DictReader(f))
        csv_rows = len(expected)
        actual_rows, no_result = extract_results(runs_dir, write=False)
        if no_result or len(actual_rows) != len(expected):
            csv_ok = False
        else:
            def _key(r):
                return (r["match"], r["map"], str(r["round"]))
            exp_map = {_key(r): r for r in expected}
            act_map = {_key(r): r for r in actual_rows}
            if set(exp_map) != set(act_map):
                csv_ok = False
            else:
                for k, exp_row in exp_map.items():
                    act_row = act_map[k]
                    for col, v in exp_row.items():
                        av = "" if act_row.get(col) is None else str(act_row.get(col))
                        if av != v:
                            csv_ok = False
                            break
                    if not csv_ok:
                        break

    exp_dir = os.path.join(runs_dir, "experience")
    n_pools = 0
    if os.path.isdir(exp_dir):
        for name in sorted(os.listdir(exp_dir)):
            if name.endswith(".jsonl.xz"):
                with lzma.open(os.path.join(exp_dir, name), "rt", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            json.loads(line)
                n_pools += 1

    return {
        "exp": os.path.basename(os.path.normpath(runs_dir)),
        "logs": n_logs,
        "replays": n_replays,
        "pools": n_pools,
        "csv_rows": csv_rows,
        "csv_ok": csv_ok,
    }


def discover_experiment_dirs(runs_root: str = "runs") -> List[str]:
    """All experiment directories under runs_root that hold games or experience pools."""
    out = []
    for name in sorted(os.listdir(runs_root)):
        if name.startswith(".") or name in ("reports", "overnight_20261216_figs"):
            continue
        d = os.path.join(runs_root, name)
        if not os.path.isdir(d):
            continue
        has_content = (
            os.path.exists(os.path.join(d, "results.csv"))
            or os.path.exists(os.path.join(d, LOGS_ARCHIVE))
            or os.path.exists(os.path.join(d, REPLAYS_ARCHIVE))
            or os.path.isdir(os.path.join(d, "experience"))
            or any("_vs_" in sub for sub in os.listdir(d))
        )
        if has_content:
            out.append(d)
    return out


def _pack_worker(args):
    runs_dir, compress_pools, remove_raw, verify, preset, pool_preset = args
    return pack_experiment(
        runs_dir,
        compress_pools=compress_pools,
        remove_raw=remove_raw,
        verify=verify,
        preset=preset,
        pool_preset=pool_preset,
    )


def _verify_worker(runs_dir):
    return verify_experiment(runs_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Losslessly pack, unpack, inspect, or verify microRTS runs/<exp> archives."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack raw per-game logs, configs, replays, and pools")
    p_pack.add_argument("runs_dirs", nargs="*", help="runs/<exp> folders to pack")
    p_pack.add_argument("--all", action="store_true", help="Pack all experiments under --runs")
    p_pack.add_argument("--runs", default="runs", help="Root runs directory for --all")
    p_pack.add_argument("--keep-raw", action="store_true", help="Keep unpacked raw files")
    p_pack.add_argument("--no-pools", action="store_true", help="Do not compress experience/*.jsonl")
    p_pack.add_argument("--preset", type=int, default=6, help="LZMA preset for logs/replays (default 6)")
    p_pack.add_argument("--pool-preset", type=int, default=3, help="LZMA preset for pools (default 3)")
    p_pack.add_argument("--jobs", type=int, default=max(1, min(8, os.cpu_count() or 1)))

    p_unpack = sub.add_parser("unpack", help="Restore exact per-game files from packed archives")
    p_unpack.add_argument("runs_dir", help="runs/<exp> folder")
    p_unpack.add_argument("--out", default=None, help="Output directory (default: in-place)")
    p_unpack.add_argument("--match", default=None, help="Only unpack this <blue>_vs_<red> match")
    p_unpack.add_argument("--run", default=None, help="Only unpack this <map>_<i> run")
    p_unpack.add_argument("--logs-only", action="store_true")
    p_unpack.add_argument("--replays-only", action="store_true")
    p_unpack.add_argument("--pools", action="store_true", help="Also decompress experience pools")

    p_cat = sub.add_parser("cat", help="Print a single game's run.log from a packed experiment")
    p_cat.add_argument("runs_dir", help="runs/<exp> folder")
    p_cat.add_argument("game", help="<match>/<run> identifier")

    p_verify = sub.add_parser("verify", help="Verify packed archives and results.csv parity")
    p_verify.add_argument("runs_dirs", nargs="*", help="runs/<exp> folders")
    p_verify.add_argument("--all", action="store_true")
    p_verify.add_argument("--runs", default="runs")
    p_verify.add_argument("--jobs", type=int, default=max(1, min(8, os.cpu_count() or 1)))

    opts = parser.parse_args()

    if opts.cmd == "pack":
        targets = discover_experiment_dirs(opts.runs) if opts.all else opts.runs_dirs
        if not targets:
            parser.error("Specify runs/<exp> directories or --all")
        work = [
            (d, not opts.no_pools, not opts.keep_raw, True, opts.preset, opts.pool_preset)
            for d in targets
        ]
        results = []
        if opts.jobs > 1 and len(work) > 1:
            with ProcessPoolExecutor(max_workers=opts.jobs) as ex:
                futs = {ex.submit(_pack_worker, w): w[0] for w in work}
                for done_i, fut in enumerate(as_completed(futs), 1):
                    res = fut.result()
                    results.append(res)
                    packed_mb = (res["logs_xz_bytes"] + res["replays_xz_bytes"] + res["pools_xz_bytes"]) / 1e6
                    raw_mb = res["raw_bytes"] / 1e6
                    print(
                        f"[{done_i}/{len(work)}] {res['exp']}: "
                        f"{res['games_packed']} games, {res['pools_packed']} pools | "
                        f"{raw_mb:.1f} MB -> {packed_mb:.2f} MB",
                        flush=True,
                    )
        else:
            for done_i, w in enumerate(work, 1):
                res = _pack_worker(w)
                results.append(res)
                packed_mb = (res["logs_xz_bytes"] + res["replays_xz_bytes"] + res["pools_xz_bytes"]) / 1e6
                raw_mb = res["raw_bytes"] / 1e6
                print(
                    f"[{done_i}/{len(work)}] {res['exp']}: "
                    f"{res['games_packed']} games, {res['pools_packed']} pools | "
                    f"{raw_mb:.1f} MB -> {packed_mb:.2f} MB",
                    flush=True,
                )
        tot_raw = sum(r["raw_bytes"] for r in results) / 1e6
        tot_logs = sum(r["logs_xz_bytes"] for r in results) / 1e6
        tot_rep = sum(r["replays_xz_bytes"] for r in results) / 1e6
        tot_pools = sum(r["pools_xz_bytes"] for r in results) / 1e6
        tot_games = sum(r["games_packed"] for r in results)
        tot_packed = tot_logs + tot_rep + tot_pools
        ratio = tot_raw / tot_packed if tot_packed > 0 else 0
        print(
            f"\nPacked {len(results)} experiments ({tot_games} newly packed games): "
            f"{tot_raw:.1f} MB raw -> {tot_packed:.2f} MB total "
            f"(logs {tot_logs:.2f} MB + replays {tot_rep:.2f} MB + pools {tot_pools:.2f} MB, {ratio:.1f}x)"
        )

    elif opts.cmd == "unpack":
        inc_logs = not opts.replays_only
        inc_replays = not opts.logs_only
        counts = unpack_experiment(
            opts.runs_dir,
            out_dir=opts.out,
            match=opts.match,
            run=opts.run,
            include_logs=inc_logs,
            include_replays=inc_replays,
            include_pools=opts.pools,
        )
        print(
            f"Unpacked to {opts.out or opts.runs_dir}: "
            f"{counts['logs']} logs, {counts['configs']} configs, "
            f"{counts['replays']} replays, {counts['pools']} pools"
        )

    elif opts.cmd == "cat":
        match, sep, run = opts.game.partition("/")
        if not sep:
            parser.error("game must be <match>/<run>")
        # Prefer unpacked file if present
        raw_path = os.path.join(opts.runs_dir, match, run, "run.log")
        if os.path.exists(raw_path):
            sys.stdout.write(open(raw_path, encoding="utf-8", errors="replace").read())
            return
        rec = read_packed_log(opts.runs_dir, match, run)
        if rec is None:
            sys.exit(f"Not found: {opts.runs_dir}/{match}/{run}")
        sys.stdout.write(decode_log_record_text(rec))

    elif opts.cmd == "verify":
        targets = discover_experiment_dirs(opts.runs) if opts.all else opts.runs_dirs
        if not targets:
            parser.error("Specify runs/<exp> directories or --all")
        failures = []
        with ProcessPoolExecutor(max_workers=opts.jobs) as ex:
            for res in ex.map(_verify_worker, targets):
                if not res["csv_ok"]:
                    failures.append(res["exp"])
                    print(f"FAIL {res['exp']}: results.csv mismatch ({res})", flush=True)
        print(f"Verified {len(targets)} experiments: {len(failures)} failures")
        if failures:
            sys.exit(1)


if __name__ == "__main__":
    main()

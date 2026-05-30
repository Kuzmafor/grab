"""
grab. — a small local web tool that resolves a video URL from many
sources (YouTube, Vimeo, X/Twitter, TikTok, etc.) and serves an MP4.

Backend: Flask + yt-dlp. No ffmpeg required: we select progressive
(already-muxed) MP4 streams so audio + video arrive in a single file.

NOTE: this is a local dev tool. It has no authentication and makes
outbound requests to fetch the media you ask for. Run it on your own
machine, not on a public host.
"""

import os
import re
import shutil
import tempfile
import threading
import urllib.request
import urllib.error
from urllib.parse import urlparse, quote

from flask import (
    Flask,
    Response,
    jsonify,
    request,
    send_file,
    render_template,
    stream_with_context,
    after_this_request,
)
from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

app = Flask(__name__)

# A real browser UA helps with sites that reject yt-dlp's default agent.
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
HTTP_HEADERS = {"User-Agent": BROWSER_UA}


def _find_ffmpeg():
    """Ensure a usable ffmpeg binary exists and return its directory.

    yt-dlp identifies ffmpeg by the executable's *filename*, so a bundled
    binary like 'ffmpeg-win-x86_64-v7.1.exe' isn't recognised. We therefore
    copy/symlink it to a standard 'ffmpeg.exe' in a local bin/ folder.

    Order of preference: system PATH, then the bundled imageio-ffmpeg binary.
    Returns the directory containing a properly-named ffmpeg, or None.
    """
    system = shutil.which("ffmpeg")
    if system:
        return os.path.dirname(system)

    try:
        import imageio_ffmpeg

        src = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return None

    if not src or not os.path.exists(src):
        return None

    bin_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin")
    os.makedirs(bin_dir, exist_ok=True)
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    dest = os.path.join(bin_dir, exe_name)

    try:
        if not os.path.exists(dest) or os.path.getsize(dest) != os.path.getsize(src):
            shutil.copy2(src, dest)
    except Exception:  # noqa: BLE001
        # If copy fails, fall back to the source dir (may still not work,
        # but better than nothing).
        return os.path.dirname(src)

    return bin_dir


FFMPEG_DIR = _find_ffmpeg()
HAS_FFMPEG = FFMPEG_DIR is not None

# With ffmpeg we can merge separate video+audio streams, so we can offer
# the highest qualities (1080p/720p come as video-only on YouTube).
if HAS_FFMPEG:
    FORMAT_SELECTOR = (
        "bestvideo[ext=mp4]+bestaudio[ext=m4a]/"
        "bestvideo+bestaudio/"
        "best[ext=mp4][acodec!=none][vcodec!=none]/best"
    )
else:
    FORMAT_SELECTOR = (
        "best[ext=mp4][acodec!=none][vcodec!=none]/"
        "best[acodec!=none][vcodec!=none]/best"
    )

# Short-lived cache of resolved info so we don't run the heavy yt-dlp
# extraction twice (once on "resolve", once on "download").
_INFO_CACHE = {}
_INFO_CACHE_TTL = 300  # seconds
_INFO_CACHE_LOCK = threading.Lock()


def _cache_put(url, info):
    import time
    with _INFO_CACHE_LOCK:
        _INFO_CACHE[url] = (time.time(), info)
        # prune stale entries opportunistically
        now = time.time()
        stale = [k for k, (ts, _) in _INFO_CACHE.items() if now - ts > _INFO_CACHE_TTL]
        for k in stale:
            _INFO_CACHE.pop(k, None)


def _cache_get(url):
    import time
    with _INFO_CACHE_LOCK:
        entry = _INFO_CACHE.get(url)
        if not entry:
            return None
        ts, info = entry
        if time.time() - ts > _INFO_CACHE_TTL:
            _INFO_CACHE.pop(url, None)
            return None
        return info


def _looks_like_url(value: str) -> bool:
    try:
        parsed = urlparse(value.strip())
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except (ValueError, AttributeError):
        return False


def _safe_filename(name: str, fallback: str = "video") -> str:
    name = re.sub(r"[\\/:*?\"<>|]+", "_", name or "").strip()
    name = re.sub(r"\s+", " ", name)
    return (name or fallback)[:120]


def _pick_progressive_formats(info: dict) -> list:
    """Return a compact list of selectable qualities for the UI.

    Without ffmpeg we can only offer progressive (muxed) streams.
    With ffmpeg we also offer video-only heights (720p/1080p/...), which
    get merged with the best audio on download.
    """
    formats = info.get("formats") or []
    best_by_height = {}  # height -> chosen format dict

    for f in formats:
        height = f.get("height")
        if not height:
            continue
        has_video = f.get("vcodec") not in (None, "none")
        has_audio = f.get("acodec") not in (None, "none")
        if not has_video:
            continue

        progressive = has_video and has_audio
        if not HAS_FFMPEG and not progressive:
            # No ffmpeg -> we can't merge, so only muxed streams are usable.
            continue

        tbr = f.get("tbr") or f.get("vbr") or 0
        prefer_mp4 = 1 if (f.get("ext") == "mp4") else 0
        # Rank: prefer progressive (simplest), then mp4 container, then bitrate.
        rank = (1 if progressive else 0, prefer_mp4, tbr)

        existing = best_by_height.get(height)
        if existing is None or rank > existing["_rank"]:
            best_by_height[height] = {
                "format_id": f.get("format_id"),
                "height": height,
                "ext": "mp4",
                "label": f"{height}p",
                "filesize": f.get("filesize") or f.get("filesize_approx"),
                "needs_merge": not progressive,
                "_rank": rank,
            }

    out = list(best_by_height.values())
    for item in out:
        item.pop("_rank", None)
    out.sort(key=lambda x: x["height"], reverse=True)
    return out


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/info", methods=["POST"])
def api_info():
    data = request.get_json(silent=True) or {}
    url = (data.get("url") or "").strip()

    if not _looks_like_url(url):
        return jsonify({"error": "Это не похоже на ссылку. Проверь URL."}), 400

    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "http_headers": HTTP_HEADERS,
    }
    try:
        with YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except DownloadError as exc:
        return jsonify({"error": _humanize_error(str(exc))}), 422
    except Exception:  # noqa: BLE001 - surface a clean message to the client
        return jsonify({"error": "Не удалось обработать этот источник."}), 500

    if info.get("_type") == "playlist" and info.get("entries"):
        info = next((e for e in info["entries"] if e), info)

    # Cache the resolved info so /api/download can skip a second extraction.
    _cache_put(url, info)

    duration = info.get("duration")
    return jsonify(
        {
            "title": info.get("title") or "Без названия",
            "source": info.get("extractor_key") or info.get("extractor") or "—",
            "thumbnail": info.get("thumbnail"),
            "duration": _format_duration(duration) if duration else None,
            "uploader": info.get("uploader") or info.get("channel"),
            "formats": _pick_progressive_formats(info),
            "url": url,
        }
    )


@app.route("/api/download", methods=["GET", "POST"])
def api_download():
    if request.method == "GET":
        url = (request.args.get("url") or "").strip()
        format_id = (request.args.get("format_id") or "").strip()
    else:
        data = request.get_json(silent=True) or {}
        url = (data.get("url") or "").strip()
        format_id = (data.get("format_id") or "").strip()

    if not _looks_like_url(url):
        return jsonify({"error": "Это не похоже на ссылку. Проверь URL."}), 400

    # Resolve metadata (reuse cache if fresh) so we can inspect the chosen
    # format and decide between fast direct streaming vs. ffmpeg merging.
    base_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "http_headers": HTTP_HEADERS,
        "socket_timeout": 30,
    }

    info = _cache_get(url)
    if info is None:
        try:
            with YoutubeDL(base_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if info.get("_type") == "playlist" and info.get("entries"):
                    info = next((e for e in info["entries"] if e), info)
        except DownloadError as exc:
            return jsonify({"error": _humanize_error(str(exc))}), 422
        except Exception:  # noqa: BLE001
            return jsonify({"error": "Скачивание не удалось."}), 500

    # Find the exact format the user picked, if any.
    picked = _find_format_by_id(info, format_id) if format_id else None
    picked_is_video_only = bool(
        picked
        and picked.get("vcodec") not in (None, "none")
        and picked.get("acodec") in (None, "none")
    )

    # Build the format selector.
    if picked_is_video_only and HAS_FFMPEG:
        # Merge the chosen video height with the best audio track.
        selector = (
            f"{format_id}+bestaudio[ext=m4a]/{format_id}+bestaudio/{FORMAT_SELECTOR}"
        )
    elif format_id:
        selector = f"{format_id}/{FORMAT_SELECTOR}"
    else:
        selector = FORMAT_SELECTOR

    # Video-only picks must be merged on disk (ffmpeg). No fast stream path.
    if picked_is_video_only:
        return _download_to_disk_and_send(url, selector, info)

    # Otherwise resolve the concrete single-file format for direct streaming.
    try:
        with YoutubeDL({**base_opts, "format": selector}) as ydl:
            chosen = _resolve_chosen_format(ydl, info, selector)
    except Exception:  # noqa: BLE001
        chosen = None

    direct_url = chosen.get("url") if chosen else None
    if not direct_url:
        return jsonify({"error": "Не удалось получить прямую ссылку на видео."}), 422

    # Some sites (HLS/DASH) hand back .m3u8 manifests, which can't be streamed
    # as a single file without ffmpeg. Fall back to server-side download then.
    protocol = (chosen.get("protocol") or "").lower()
    is_manifest = protocol.startswith("m3u8") or protocol.startswith("http_dash") \
        or direct_url.lower().split("?")[0].endswith((".m3u8", ".mpd"))
    if is_manifest:
        return _download_to_disk_and_send(url, selector, info)

    title = _safe_filename(info.get("title"), "video")
    ext = chosen.get("ext") or "mp4"
    download_name = f"{title}.{ext}"

    # Pass through the source's own request headers (referer, UA, cookies)
    # so the CDN accepts our proxied request.
    fwd_headers = dict(HTTP_HEADERS)
    for k, v in (chosen.get("http_headers") or {}).items():
        fwd_headers[k] = v

    try:
        upstream = urllib.request.urlopen(
            urllib.request.Request(direct_url, headers=fwd_headers), timeout=30
        )
    except (urllib.error.URLError, urllib.error.HTTPError):
        # If direct streaming is blocked, fall back to the disk path.
        return _download_to_disk_and_send(url, selector, info)

    total = upstream.headers.get("Content-Length")

    def generate():
        try:
            while True:
                chunk = upstream.read(256 * 1024)
                if not chunk:
                    break
                yield chunk
        finally:
            upstream.close()

    resp = Response(stream_with_context(generate()), mimetype="video/mp4")
    resp.headers["Content-Disposition"] = (
        f"attachment; filename=\"{_ascii_fallback(title)}.{ext}\"; "
        f"filename*=UTF-8''{quote(download_name)}"
    )
    if total:
        resp.headers["Content-Length"] = total
    resp.headers["Cache-Control"] = "no-store"
    return resp


def _find_format_by_id(info, format_id):
    """Return the format dict whose format_id matches, or None."""
    if not format_id:
        return None
    for f in info.get("formats") or []:
        if str(f.get("format_id")) == str(format_id):
            return f
    return None


def _resolve_chosen_format(ydl, info, selector):
    """Pick the concrete format dict that matches the selector."""
    # If yt-dlp already resolved a top-level url (single best format), use it.
    if info.get("url") and info.get("vcodec") not in (None,) and not info.get("formats"):
        return info

    formats = info.get("formats") or []
    if not formats:
        # Single-format result: the info dict itself carries the url.
        if info.get("url"):
            return info
        return None

    # Let yt-dlp's own selector choose, then map back to the format dict.
    try:
        selected = ydl.build_format_selector(selector)({
            "formats": formats,
            "incomplete_formats": False,
        })
        picked = list(selected)
        if picked:
            fmt = picked[0]
            # build_format_selector may return a merged container without a
            # single url (video+audio). We only want single-file formats.
            if fmt.get("url") and "requested_formats" not in fmt:
                return fmt
    except Exception:  # noqa: BLE001
        pass

    # Fallback: best progressive (muxed) mp4 we can find ourselves.
    progressive = [
        f for f in formats
        if f.get("url")
        and f.get("vcodec") not in (None, "none")
        and f.get("acodec") not in (None, "none")
    ]
    progressive.sort(key=lambda f: (f.get("height") or 0), reverse=True)
    if progressive:
        return progressive[0]

    # Last resort: any format with a direct url.
    with_url = [f for f in formats if f.get("url")]
    with_url.sort(key=lambda f: (f.get("height") or 0), reverse=True)
    return with_url[0] if with_url else None


def _download_to_disk_and_send(url, selector, info):
    """Fallback / merge path: download to a temp file server-side, then send.

    Used for:
      - merging video-only + audio into one mp4 (requires ffmpeg),
      - HLS/DASH manifests,
      - when direct proxying is refused.
    """
    tmpdir = tempfile.mkdtemp(prefix="grab_")
    opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "format": selector,
        "outtmpl": os.path.join(tmpdir, "%(title).100s.%(ext)s"),
        "http_headers": HTTP_HEADERS,
        "retries": 10,
        "fragment_retries": 10,
        "file_access_retries": 5,
        "continuedl": True,
        "socket_timeout": 30,
    }
    if HAS_FFMPEG:
        # Let yt-dlp use ffmpeg to merge streams and produce a real .mp4.
        opts["ffmpeg_location"] = FFMPEG_DIR
        opts["merge_output_format"] = "mp4"

    try:
        with YoutubeDL(opts) as ydl:
            dl_info = ydl.extract_info(url, download=True)
            if dl_info.get("_type") == "playlist" and dl_info.get("entries"):
                dl_info = next((e for e in dl_info["entries"] if e), dl_info)
            filepath = ydl.prepare_filename(dl_info)
    except DownloadError as exc:
        shutil.rmtree(tmpdir, ignore_errors=True)
        return jsonify({"error": _humanize_error(str(exc))}), 422
    except Exception:  # noqa: BLE001
        shutil.rmtree(tmpdir, ignore_errors=True)
        return jsonify({"error": "Скачивание не удалось."}), 500

    # After a merge the real file is .mp4 even if prepare_filename said .webm.
    if not os.path.exists(filepath):
        base = os.path.splitext(filepath)[0]
        for alt in (base + ".mp4", base + ".mkv", base + ".webm"):
            if os.path.exists(alt):
                filepath = alt
                break

    if not os.path.exists(filepath):
        candidates = [
            os.path.join(tmpdir, f) for f in os.listdir(tmpdir)
        ]
        candidates = [c for c in candidates if os.path.isfile(c)]
        if not candidates:
            shutil.rmtree(tmpdir, ignore_errors=True)
            return jsonify({"error": "Файл не найден после скачивания."}), 500
        filepath = max(candidates, key=os.path.getsize)

    title = _safe_filename((info or {}).get("title"), "video")
    ext = os.path.splitext(filepath)[1].lstrip(".") or "mp4"
    download_name = f"{title}.{ext}"

    @after_this_request
    def _cleanup(response):
        def _rm():
            shutil.rmtree(tmpdir, ignore_errors=True)

        threading.Timer(30.0, _rm).start()
        return response

    return send_file(
        filepath,
        as_attachment=True,
        download_name=download_name,
        mimetype="video/mp4" if ext == "mp4" else None,
    )


def _ascii_fallback(name: str) -> str:
    """A plain-ASCII filename for the legacy Content-Disposition param."""
    ascii_name = name.encode("ascii", "ignore").decode("ascii").strip()
    ascii_name = re.sub(r'["\\]', "", ascii_name)
    return ascii_name or "video"


def _format_duration(seconds: int) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _humanize_error(raw: str) -> str:
    text = raw.lower()

    def has(*words):
        # match whole words / phrases, not substrings (avoids "age" in "webpage")
        return any(re.search(r"\b" + re.escape(w) + r"\b", text) for w in words)

    if has("private"):
        return "Это видео приватное и недоступно для скачивания."
    if has("403", "forbidden"):
        return "Сайт заблокировал доступ (403). Скорее всего, это не видеоплощадка или у неё стоит антибот-защита."
    if "unsupported url" in text or has("no video", "no media"):
        return "На этой странице не нашлось видео или источник не поддерживается."
    if has("404", "not found", "does not exist"):
        return "Видео не найдено — возможно, его удалили."
    if has("geo", "geo-restricted", "country", "region"):
        return "Видео недоступно в этом регионе."
    if "sign in" in text or "log in" in text or has("login", "authentication"):
        return "Источник требует входа в аккаунт — скачать нельзя."
    if "age" in text and ("restrict" in text or "confirm" in text or "verif" in text):
        return "Видео с возрастным ограничением — без входа скачать нельзя."
    if has("timed out", "timeout") or "timed out" in text:
        return "Источник не ответил вовремя. Попробуй ещё раз."
    return "Не удалось получить это видео. Возможно, сайт не поддерживается."


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)

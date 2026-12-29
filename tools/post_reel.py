"""
Publish a scheduled Reel to Instagram through the Instagram Graph API.

    uv run python -m tools.post_reel --check              # token works? which account?
    uv run python -m tools.post_reel 2026-10-14 --dry-run # show caption + video checks only
    uv run python -m tools.post_reel 2026-10-14           # upload, publish, mark row `posted`
    uv run python -m tools.post_reel --refresh-token      # extend the 60-day token in .env
    uv run python -m tools.post_reel 2026-11-21 --cover-seconds 12 --collab some_account

Cover and collaborators: `--cover-seconds S` picks the frame shown on the grid (Graph API
`thumb_offset`), `--collab a,b` invites up to three accounts as co-authors (a Collab post shows
on their profiles too once they accept). Without the flags, a script's module-level
`COVER_SECONDS = 12.0` and `COLLABORATORS = ["name"]` constants are used if present.

The row's date picks everything: the script `lab/<YYYY>/<MMDD>.py` (its module docstring is
the caption, posted as is: no line naming the next Reel, since the schedule changes), the video `outputs/<YYYYMMDD>/<YYYYMMDD>.mp4`, and the `SCHEDULE.md` row whose
status becomes `posted`.

The Instagram-login API only takes a `video_url`, so while a post is processing the MP4 is
served from this PC through a Cloudflare quick tunnel (`cloudflared`, no account needed) at a
random, unguessable https URL. The tunnel closes as soon as Instagram has fetched the video.

Quality: the master MP4 is uploaded untouched, even above Meta's 25 Mbps spec (Instagram
accepts it and re-encodes everything anyway; any re-encode here measured worse). Only if
Instagram rejects an over-spec file is a 24 Mbps HEVC copy built from the PNG frames.
Videos encoded before 2026-12-23 have BT.601 colours and no colour label, which players may
show shifted: for those a BT.709 copy, encoded from the frames, is uploaded instead.

Refused unless `--force`: a video made from an older version of its script (see
`common.render_record`), not at 60 fps, or without a soundtrack.

Credentials live in `.env` at the repo root (gitignored):

    IG_ACCESS_TOKEN=...      # long-lived token, scope instagram_business_content_publish
    IG_USER_ID=...           # optional; looked up from the token when missing
    IG_API_VERSION=v23.0     # optional
    DRIVE_FOLDER_ID=...      # only for tools.drive_queue (automatic posting)

Environment variables with the same names win over the file.
"""

import argparse
import ast
from collections import deque
from contextlib import nullcontext
import datetime as dt
import json
import mimetypes
import os
import re
import secrets
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.error
import urllib.parse
import urllib.request
from fractions import Fraction
from pathlib import Path

from loguru import logger

from common.render_record import changed_since_render
from common.technology import (
    BT709_TAGS,
    add_audio_to_video,
    images_to_video,
    run_ffmpeg,
)

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
SCHEDULE_PATH = ROOT / "SCHEDULE.md"
GRAPH = "https://graph.instagram.com"

READY = "music ok"
MAX_CAPTION = 2200
MAX_HASHTAGS = 5  # Instagram's cap since Dec 2025
MAX_BYTES = 300 * 1024**2
MAX_VIDEO_BPS = 25_000_000  # Meta's Reels spec; over it still uploads, see publish_reel


class GraphError(RuntimeError):
    pass


class ProcessingError(GraphError):
    pass


# --- config -------------------------------------------------------------------------------


def read_env():
    env = {}
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip().strip("'\"")
    for key in ("IG_ACCESS_TOKEN", "IG_USER_ID", "IG_API_VERSION", "DRIVE_FOLDER_ID"):
        if os.environ.get(key):  # GitHub Actions secrets
            env[key] = os.environ[key]
    return env


def write_env_value(key, value):
    lines = (
        ENV_PATH.read_text(encoding="utf-8").splitlines() if ENV_PATH.exists() else []
    )
    for i, line in enumerate(lines):
        if line.split("=", 1)[0].strip() == key:
            lines[i] = f"{key}={value}"
            break
    else:
        lines.append(f"{key}={value}")
    ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- HTTP ---------------------------------------------------------------------------------


def request(method, url, params=None, data=None, headers=None, timeout=60):
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            err = json.loads(body).get("error", {})
            body = f"{err.get('message')} (code {err.get('code')}, {err.get('type')})"
        except (json.JSONDecodeError, AttributeError):
            pass
        raise GraphError(
            f"{method} {url.split('?')[0]} -> HTTP {e.code}: {body}"
        ) from None


class Instagram:
    def __init__(self, token, version, user_id=None):
        self.token = token
        self.base = f"{GRAPH}/{version}"
        self._user_id = user_id

    def get(self, path, **params):
        return request(
            "GET", f"{self.base}/{path}", {**params, "access_token": self.token}
        )

    def post(self, path, **params):
        body = urllib.parse.urlencode({**params, "access_token": self.token})
        return request("POST", f"{self.base}/{path}", data=body.encode())

    def me(self):
        return self.get("me", fields="user_id,username,account_type")

    @property
    def user_id(self):
        if not self._user_id:
            self._user_id = self.me()["user_id"]
        return self._user_id

    def publish_reel(
        self, video: Path, caption: str, extra: dict | None = None, video_url=None
    ):
        """Upload the master as is (best quality). Only if Instagram rejects it and it is
        over the 25 Mbps spec, retry once with a compliant copy encoded from the frames.
        With `video_url` Instagram fetches that link instead: no tunnel and no retry.
        """
        try:
            cid = self.create_container(video, caption, extra, video_url)
        except ProcessingError:
            if video_url or video_bitrate(video) <= MAX_VIDEO_BPS:
                raise
            logger.warning(
                "Instagram rejected the master; retrying with a 24 Mbps copy"
            )
            cid = self.create_container(compliant_copy(video), caption, extra)

        media_id = self.post(f"{self.user_id}/media_publish", creation_id=cid)["id"]
        permalink = self.get(media_id, fields="permalink").get("permalink")
        return media_id, permalink

    def create_container(
        self, video: Path, caption: str, extra: dict | None = None, video_url=None
    ):
        with nullcontext(video_url) if video_url else tunnel(video) as video_url:
            container = self.post(
                f"{self.user_id}/media",
                media_type="REELS",
                video_url=video_url,
                caption=caption,
                share_to_feed="true",
                **(extra or {}),
            )
            cid = container["id"]
            logger.info(f"Container {cid} created, Instagram is fetching the video")
            self.wait_until_finished(cid)
        return cid

    def wait_until_finished(self, cid):
        deadline = time.monotonic() + 15 * 60
        while True:
            state = self.get(cid, fields="status_code,status")
            code = state.get("status_code")
            if code == "FINISHED":
                break
            if code in ("ERROR", "EXPIRED"):
                raise ProcessingError(f"Instagram could not process the video: {state}")
            if time.monotonic() > deadline:
                raise GraphError(f"Processing timed out, last status: {state}")
            logger.info(f"Processing on Instagram's side: {code}")
            time.sleep(10)

    def refresh_token(self):
        return request(
            "GET",
            f"{GRAPH}/refresh_access_token",
            {"grant_type": "ig_refresh_token", "access_token": self.token},
        )


# --- a copy already in Google Drive -------------------------------------------------------


def drive_link(file_id: str) -> str:
    return (
        "https://drive.usercontent.google.com/download?"
        f"id={urllib.parse.quote(file_id)}&export=download&confirm=t"
    )


def drive_download(file_id: str, expected: str | None = None) -> bytes:
    """A Drive file shared as "Anyone with the link", downloaded signed out."""
    try:
        with urllib.request.urlopen(drive_link(file_id), timeout=120) as resp:
            kind, body = resp.headers.get_content_type(), resp.read()
    except urllib.error.URLError as e:
        raise SystemExit(f"Can't download Drive file {file_id}: {e}") from None
    if kind == "text/html" or expected not in (None, kind):
        raise SystemExit(f"Drive sent {kind}, not the file: is it shared by link?")
    return body


def drive_url(file_id: str, video: Path) -> str:
    """Direct link to the Drive file, once checked to be byte for byte `video`."""
    if drive_download(file_id, "video/mp4") != video.read_bytes():
        raise SystemExit(f"The Drive file is not the same video as {video}")
    return drive_link(file_id)


# --- temporary public URL for the video -------------------------------------------------


def file_handler(video: Path, secret: str):
    """Serve only `video`, only at /<secret>/<name>, with Range support."""
    size = video.stat().st_size
    route = f"/{secret}/{video.name}"
    content_type = mimetypes.guess_type(video.name)[0] or "application/octet-stream"

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.respond(body=False)

        def do_GET(self):
            self.respond(body=True)

        def respond(self, body):
            if self.path.split("?")[0] != route:
                self.send_error(404)
                return
            start, end = 0, size - 1
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if m and (m[1] or m[2]):
                if m[1]:
                    start, end = int(m[1]), int(m[2]) if m[2] else size - 1
                else:
                    start = size - int(m[2])
                end = min(end, size - 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            if body:
                with video.open("rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0 and (chunk := f.read(min(1 << 20, left))):
                        self.wfile.write(chunk)
                        left -= len(chunk)

        def log_message(self, fmt, *args):
            logger.debug(f"video server: {fmt % args}")

    return Handler, route


DOH_RESOLVERS = ("https://cloudflare-dns.com/dns-query", "https://dns.google/resolve")
# trycloudflare.com's own nameservers. Asked directly they answer from the zone, with no
# cache in between, so polling them early can't plant a cached "not found" anywhere.
AUTHORITATIVE = ("kevin.ns.cloudflare.com", "marjory.ns.cloudflare.com")
TUNNEL_DNS_WAIT = 600  # s; quick-tunnel names took 87-271 s to be published (Dec 2026)


def authoritative_has(host, server):
    """True if `server` (a nameserver hostname) answers an A record for `host`."""
    qid = secrets.randbits(16)
    question = b"".join(
        bytes([len(label)]) + label.encode() for label in host.split(".")
    )
    query = (
        qid.to_bytes(2, "big")
        + b"\x00\x00"  # flags: standard query, no recursion
        + b"\x00\x01\x00\x00\x00\x00\x00\x00"  # 1 question
        + question
        + b"\x00\x00\x01\x00\x01"  # root, type A, class IN
    )
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        udp.settimeout(5)
        udp.sendto(query, (socket.gethostbyname(server), 53))
        reply = udp.recv(4096)
    if reply[:2] != qid.to_bytes(2, "big"):
        raise ValueError("DNS reply for another query")
    rcode = reply[3] & 0x0F
    answers = int.from_bytes(reply[6:8], "big")
    return rcode == 0 and answers > 0


def wait_for_dns(host, deadline):
    """Poll the authoritative nameservers until `host` exists; log progress."""
    start = time.monotonic()
    next_note, last = start + 30, None
    attempt = 0
    while time.monotonic() < deadline:
        server = AUTHORITATIVE[attempt % len(AUTHORITATIVE)]
        attempt += 1
        try:
            if authoritative_has(host, server):
                logger.info(
                    f"Tunnel name published after {time.monotonic() - start:.0f} s"
                )
                return
            last = "not published yet"
        except OSError as e:  # includes socket.timeout
            last = f"{type(e).__name__}: {e}"
        except ValueError as e:
            last = str(e)
        if time.monotonic() >= next_note:
            logger.info(
                f"Waiting for Cloudflare to publish the tunnel name "
                f"({time.monotonic() - start:.0f} s, {last})"
            )
            next_note += 30
        time.sleep(2)
    raise SystemExit(
        f"Tunnel name {host} was not published within {TUNNEL_DNS_WAIT} s (last: {last})"
    )


def public_head(host, path, resolver=DOH_RESOLVERS[0]):
    """HEAD https://host/path, resolving `host` with a DNS-over-HTTPS `resolver`."""
    answer = request(
        "GET",
        resolver,
        {"name": host, "type": "A"},
        headers={"accept": "application/dns-json"},
        timeout=10,
    )
    ips = [a["data"] for a in answer.get("Answer", []) if a.get("type") == 1]
    if not ips:
        raise ValueError(f"{host} not in public DNS yet")
    ip = ips[0]
    ctx = ssl.create_default_context()
    with socket.create_connection((ip, 443), timeout=10) as raw:
        with ctx.wrap_socket(raw, server_hostname=host) as tls:
            tls.sendall(
                f"HEAD {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n".encode()
            )
            status_line = tls.recv(4096).split(b"\r\n", 1)[0].decode()
    return int(status_line.split()[1])


class tunnel:
    """Context manager: a public https URL for `video`, closed on exit."""

    def __init__(self, video: Path):
        self.video = video

    def __enter__(self):
        try:
            return self._open()
        except BaseException:
            self.__exit__()
            raise

    def _open(self):
        exe = shutil.which("cloudflared") or shutil.which(
            r"C:\Program Files (x86)\cloudflared\cloudflared.exe"
        )
        if not exe:
            raise SystemExit(
                "cloudflared not found: winget install --id Cloudflare.cloudflared -e"
            )
        handler, route = file_handler(self.video, secrets.token_urlsafe(24))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        port = self.server.server_address[1]

        self.proc = subprocess.Popen(
            # http2 (TCP 7844) instead of the default QUIC (UDP 7844): on networks that
            # drop UDP the quick-tunnel URL is issued but never connects.
            [
                exe,
                "tunnel",
                "--no-autoupdate",
                "--protocol",
                "http2",
                "--url",
                f"http://127.0.0.1:{port}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        found = {}
        self.log = deque(maxlen=40)

        def scan():  # cloudflared prints the URL to stderr; keep draining it after
            for line in self.proc.stderr:
                self.log.append(line.rstrip())
                m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
                if m and "url" not in found:
                    found["url"] = m[0]

        threading.Thread(target=scan, daemon=True).start()
        deadline = time.monotonic() + 60
        while "url" not in found:
            if self.proc.poll() is not None or time.monotonic() > deadline:
                raise SystemExit("cloudflared did not produce a tunnel URL")
            time.sleep(0.5)
        url = found["url"] + route

        # Cloudflare publishes the hostname's DNS record well after the tunnel connects:
        # 87-271 s in Dec 2026, the cause of the "never became reachable" failures. Wait
        # for it at the authoritative nameservers (no caching), and only then ask public
        # resolvers, so none of them caches an early "not found" (NXDOMAIN, up to a
        # minute). Then confirm end to end through public DNS, as Instagram will fetch:
        # Windows' own resolver would still hold its cached miss.
        host = urllib.parse.urlsplit(url).hostname
        path = urllib.parse.urlsplit(url).path
        wait_for_dns(host, time.monotonic() + TUNNEL_DNS_WAIT)
        deadline = time.monotonic() + 90
        attempt, last = 0, None
        while True:
            resolver = DOH_RESOLVERS[attempt % len(DOH_RESOLVERS)]
            attempt += 1
            try:
                status = public_head(host, path, resolver)
                if status == 200:
                    break
                last = f"HTTP {status}"
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
                last = f"{type(e).__name__}: {e}"
            if time.monotonic() > deadline:
                tail = "\n".join(self.log)
                raise SystemExit(
                    f"Tunnel URL never became reachable (last: {last})\n{tail}"
                )
            time.sleep(3)
        logger.info(f"Serving {self.video.name} at {found['url']}/...")
        return url

    def _stop_proc(self):
        if getattr(self, "proc", None) and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __exit__(self, *exc):
        self._stop_proc()
        if getattr(self, "server", None):
            self.server.shutdown()
            self.server.server_close()
        logger.info("Tunnel closed")


# --- schedule, caption, video -------------------------------------------------------------


def schedule_row(date: dt.date):
    """Return (line index, cells) of the SCHEDULE.md row for `date`."""
    lines = SCHEDULE_PATH.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.startswith(f"| {date.isoformat()} |"):
            return i, [c.strip() for c in line.strip().strip("|").split("|")]
    raise SystemExit(f"No row for {date} in SCHEDULE.md")


def set_status(date: dt.date, status: str):
    i, cells = schedule_row(date)
    cells[-1] = status
    lines = SCHEDULE_PATH.read_text(encoding="utf-8").splitlines()
    lines[i] = "| " + " | ".join(cells) + " |"
    SCHEDULE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def caption_for(script: Path) -> str:
    """The module docstring with hard line wraps joined, paragraph breaks kept."""
    doc = ast.get_docstring(ast.parse(script.read_text(encoding="utf-8")))
    if not doc:
        raise SystemExit(f"{script} has no module docstring (the caption)")
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", doc.strip())]
    # Keep the "Made with" line and the hashtags as separate lines in the last block.
    tail = paragraphs[-1]
    tail = re.sub(r"\s+(?=#)", " ", tail)
    tail = re.sub(r"(\.)\s+(#)", r"\1\n\2", tail, count=1)
    paragraphs[-1] = tail
    return "\n\n".join(paragraphs)


def script_constant(script: Path, name: str):
    """A module-level literal constant of the figure script (e.g. COVER_SECONDS), or None."""
    for node in ast.parse(script.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            try:
                return ast.literal_eval(node.value)
            except ValueError:
                return None
    return None


def video_duration(video: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return float(out.stdout.strip() or 0)


def check_caption(caption: str):
    problems = []
    if len(caption) > MAX_CAPTION:
        problems.append(f"caption is {len(caption)} chars (max {MAX_CAPTION})")
    tags = re.findall(r"#\w+", caption)
    if len(tags) > MAX_HASHTAGS:
        problems.append(f"{len(tags)} hashtags (max {MAX_HASHTAGS})")
    return problems


def video_stream(video: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
         "-of", "json", str(video)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return (json.loads(out.stdout).get("streams") or [{}])[0]


def has_old_colours(video: Path) -> bool:
    """Encoded before `images_to_video` used BT.709: BT.601 and not labelled."""
    return video_stream(video).get("color_space", "unknown") == "unknown"


def colour_corrected(video: Path) -> Path:
    """`<name>_bt709.mp4`: the video with BT.709 colours, labelled as such, so players show
    the colours of the frames. Encoded from the PNGs like a new master when they are all
    there, otherwise converted from the MP4. The soundtrack is copied untouched."""
    out = video.with_name(f"{video.stem}_bt709.mp4")
    logger.info(f"Correcting the colours of an older encode into {out.name}")
    frames = video.parent / "frames"
    count = len(list(frames.glob("frame*.png")))
    if count and str(count) == video_stream(video).get("nb_frames"):
        images_to_video(frames, out.name, probe_fps(video), crf=18)
        if has_audio(video):
            silent = out.with_name(f"{out.stem}_silent.mp4")
            out.replace(silent)
            add_audio_to_video(silent, video, out, copy=True)
            silent.unlink()
        return out
    run_ffmpeg(
        ["ffmpeg", "-y", "-i", str(video), "-map", "0:v:0", "-map", "0:a?",
         "-vf", "scale=in_color_matrix=bt601:in_range=tv:out_color_matrix=bt709"
         ":out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,format=yuv420p",
         "-c:v", "libx264", "-preset", "medium", "-crf", "14", *BT709_TAGS,
         "-c:a", "copy", "-movflags", "+faststart", str(out)],
        f"correct the colours of {video.name}",
    )  # fmt: skip
    return out


def video_bitrate(video: Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=bit_rate", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return int(out.stdout.strip() or 0)


def compliant_copy(video: Path) -> Path:
    """`<name>_ig.mp4`: HEVC capped at 24 Mbps, from the PNG frames when they exist (one
    generation of loss instead of two), audio copied from the master."""
    out = video.with_name(f"{video.stem}_ig.mp4")
    frames = video.parent / "frames" / "frame%04d.png"
    fps = probe_fps(video)
    source = (
        ["-framerate", fps, "-i", str(frames)]
        if (video.parent / "frames" / "frame0000.png").exists()
        else ["-i", str(video)]
    )
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        *source, "-i", str(video),
        "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v", "libx265", "-preset", "slow", "-crf", "12",
        "-x265-params",
        "vbv-maxrate=24000:vbv-bufsize=24000:keyint=120:open-gop=0:log-level=error",
        "-tag:v", "hvc1", "-color_primaries", "bt709", "-colorspace", "bt709",
        "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart",
        str(out),
    ]  # fmt: skip
    logger.info(f"Encoding {out.name} (about a minute)")
    subprocess.run(cmd, check=True)
    return out


def probe_fps(video: Path) -> str:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return out.stdout.strip()


def probe(video: Path):
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-of", "json",
            "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate",
            "-show_entries", "format=duration,size",
            str(video),
        ],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    info = json.loads(out.stdout)
    streams = {s["codec_type"]: s for s in info["streams"]}
    v, a = streams.get("video", {}), streams.get("audio")
    duration = float(info["format"]["duration"])
    size = int(info["format"]["size"])
    summary = (
        f"{v.get('codec_name')} {v.get('width')}x{v.get('height')} "
        f"@ {v.get('r_frame_rate')}, {duration:.2f} s, {size / 1e6:.1f} MB, "
        f"audio: {a['codec_name'] if a else 'none'}"
    )
    problems = []
    if v.get("codec_name") not in ("h264", "hevc"):
        problems.append(f"video codec {v.get('codec_name')} (needs h264/hevc)")
    if (v.get("width"), v.get("height")) != (1080, 1920):
        problems.append("not 1080x1920")
    if not 3 <= duration <= 900:
        problems.append(f"duration {duration:.1f} s outside 3 s - 15 min")
    if size > MAX_BYTES:
        problems.append(f"file is {size / 1e6:.0f} MB (max {MAX_BYTES / 1e6:.0f})")
    if a and a["codec_name"] != "aac":
        problems.append(f"audio codec {a['codec_name']} (needs aac)")
    return summary, problems


def check_ready(video: Path, script: Path):
    """
    (problems, warnings) that make a valid video the wrong one to post: made from an
    older version of its script, a low-fps preview, or without its soundtrack.
    """
    problems, warnings = [], []
    fps = float(Fraction(probe_fps(video)))
    if abs(fps - 60) > 0.01:
        problems.append(f"{fps:g} fps, not 60 (a preview?)")
    if not has_audio(video):
        problems.append("no soundtrack")
    changed = changed_since_render(video.parent, script)
    if changed is None:
        if script.stat().st_mtime > video.stat().st_mtime:
            warnings.append(
                f"{script.name} was saved after this video was made, and the video is too "
                "old to say what changed: check that it shows the current version"
            )
        return problems, warnings
    stale, unclear = changed
    if stale:
        problems.append(f"script changed since the render ({', '.join(stale)})")
    if unclear:
        warnings.append(
            f"changed after the frames were rendered: {', '.join(unclear)}. Fine if that "
            "only affects the music, otherwise render again"
        )
    return problems, warnings


def has_audio(video: Path) -> bool:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return bool(out.stdout.strip())


def reel_paths(script: Path):
    """The output folder's name and the video `main.py` makes from `script`: the module
    path minus its top package (lab/2026/1212_orion.py -> 20261212_orion), so a variant
    script posts its own render."""
    name = "".join(script.relative_to(ROOT).with_suffix("").parts[1:])
    return name, ROOT / "outputs" / name / f"{name}.mp4"


# --- main ---------------------------------------------------------------------------------


def client(env):
    token = env.get("IG_ACCESS_TOKEN")
    if not token:
        raise SystemExit(f"IG_ACCESS_TOKEN missing from {ENV_PATH}")
    return Instagram(token, env.get("IG_API_VERSION", "v23.0"), env.get("IG_USER_ID"))


@logger.catch(reraise=False, onerror=lambda _: sys.exit(1))
def main():
    parser = argparse.ArgumentParser(
        description="Publish a scheduled Reel to Instagram."
    )
    parser.add_argument(
        "date", nargs="?", help="posting date YYYY-MM-DD (default today)"
    )
    parser.add_argument("--dry-run", action="store_true", help="checks only, no upload")
    parser.add_argument(
        "--force", action="store_true", help=f"post even if not '{READY}', outdated, not 60 fps or silent"
    )
    parser.add_argument(
        "--check", action="store_true", help="verify the token and exit"
    )
    parser.add_argument("--refresh-token", action="store_true", help="extend the token")
    parser.add_argument(
        "--cover-seconds", type=float, help="frame for the grid cover (thumb_offset)"
    )
    parser.add_argument(
        "--collab", help="comma-separated usernames to invite as co-authors (max 3)"
    )
    parser.add_argument(
        "--drive-file",
        help="ID of the video in Google Drive, shared by link: Instagram fetches it from "
        "there instead of through a tunnel",
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    env = read_env()

    if args.check:
        me = client(env).me()
        logger.success(f"Token OK: @{me['username']} ({me.get('account_type')}), "
                       f"user id {me['user_id']}")  # fmt: skip
        return
    if args.refresh_token:
        result = client(env).refresh_token()
        write_env_value("IG_ACCESS_TOKEN", result["access_token"])
        days = int(result.get("expires_in", 0)) / 86400
        logger.success(f"Token refreshed, valid for {days:.0f} more days")
        return

    date = dt.date.fromisoformat(args.date) if args.date else dt.date.today()
    _, cells = schedule_row(date)
    title, status = cells[-2], cells[-1]
    script = ROOT / cells[-3].strip("`")
    _, video = reel_paths(script)
    logger.info(f"{date} {title or '(untitled)'}: status '{status}'")

    if status == "posted":
        raise SystemExit(f"{date} is already marked posted")
    if status != READY and not args.force:
        raise SystemExit(
            f"{date} is '{status}', not '{READY}' (use --force to post anyway)"
        )
    if not video.exists():
        raise SystemExit(f"Missing {video}: run the full render first")

    caption = caption_for(script)
    summary, problems = probe(video)
    problems += check_caption(caption)
    not_ready, warnings = check_ready(video, script)
    if args.force:
        warnings += not_ready
    else:
        problems += [f"{p} (--force to post anyway)" for p in not_ready]
    recolour = has_old_colours(video)
    if recolour:
        warnings.append("older encode: its colours are corrected in a copy when posting")
    extra = {}
    cover = args.cover_seconds
    if cover is None:
        cover = script_constant(script, "COVER_SECONDS")
    if cover is not None:
        if not 0 <= cover < video_duration(video):
            problems.append(f"cover at {cover}s is outside the video")
        extra["thumb_offset"] = str(int(round(cover * 1000)))
    collab = args.collab.split(",") if args.collab else None
    if collab is None:
        collab = script_constant(script, "COLLABORATORS")
    collab = [c.strip().lstrip("@") for c in collab or [] if c.strip()]
    if len(collab) > 3:
        problems.append(f"{len(collab)} collaborators (max 3)")
    if collab:
        extra["collaborators"] = json.dumps(collab)
    print(f"\n----- caption ({len(caption)} chars) -----\n{caption}\n{'-' * 30}")
    logger.info(f"Video: {video.relative_to(ROOT)} | {summary}")
    logger.info(
        f"Cover: {f'{cover:g} s' if cover is not None else 'Instagram default'} | "
        f"collaborators: {', '.join('@' + c for c in collab) or 'none'}"
    )
    for warning in warnings:
        logger.warning(warning)
    if problems:
        raise SystemExit("Not postable: " + "; ".join(problems))
    video_url = None
    if args.drive_file:
        # An older encode must already be in Drive as its colour-corrected copy.
        if recolour:
            video = video.with_name(f"{video.stem}_bt709.mp4")
            if not video.exists():
                raise SystemExit(f"Missing {video}: make it and copy it to Drive first")
        video_url = drive_url(args.drive_file, video)
        logger.info(f"Drive file {args.drive_file} matches {video.name}")
    if args.dry_run:
        logger.success("Dry run OK, nothing uploaded")
        return

    if recolour and not video_url:
        video = colour_corrected(video)
    media_id, permalink = client(env).publish_reel(video, caption, extra, video_url)
    set_status(date, "posted")
    logger.success(
        f"Published {media_id}: {permalink}  (SCHEDULE.md row set to posted)"
    )


if __name__ == "__main__":
    main()

"""Live mono capture, on-device analysis, and online catalog recognition."""

import asyncio
from collections import deque
from contextlib import asynccontextmanager, suppress
from email.utils import parsedate_to_datetime
from importlib import metadata
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import wave

import numpy as np

from .library import canonical


SAMPLE_RATE = 16_000
WINDOW_SECONDS = 12
MIN_PASSAGE_SECONDS = 8
MANUAL_PASSAGE_FLOOR_DB = -86
QUERY_HOP = 5
MAX_MATCH_AGE = 18
LOCKED_LOOKUP_DELAY = 60
MISS_DELAYS = (30, 60, 120)
LIMIT_DELAYS = (90, 180, 360, 720, 1440, 1800)
RECOGNITION_MODES = ("auto", "manual", "local")
BLOCK_SECONDS = 0.25
BLOCK_BYTES = int(SAMPLE_RATE * BLOCK_SECONDS * 2)
WINDOW_BLOCKS = round(WINDOW_SECONDS / BLOCK_SECONDS)
HANN = np.hanning(512).astype("f4")
BAND_STARTS = [2, 4, 7, 11, 17, 25, 37, 55, 79, 109, 152]
LOG = logging.getLogger(__name__)


def _wav(pcm):
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        writer.writeframes(pcm)
    return output.getvalue()


@asynccontextmanager
async def _shazam():
    try:
        version = metadata.version("shazamio")
    except metadata.PackageNotFoundError:
        version = None
    if version != "0.9.0":
        raise MissingShazam("Install shazamio==0.9.0 in the Deckhand environment.")
    from aiohttp_retry import ExponentialRetry
    from shazamio import Shazam
    from shazamio.client import HTTPClient

    client = HTTPClient(retry_options=ExponentialRetry(attempts=1))
    retry_after = None
    async def track_limit(session, context, event):
        nonlocal retry_after
        if event.response.status == 429:
            retry_after = _cooldown(event.response.headers.get("Retry-After"))
    client.trace_config.on_request_end.append(track_limit)
    try:
        async with Shazam(http_client=client) as shazam:
            try:
                yield shazam
            except Exception as error:
                if retry_after is not None or type(error).__name__ == "RateLimited":
                    raise CatalogCooldown(retry_after or 90) from error
                raise
    finally:
        await client.close()


async def house_chart():
    """Return actual Shazam global house chart rows; errors propagate to the cache owner."""
    async with _shazam() as client:
        rows = await asyncio.wait_for(client.top_world_genre_tracks("house"), timeout=12)
    return [{"title": row.title, "artist": row.artist, "rank": row.rank} for row in rows]


def catalog_artwork(track):
    if isinstance(track, dict):
        images = track.get("images") or {}
        return images.get("coverart") or images.get("coverarthq")
    return track.photo_url


async def lookup_artwork(title, artist):
    """Resolve cover art by tagged title and artist without sending audio."""
    async with _shazam() as client:
        rows = await client.search_tracks_via_itunes(f"{artist} {title}", limit=3)
    for row in rows:
        name = row.get("subtitle") if isinstance(row, dict) else row.subtitle
        song = row.get("title") if isinstance(row, dict) else row.title
        if canonical(name) == canonical(artist) and canonical(song) == canonical(title):
            if artwork := catalog_artwork(row):
                return artwork
    return None


async def artist_tracks(artist):
    """Resolve genuine catalog titles by the playing artist through the pinned client."""
    async with _shazam() as client:
        rows = await client.search_tracks_via_itunes(artist, limit=4)
    output = []
    for rank, row in enumerate(rows, 1):
        name = row.get("subtitle", "")
        if not row.get("key") or not row.get("title") or artist.casefold() != name.casefold():
            continue
        preview = next((action.get("uri") for action in (row.get("hub") or {}).get("actions", [])
                        if action.get("type") == "uri" and action.get("uri", "").startswith("https://")), None)
        output.append({"id":str(row["key"]), "title":row["title"], "artist":name,
                       "rank":rank, "source":"artist", "genre":(row.get("genres") or {}).get("primary"),
                       "artwork":catalog_artwork(row),
                       "preview":preview, "catalog":f'https://www.shazam.com/track/{row["key"]}'})
    return output


def _finite_number(value):
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


class CatalogCooldown(RuntimeError):
    def __init__(self, seconds):
        self.seconds = seconds
        super().__init__('Shazam requested a pause')


def _cooldown(value):
    if value:
        try:
            delay = int(value)
        except (TypeError, ValueError):
            try:
                delay = parsedate_to_datetime(value).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                delay = 90
        return max(90, delay)
    return 90


class MissingShazam(RuntimeError):
    """The pinned catalog client cannot load in this environment."""


def _track_from_answer(answer):
    if not isinstance(answer, dict) or not isinstance(answer.get("matches"), list):
        raise ValueError("Unrecognized Shazam response.")
    if not answer["matches"]:
        return None
    track = answer.get("track")
    match = answer["matches"][0]
    if not isinstance(track, dict) or not isinstance(match, dict):
        raise ValueError("Missing Shazam track metadata.")
    if not track.get("key") or not track.get("title"):
        raise ValueError("Incomplete Shazam track metadata.")
    return {
        "id": str(track["key"]),
        "title": str(track["title"]),
        "artist": str(track.get("subtitle") or ""),
        "offset": _finite_number(match.get("offset")),
        "time_skew": _finite_number(match.get("timeskew")),
        "genre": (track.get("genres") or {}).get("primary"),
        "artwork": catalog_artwork(track),
    }


class MatchState:
    def __init__(self):
        self.clear()

    def clear(self, status="listening"):
        self.status = status
        self.track = None
        self.window_end = None

    def accept(self, track, window_end):
        if track is None:
            self.clear("reacquiring" if self.track else "listening")
            return
        if self.window_end is not None and window_end <= self.window_end:
            return
        consistent = (
            self.track is not None and self.track["id"] == track["id"]
            and window_end - self.window_end <= MAX_MATCH_AGE
        )
        self.status = "locked" if consistent else "candidate"
        self.track = track
        self.window_end = window_end

    def expire(self, now):
        if self.window_end is not None and now - self.window_end > MAX_MATCH_AGE:
            self.clear("reacquiring")


def _describe_block(pcm):
    samples = np.frombuffer(pcm, dtype="<i2").astype("f4") / 32768.0
    samples -= samples.mean()
    rms = float(np.sqrt(np.mean(samples * samples)))
    frames = samples[:7 * 512].reshape(7, 512) * HANN
    power = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).mean(axis=0)
    bands = np.add.reduceat(power[:224], BAND_STARTS)
    return 20 * math.log10(max(rms, 1.e-6)), np.sqrt(bands / max(bands.sum(), 1.e-12))


def _activity(evidence, floor):
    """Use level or timbre changes across a passage to distinguish quiet music from hiss."""
    if len(evidence) < 4:
        return 0., False
    levels = np.array([entry[0] for entry in evidence])
    audible = np.count_nonzero(levels > floor) * BLOCK_SECONDS
    if audible < 1.:
        return audible, False
    profiles = np.stack([entry[1] for entry in evidence])
    spectral_change = np.linalg.norm(np.diff(profiles, axis=0), axis=1)
    low, high = np.percentile(levels, [10, 90])
    return audible, bool(high > floor and (high - low >= 3.2 or np.percentile(spectral_change, 75) > .24))


def _preferred_device(listing):
    """Select a stable ALSA card ID, preferring an external USB capture device."""
    cards = []
    for line in listing.splitlines():
        match = re.match(r"card \d+: ([^\s]+) \[.*?\], device (\d+):", line)
        if match and "loopback" not in line.lower():
            cards.append(("usb" in line.lower(), f"plughw:CARD={match[1]},DEV={match[2]}"))
    return next((name for usb, name in cards if usb), cards[0][1] if cards else "default")


def _mac_audio_inputs(inputs):
    devices = [{"id":"auto", "label":"Mac default audio input"}]
    for item in inputs:
        index, name = item["index"], item["name"]
        if name.startswith("index:") or name.isdecimal() or name in ("auto", "default") or sum(
            row["name"] == name for row in inputs
        ) > 1:
            devices.append({"id":f"index:{index}", "label":f"{name} ({index})"})
        else:
            devices.append({"id":name, "label":name})
    return devices


async def list_mac_audio_inputs():
    """Enumerate audio devices without opening a capture stream."""
    process = None
    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "deckhand.macos_capture", "--list", stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL)
        listing, _ = await asyncio.wait_for(process.communicate(), 3)
        return _mac_audio_inputs(json.loads(listing) if process.returncode == 0 else [])
    except (OSError, ValueError, asyncio.TimeoutError):
        return _mac_audio_inputs([])
    finally:
        if process:
            await _stop(process)


async def _stop(process):
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.terminate()
        try:
            await asyncio.wait_for(process.communicate(), 1)
        except asyncio.TimeoutError:
            with suppress(ProcessLookupError):
                process.kill()
            await process.communicate()


class LiveEngine:
    """All public methods operate on the app event loop; analysis runs off-loop."""

    def __init__(self, analyzer, callback, device="auto", input_file=None, cooldown_file=None,
                 recognition_mode="auto", has_local_match=None):
        if recognition_mode not in RECOGNITION_MODES:
            raise ValueError("Unknown recognition mode.")
        self.recognition_mode = recognition_mode
        self.has_local_match = has_local_match
        self.mode_revision = 0
        self.analyzer = analyzer
        self.callback = callback
        self.device = device
        self.input_file = Path(input_file) if input_file else None
        self.capture_revision = 0
        self.capture_process = None
        self.blocks = deque(maxlen=int(30 / BLOCK_SECONDS))
        self.end_time = 0.0
        self.generation = 0
        self.matches = MatchState()
        self.features = {}
        self.level = 0.0
        self.mic = "starting"
        self.input_name = str(self.input_file or device)
        if self.selectable_audio_input and device in ("auto", "default"):
            self.input_name = "Mac default audio input"
        self.capture_detail = ""
        self.recognition_detail = ""
        self.analysis_detail = ""
        self.quiet_blocks = 0
        self.quiet_level = float(os.getenv("DECKHAND_QUIET_LEVEL", "0.012"))
        self.noise_floor_db = 20 * math.log10(max(self.quiet_level / 40, 1.e-6))
        self.evidence = deque(maxlen=WINDOW_BLOCKS)
        self.last_arrival = 0.
        self.block_count = 0
        self.quiet_boundary = 0
        self.audible_seconds = 0.
        self.active_window = False
        self.request_pending = False
        self.manual_confirmation = False
        self.in_flight = False
        self.lookup_task = None
        self.attempts = 0
        self.last_attempt = None
        self.last_query_audible_seconds = None
        self.last_attempt_mono = 0.
        self.last_result = None
        self.last_match = None
        self.last_outcome = None
        self.last_http_status = None
        self.retry_until = 0.
        self.limit_until = 0.
        self.next_auto = 0.
        self.misses = 0
        self.limit_count = 0
        self.cooldown_file = Path(cooldown_file) if cooldown_file else None
        if self.cooldown_file:
            try:
                saved = json.loads(self.cooldown_file.read_text())
                deadline = float(saved["until"] if isinstance(saved, dict) else saved)
                strikes = int(saved.get("strikes", 1)) if isinstance(saved, dict) else 1
                self.limit_count = max(1, min(len(LIMIT_DELAYS), strikes))
                if math.isfinite(deadline) and deadline > time.time():
                    self.limit_until = time.monotonic() + deadline - time.time()
                    self.last_outcome, self.last_http_status = "rate_limited", 429
            except (FileNotFoundError, ValueError, KeyError, TypeError, OverflowError):
                pass
            except OSError as error:
                LOG.warning("Could not read Shazam cooldown: %s", error)
        self.started = time.monotonic()

    @property
    def selectable_audio_input(self):
        return sys.platform == "darwin" and self.input_file is None

    def audio_input(self):
        if not self.selectable_audio_input:
            return None
        return {"device": "auto" if self.device == "default" else self.device, "name": self.input_name}

    def set_audio_input(self, device, label):
        if not self.selectable_audio_input or self.audio_input()["device"] == device:
            return
        self.device = device
        self.input_name = label
        self.capture_revision += 1
        self._reset_input()
        self.mic = "starting"
        self.capture_detail = "Opening the selected audio input."
        self.last_match = None
        self.last_query_audible_seconds = None
        if not self._retry_in():
            self.last_outcome = None
            self.last_http_status = None
        self.next_auto = 0.
        self.misses = 0
        if self.lookup_task:
            self.lookup_task.cancel()
        if self.capture_process and self.capture_process.returncode is None:
            with suppress(ProcessLookupError):
                self.capture_process.terminate()
        self._publish()

    def _pcm(self, seconds):
        size = min(int(max(0, seconds) * SAMPLE_RATE) * 2, BLOCK_BYTES * self.blocks.maxlen)
        if not size or not self.blocks:
            return b""
        nblocks = (size + BLOCK_BYTES - 1) // BLOCK_BYTES
        return b"".join(list(self.blocks)[-nblocks:])[-size:]

    def latest_samples_with_time(self, seconds=WINDOW_SECONDS):
        """Return float32 mono at 16 kHz and monotonic time at the end of the samples."""
        pcm = self._pcm(seconds)
        return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0, self.end_time

    def latest_samples(self, seconds=WINDOW_SECONDS):
        return self.latest_samples_with_time(seconds)[0]

    def _retry_in(self):
        return max(0, math.ceil(max(self.retry_until, self.limit_until) - time.monotonic()))

    @property
    def catalog_rate_limited(self):
        return time.monotonic() < self.limit_until

    def note_rate_limit(self, seconds):
        """Respect the longest current deadline across recognition and catalog discovery."""
        now = time.monotonic()
        if not self.catalog_rate_limited:
            self.limit_count = min(len(LIMIT_DELAYS), self.limit_count + 1)
        seconds = max(seconds, LIMIT_DELAYS[self.limit_count - 1])
        self.limit_until = max(self.limit_until, now + seconds)
        if self.cooldown_file:
            try:
                with tempfile.NamedTemporaryFile(mode="w", dir=self.cooldown_file.parent, delete=False) as out:
                    json.dump({"until":time.time() + (self.limit_until-now), "strikes":self.limit_count}, out)
                os.replace(out.name, self.cooldown_file)
            except OSError as error:
                LOG.warning("Could not save Shazam cooldown: %s", error)

    def _catalog_responded(self):
        if self.limit_count and not self.catalog_rate_limited:
            self.limit_count = 0
            if self.cooldown_file:
                try:
                    self.cooldown_file.unlink(missing_ok=True)
                except OSError as error:
                    LOG.warning("Could not clear Shazam cooldown: %s", error)

    def set_recognition_mode(self, mode):
        if mode not in RECOGNITION_MODES:
            raise ValueError("Unknown recognition mode.")
        if mode != self.recognition_mode:
            self.recognition_mode = mode
            self.mode_revision += 1
            self.request_pending = self.manual_confirmation = False
            if self.lookup_task:
                self.lookup_task.cancel()
            self.matches.clear()
            if mode == "local":
                self.last_match = None
            self._publish()

    def _window_seconds(self):
        return min(WINDOW_SECONDS, len(self.blocks) * BLOCK_SECONDS)

    def _manual_passage_seconds(self):
        fresh = min(WINDOW_BLOCKS, self.block_count - self.quiet_boundary)
        if fresh <= 0:
            return 0.0
        return sum(db >= MANUAL_PASSAGE_FLOOR_DB for db, _ in list(self.evidence)[-fresh:]) * BLOCK_SECONDS

    def _fresh(self):
        return self.mic in ("connected", "replay") and time.monotonic() - self.last_arrival < 1.5

    def _phase(self):
        if self.mic not in ("connected", "replay"):
            return "waiting_input"
        if self.recognition_mode == "local":
            return "local_only"
        if self._retry_in():
            return "cooldown" if self.catalog_rate_limited else "error"
        if self.in_flight:
            return "querying"
        if self.has_local_match and self.has_local_match():
            return "local_match"
        if self._window_seconds() < WINDOW_SECONDS:
            return "collecting"
        if self.recognition_mode == "manual":
            if self.matches.status in ("candidate", "locked"):
                return self.matches.status
            if self.last_outcome == "no_match" and self.last_result and time.time() - self.last_result < MAX_MATCH_AGE:
                return "no_match"
            if self._manual_passage_seconds() < MIN_PASSAGE_SECONDS:
                return "waiting_for_passage"
            return "manual"
        if self.quiet_blocks >= 8 or not self.active_window:
            return "quiet"
        if self.matches.status in ("candidate", "locked"):
            return self.matches.status
        if self.audible_seconds < MIN_PASSAGE_SECONDS:
            return "waiting_for_passage"
        if self.last_outcome == "no_match":
            return "no_match"
        return "ready"

    def request_recognition(self):
        if self.recognition_mode == "local":
            return {"accepted":False, "reason":"Library-only recognition uses your local library."}
        if not self._fresh() or self._window_seconds() < WINDOW_SECONDS:
            return {"accepted":False, "reason":"Collecting a fresh microphone sample."}
        if self._retry_in():
            return {"accepted":False, "reason":"Waiting for the catalog retry timer."}
        if self.in_flight or self.request_pending:
            return {"accepted":False, "reason":"A lookup is already in progress."}
        if self.attempts and time.monotonic() - self.last_attempt_mono < QUERY_HOP:
            return {"accepted":False, "reason":"Waiting for a new microphone sample."}
        if self._manual_passage_seconds() < MIN_PASSAGE_SECONDS or not any(
            db >= MANUAL_PASSAGE_FLOOR_DB for db, _ in list(self.evidence)[-8:]
        ):
            return {"accepted":False, "reason":"Play a clear passage for at least eight seconds, then try again."}
        self.request_pending = True
        return {"accepted":True, "reason":"Lookup queued."}

    def _lookup_due(self):
        if self.recognition_mode == "local" or not self._fresh() or self._window_seconds() < WINDOW_SECONDS:
            return False
        now = time.monotonic()
        if self._retry_in() or (self.attempts and now - self.last_attempt_mono < QUERY_HOP):
            return False
        if self.request_pending:
            return True
        if now < self.next_auto or (self.has_local_match and self.has_local_match()):
            return False
        if self.recognition_mode == "manual":
            return (self.manual_confirmation and self.matches.status == "candidate"
                    and self._manual_passage_seconds() >= MIN_PASSAGE_SECONDS)
        return self.active_window and self.audible_seconds >= MIN_PASSAGE_SECONDS

    def _publish(self):
        now = time.monotonic()
        self.matches.expire(now)
        phase = self._phase()
        status = self.matches.status
        if self.mic == "unavailable":
            status = "unavailable"
        elif phase in ("cooldown", "error"):
            status = "catalog_unavailable"
        elif status == "catalog_unavailable":
            status = "listening"
        if phase == "cooldown":
            detail = "Shazam is limiting lookups. Local recognition is available."
        elif phase == "error":
            detail = self.recognition_detail or "Waiting for the catalog retry timer."
        elif phase == "querying":
            detail = "Checking this microphone sample with Shazam."
        elif phase == "collecting":
            detail = "Collecting a fresh microphone sample."
        elif phase == "waiting_for_passage":
            detail = "Collecting a longer passage with audible music."
        elif phase == "quiet":
            detail = "Waiting for a changing audio signal."
        elif phase == "no_match":
            detail = "Shazam returned no match for this passage."
        elif phase == "manual":
            detail = "Listening for tracks in your library. Choose Identify now to search Shazam."
        elif phase in ("local_only", "local_match"):
            detail = "Matching against your local library."
        else:
            detail = ""
        track = self.matches.track
        self.callback({
            "status": status, "track": dict(track) if track else None,
            "mic": self.mic, "input_name": self.input_name, "level": self.level,
            "features": self.features, "timestamp": time.time(), "elapsed": now - self.started,
            "capture_end_mono": self.end_time, "match_end_mono": self.matches.window_end,
            "detail": self.capture_detail or detail or self.analysis_detail,
            "recognition": {"phase":phase, "mode":self.recognition_mode,
                            "auto_retry_in":max(0, math.ceil(self.next_auto - now)) if self.recognition_mode == "auto" else 0,
                            "window_seconds":self._window_seconds(),
                            "required_seconds":WINDOW_SECONDS, "attempts":self.attempts,
                            "last_attempt_at":self.last_attempt, "last_result_at":self.last_result,
                            "last_match":dict(self.last_match) if self.last_match else None,
                            "last_outcome":self.last_outcome, "last_http_status":self.last_http_status,
                            "retry_in":self._retry_in(), "audible_seconds":self.audible_seconds,
                            "manual_audible_seconds":self._manual_passage_seconds(),
                            "required_audible_seconds":MIN_PASSAGE_SECONDS,
                            "last_query_audible_seconds":self.last_query_audible_seconds,
                            "input_dbfs":round(self.evidence[-1][0],1) if self.evidence else None},
        })

    async def _capture_command(self):
        if self.input_file:
            if not self.input_file.is_file():
                raise FileNotFoundError("Replay file could not be found.")
            return ["ffmpeg", "-nostdin", "-loglevel", "error", "-re", "-i",
                    str(self.input_file.resolve()), "-vn", "-ac", "1", "-ar",
                    str(SAMPLE_RATE), "-f", "s16le", "pipe:1"]
        name = self.device
        if sys.platform == "darwin":
            if name in ("auto", "default"):
                self.input_name = "Mac default audio input"
            elif not name.startswith("index:"):
                self.input_name = name
            return [sys.executable, "-m", "deckhand.macos_capture", "--device", name]
        display_name = None
        if name == "auto" and shutil.which("pactl"):
            route = await asyncio.create_subprocess_exec(
                "pactl", "get-default-source", stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL)
            try:
                response, _ = await asyncio.wait_for(route.communicate(), 2)
                source = response.decode(errors="replace").strip()
                if route.returncode == 0 and source.startswith("alsa_input.usb-"):
                    name, display_name = "pulse", source
            except asyncio.TimeoutError:
                pass
            finally:
                await _stop(route)
        if name == "auto":
            probe = await asyncio.create_subprocess_exec(
                "arecord", "-l", stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL, env={**os.environ, "LC_ALL": "C"})
            try:
                stdout, _ = await asyncio.wait_for(probe.communicate(), 3)
            finally:
                await _stop(probe)
            name = _preferred_device(stdout.decode(errors="replace"))
        self.input_name = display_name or name
        return ["arecord", "-q", "-D", name, "-t", "raw", "-f", "S16_LE",
                "-r", str(SAMPLE_RATE), "-c", "1"]

    def _reset_input(self):
        self.generation += 1
        self.blocks.clear()
        self.evidence.clear()
        self.block_count = self.quiet_boundary = 0
        self.last_arrival = self.audible_seconds = 0.
        self.request_pending = self.active_window = False
        self.manual_confirmation = False
        self.features = {}
        self.end_time = self.level = 0.0
        self.quiet_blocks = 0
        self.matches.clear()

    def _receive(self, pcm, arrival):
        if self.last_arrival and arrival - self.last_arrival > 1.5:
            self._reset_input()
        self.last_arrival = arrival
        self.end_time = max(arrival - .4, min(self.end_time + BLOCK_SECONDS, arrival)) if self.end_time else arrival
        self.blocks.append(pcm)
        self.block_count += 1
        db, profile = _describe_block(pcm)
        self.level = min(1., 4 * 10 ** (db / 20)) if db > -120 else 0.
        self.evidence.append((db, profile))
        _, tail_active = _activity(list(self.evidence)[-8:], self.noise_floor_db)
        if tail_active:
            self.quiet_blocks = 0
        elif len(self.evidence) >= 8:
            self.quiet_blocks += 1
            if self.quiet_blocks == 8:
                self.generation += 1
                self.quiet_boundary = max(0, self.block_count - 8)
                self.matches.clear()
                self.features = {}
        fresh = self.block_count - self.quiet_boundary
        self.audible_seconds, active = _activity(list(self.evidence)[-fresh:], self.noise_floor_db)
        self.active_window = active and self.audible_seconds >= 4 and self.quiet_blocks < 8
        self.capture_detail = ""
        self.mic = "replay" if self.input_file else "connected"
        self._publish()

    async def _capture(self):
        while True:
            process = None
            revision = self.capture_revision
            try:
                command = await self._capture_command()
                process = await asyncio.create_subprocess_exec(
                    *command, stdout=asyncio.subprocess.PIPE,
                    stderr=None if self.selectable_audio_input else asyncio.subprocess.DEVNULL)
                self.capture_process = process
                while revision == self.capture_revision:
                    pcm = await asyncio.wait_for(process.stdout.readexactly(BLOCK_BYTES), 5)
                    if revision == self.capture_revision:
                        self._receive(pcm, time.monotonic())
            except (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError) as error:
                if revision != self.capture_revision:
                    continue
                self._reset_input()
                self.mic = "unavailable"
                if isinstance(error, FileNotFoundError) and error.filename:
                    self.capture_detail = f"Audio capture needs {error.filename}."
                elif self.input_file:
                    self.capture_detail = "Replay ended or could not be read. Retrying."
                elif sys.platform == "darwin":
                    self.capture_detail = (
                        "Mac audio input unavailable. Check Sound → Input and allow microphone access "
                        "for the app that started Deckhand in System Settings → Privacy & Security → Microphone."
                    )
                else:
                    self.capture_detail = "Microphone stream unavailable. Check the ALSA input."
                self._publish()
            finally:
                self.capture_process = None
                if process:
                    await _stop(process)
            if revision == self.capture_revision:
                await asyncio.sleep(2)

    async def _analyze(self):
        while True:
            await asyncio.sleep(4)
            samples, end = self.latest_samples_with_time()
            if self.quiet_blocks >= 8 or samples.size < 4 * SAMPLE_RATE or time.monotonic() - end > 1.5:
                continue
            generation = self.generation
            try:
                result = await asyncio.to_thread(self.analyzer.analyze, samples)
                if generation == self.generation:
                    self.features = result
                    self.analysis_detail = ""
            except Exception as error:
                self.features = {}
                self.analysis_detail = f"Local analysis unavailable ({type(error).__name__})."

    def _query_pcm(self):
        pcm = self._pcm(WINDOW_SECONDS)
        if self.quiet_boundary:
            usable = (self.block_count - self.quiet_boundary) * BLOCK_BYTES
            if usable < len(pcm):
                pcm = bytes(len(pcm) - usable) + (pcm[-usable:] if usable else b"")
        samples = np.frombuffer(pcm, dtype="<i2").astype("f4")
        samples -= samples.mean()
        peak = float(np.max(np.abs(samples)))
        if peak > 1:
            samples *= min(32., 18000. / peak)
        return _wav(samples.clip(-32768,32767).astype("<i2").tobytes())

    async def _catalog_lookup(self, wav):
        try:
            async with _shazam() as client:
                return await asyncio.wait_for(client.recognize(wav), 12)
        except CatalogCooldown as error:
            self.note_rate_limit(error.seconds)
            raise

    async def _recognize(self):
        backoff = QUERY_HOP
        while True:
            while not self._lookup_due():
                await asyncio.sleep(.25)
            explicit_request = self.request_pending
            self.request_pending = False
            self.manual_confirmation = False
            revision = self.mode_revision
            end, generation = self.end_time, self.generation
            self.in_flight = True
            self.last_attempt = time.time()
            self.last_query_audible_seconds = (
                self._manual_passage_seconds() if explicit_request or self.recognition_mode == "manual"
                else self.audible_seconds
            )
            self.last_attempt_mono = time.monotonic()
            self.attempts += 1
            try:
                self.lookup_task = asyncio.create_task(self._catalog_lookup(self._query_pcm()))
                self._publish()
                answer, = await asyncio.gather(self.lookup_task, return_exceptions=True)
                if isinstance(answer, asyncio.CancelledError):
                    self.last_outcome = "stale"
                    continue
                if isinstance(answer, BaseException):
                    raise answer
                self._catalog_responded()
                self.last_http_status = 200
                backoff = QUERY_HOP
                if revision != self.mode_revision or generation != self.generation or time.monotonic() - end > MAX_MATCH_AGE:
                    self.last_outcome = "stale"
                    self.recognition_detail = ""
                    continue
                track = _track_from_answer(answer)
                self.matches.accept(track, end)
                self.recognition_detail = ""
                if track:
                    self.misses = 0
                    self.last_outcome = "matched"
                    interval = QUERY_HOP
                    if self.matches.status == "locked":
                        self.last_match = {"title":track["title"], "artist":track["artist"], "at":time.time()}
                        interval = LOCKED_LOOKUP_DELAY
                    if self.recognition_mode == "manual" and self.matches.status == "candidate":
                        if explicit_request:
                            self.manual_confirmation = True
                        else:
                            self.matches.clear()
                            self.last_outcome = "unconfirmed"
                else:
                    self.misses = min(self.misses + 1, len(MISS_DELAYS))
                    interval = MISS_DELAYS[self.misses - 1]
                    self.last_outcome = "no_match"
                self.next_auto = max(time.monotonic() + .5, self.last_attempt_mono + interval)
            except Exception as error:
                if isinstance(error, CatalogCooldown):
                    self.matches.clear("catalog_unavailable")
                    self.last_outcome, self.last_http_status = "rate_limited", 429
                    self.recognition_detail = "Shazam is limiting lookups. Local analysis is available."
                elif revision == self.mode_revision:
                    self.matches.clear("catalog_unavailable")
                    self.last_http_status = None
                    self.retry_until = time.monotonic() + backoff
                    backoff = min(60, backoff * 2)
                    self.last_outcome = "timeout" if isinstance(error, asyncio.TimeoutError) else "error"
                    if isinstance(error, (ImportError, MissingShazam)):
                        self.recognition_detail = "Install shazamio==0.9.0 for recognition."
                    else:
                        self.recognition_detail = f"Shazam unavailable ({type(error).__name__}). Retrying."
            finally:
                self.lookup_task = None
                self.in_flight = False
                self.last_result = time.time()
                self._publish()

    async def run(self):
        workers = [asyncio.create_task(fn()) for fn in (self._capture, self._recognize, self._analyze)]
        try:
            await asyncio.gather(*workers)
        finally:
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

"""Deckhand dashboard and audio pipeline."""
import asyncio
from contextlib import asynccontextmanager
from functools import lru_cache
import hashlib
import json
import logging
import os
import re
import subprocess
from pathlib import Path
import tempfile
import time
from urllib.parse import quote, urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field
from typing import Annotated, Literal

from .alignment import RATE, describe, match_excerpt, read_audio
from .beats import beat_state, build_beat_grid
from .library import (Library, browser_preview, canonical, discovery_id, energy_direction, metadata, rank_evidence,
                      rank_track, song_key, taste_profile, taste_score, track_energy, track_labels, transition_evidence)
from .live import CatalogCooldown, LiveEngine, house_chart, artist_tracks, list_mac_audio_inputs, lookup_artwork
from .music import MusicAnalyzer
from .transitions import TransitionLearning

LOG = logging.getLogger('deckhand')
STATIC = Path(__file__).parent / 'static'
DEFAULT_DIR = Path(os.getenv('XDG_DATA_HOME', Path.home() / '.local/share')) / 'deckhand'
EXTENSIONS = {'.aif', '.aiff', '.flac', '.wav', '.mp3', '.m4a', '.ogg', '.opus', '.aac'}
BROWSER_AUDIO = {'.mp3':'audio/mpeg', '.wav':'audio/wav', '.flac':'audio/flac',
                 '.m4a':'audio/mp4', '.ogg':'audio/ogg', '.opus':'audio/ogg'}
MAX_BYTES = 200 * 1024 * 1024
HISTORY_CONFIRMATION_WINDOW = 45
RECOMMENDATION_FIELDS = ('bpm', 'key', 'energy', 'styles', 'genres', 'mood', 'moods', 'embedding')


def public_track(track):
    return {k:v for k,v in track.items() if k in {
        'id','title','artist','bpm','key','energy','styles','status','error','duration','reason',
        'at','mood','moods','genre','genres','feedback','confirmed','source','preview','catalog',
        'cue_count','score','artwork'}}


def https_artwork(value):
    if not isinstance(value, str):
        return None
    try:
        url = urlsplit(value)
    except ValueError:
        return None
    return value if url.scheme == 'https' and url.hostname and not url.username and not url.password else None


def waveform(audio, width=256):
    if not len(audio):
        return []
    points = np.arange(min(width, len(audio)), dtype=np.int64) * len(audio) // min(width, len(audio))
    peaks = np.maximum(np.maximum.reduceat(audio, points), -np.minimum.reduceat(audio, points))
    scale = float(peaks.max())
    return np.round(peaks / scale, 3).tolist() if scale > 0 else peaks.tolist()


def waveform_bands(audio, width=768):
    """Return normalized amplitude and relative bass, mid and treble per timeline bin."""
    frame_size, hop = 1024, 512
    if not len(audio):
        return []
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(audio, (0, max(0, frame_size - len(audio)))) if len(audio) < frame_size else audio,
        frame_size)[::hop]
    count = min(width, len(frames))
    window = np.hanning(frame_size).astype('f4')
    frequencies = np.fft.rfftfreq(frame_size, 1 / RATE)
    edges = np.searchsorted(frequencies, (30, 250, 2400))
    powers = np.zeros((count, 3))
    for start in range(0, len(frames), 512):
        block = frames[start:start + 512] * window
        power = np.abs(np.fft.rfft(block, axis=1)) ** 2
        bands = np.add.reduceat(power, edges, axis=1)
        columns = np.arange(start, start + len(block)) * count // len(frames)
        np.add.at(powers, columns, bands)
    magnitudes = np.sqrt(powers)
    totals = magnitudes.sum(axis=1, keepdims=True)
    balance = np.divide(magnitudes, totals, out=np.zeros_like(magnitudes), where=totals > 0)
    return np.round(np.column_stack((waveform(audio, count), balance)), 3).tolist()


@lru_cache(maxsize=24)
def legacy_waveform(path, with_bands):
    audio = read_audio(path)
    return waveform(audio), waveform_bands(audio) if with_bands else []


FilterLabel = Annotated[str, Field(max_length=120)]
FilterSelection = FilterLabel | Annotated[list[FilterLabel], Field(max_length=32)]


class Direction(BaseModel):
    direction: Literal['hold','raise','lower']


class RecognitionMode(BaseModel):
    mode: Literal['auto', 'manual', 'local']


class AudioInput(BaseModel):
    device: str = Field(min_length=1, max_length=240)


class Identity(BaseModel):
    id: str = Field(min_length=1, max_length=200)


class SaveTrack(Identity):
    title: str = Field(min_length=1, max_length=350)
    artist: str = Field(default='', max_length=350)


class Feedback(SaveTrack):
    value: Literal[-1, 0, 1]


class TransitionChoice(BaseModel):
    token: str = Field(min_length=1, max_length=64)
    chosen_id: str = Field(min_length=1, max_length=200)


class RecommendationFilters(BaseModel):
    genre: FilterSelection = ''
    mood: FilterSelection = ''


class Cue(BaseModel):
    time: float = Field(ge=0, lt=1800, allow_inf_nan=False)
    label: str = Field(min_length=1, max_length=80)


class Booth:
    def __init__(self, root, device, input_file):
        self.store = Library(root)
        self.transitions = TransitionLearning(self.store)
        self.model_dir = Path(os.getenv('DECKHAND_MODELS', self.store.root / 'models'))
        self.analyzer = MusicAnalyzer(self.model_dir)
        model_names = '-'.join(sorted(p.stem for p in self.model_dir.glob('*.onnx')))
        drop_path = self.model_dir / 'drop-classifier.json'
        drop_version = hashlib.sha256(drop_path.read_bytes()).hexdigest()[:12] if drop_path.is_file() else 'bundled'
        self.analysis_version = f'v2-{model_names}-{drop_version}'
        if self.analyzer.cue_model_version != 'baseline':
            self.analysis_version += f'-cue-{self.analyzer.cue_model_version}'
        self.aligned = None
        self.pending_match = None
        self.live_beat = None
        self.live = LiveEngine(
            self.analyzer, self.update_live, device=device, input_file=input_file,
            cooldown_file=self.store.root / 'shazam-cooldown.txt',
            recognition_mode=self.store.setting(
                'recognition_mode', os.getenv('DECKHAND_DEFAULT_RECOGNITION_MODE', 'auto')),
            has_local_match=self.has_local_match,
        )
        if self.live.selectable_audio_input and device == 'auto':
            self.live.device = self.store.setting('audio_input_device', device)
            if self.live.device != 'auto':
                self.live.input_name = self.live.device
        self.snapshot = dict(status='listening', mic='starting', track=None, features={}, level=0.,
                             detail='Opening the audio input.')
        self.direction = self.store.setting('direction', 'hold')
        self.filters = self.store.setting('recommendation_filters', {'genre':'', 'mood':''})
        self.started_at = time.time()
        self.chart = self.store.setting('chart', [])
        self.chart_detail = ''
        self.tracks = []
        self.refs = {}
        self.last_song = ''
        self.last_confirmed_track = self.store.setting('last_confirmed_track', {})
        self.artist_cache = self.store.setting('artist_discovery', {})
        self.artwork_cache = self.store.setting('artwork_cache', {})
        self.artwork_lock = asyncio.Lock()
        self.preview_lock = asyncio.Lock()
        self.next_artwork_lookup = 0.
        self.last_seen = 0.
        self.last_play_generation = None
        self.history_seq = None
        self.history_confirmed = False
        self.history_has_energy = False
        self.last_feature_save = 0.
        self.heard_features = {}
        self.recommendation_anchor = None
        self.recommendation_context = {}
        self.recommendation_sample = None
        prior = self.store.rows('SELECT id,title,artist,at,source,analysis FROM history '
                                'WHERE confirmed=1 ORDER BY seq DESC LIMIT 100')
        if prior and not self.last_confirmed_track:
            self.last_confirmed_track = dict(public_track(prior[0]), confirmed=True)
        for song in reversed(prior):
            features = json.loads(song['analysis'])
            self.heard_features[song_key(song)] = features
            self.anchor_recommendations(song, features)
        self.chart_lock = asyncio.Lock()
        self.mode_lock = asyncio.Lock()
        self.discovery_jobs = []
        self.reload_crate()
        self.reanalysis = [track['id'] for track in self.tracks if track['status'] == 'ready'
                           and track.get('_model_version') != self.analysis_version]

    def reload_crate(self):
        self.tracks = self.store.tracks()
        ready = {t['id'] for t in self.tracks if t['status'] == 'ready'}
        self.refs = {ident: ref for ident, ref in self.refs.items() if ident in ready}
        for t in self.tracks:
            if t['status'] == 'ready' and t['id'] not in self.refs:
                try:
                    self.refs[t['id']] = np.load(self.store.refs / (t['id'] + '.npy'), mmap_mode='r')
                except (OSError, ValueError):
                    self.store.write("UPDATE tracks SET status='queued' WHERE id=?", (t['id'],))
                    t['status'] = 'queued'

    def update_live(self, snapshot):
        self.snapshot = snapshot
        if snapshot.get('mic') not in ('connected','replay') or self.live.quiet_blocks >= 8:
            self.aligned = self.pending_match = None
            self.live_beat = None
        status, current, local, _ = self.resolve()
        live_features = snapshot.get('features')
        features = live_features or {}
        if current and status in ('candidate', 'locked'):
            self.remember(current, features, confirmed=status == 'locked', local=local)
        if status != 'locked' and self.live.active_window and live_features is not self.recommendation_sample:
            self.anchor_recommendations(current or {}, features)
        self.recommendation_sample = live_features

    def anchor_recommendations(self, track, features):
        energy = track_energy(features)
        if energy:
            self.recommendation_context = features
            self.recommendation_anchor = {'id':track.get('id'), 'title':track.get('title'),
                                          'artist':track.get('artist'), 'energy':energy}

    def has_local_match(self):
        return self.aligned is not None and 0 <= time.monotonic() - self.aligned[1] <= 5

    def resolve(self):
        s = self.snapshot
        status, cloud = s.get('status'), s.get('track')
        if not self.has_local_match() or s.get('mic') not in ('connected','replay'):
            return status, cloud, None, s.get('detail')
        match, at = self.aligned
        delta = time.monotonic() - at
        local = next((t for t in self.tracks if t['id'] == match.track_id), None)
        if not local:
            return status, cloud, None, s.get('detail')
        if cloud and status in ('candidate', 'locked'):
            def title_root(track):
                return canonical(re.split(r'\s*[(\[]|\s+[-–]\s+', track.get('title',''))[0])
            local_artist = canonical(local.get('artist'))
            cloud_artist = canonical(cloud.get('artist'))
            if title_root(local) != title_root(cloud) or (
                local_artist and cloud_artist and local_artist != cloud_artist
            ):
                return 'reacquiring', None, None, 'Two tracks may be audible. Waiting for a clear match.'
        position = match.position + delta * match.rate
        current = {**public_track(local), 'position': position, 'source': 'crate'}
        section = next((part for part in local.get('sections', [])
                        if part['start'] <= position < part['end']), None)
        if section:
            current['section'] = section['label']
        artwork = cloud.get('artwork') if cloud and status in ('candidate', 'locked') else None
        if not artwork and self.last_confirmed_track.get('id') == local['id']:
            artwork = self.last_confirmed_track.get('artwork')
        if artwork:
            current['artwork'] = artwork
        return 'locked', current, local, 'Matched the audio to your local edit.'

    def remember(self, track, features, confirmed=True, local=None):
        identity = song_key(track)
        now = time.monotonic()
        source = 'crate' if track.get('source') == 'crate' else 'shazam'
        if local:
            reference = {key:local[key] for key in RECOMMENDATION_FIELDS if key in local}
            features = {**features}
            for key, value in reference.items():
                if not features.get(key):
                    features[key] = value
        has_energy = bool(track_energy(features))
        same_stream = self.last_play_generation == self.live.generation
        history_gap = 75 if source == 'shazam' and same_stream else HISTORY_CONFIRMATION_WINDOW
        new_play = identity != self.last_song or now - self.last_seen > history_gap
        if new_play:
            pending = self.store.db.execute(
                'SELECT seq FROM history WHERE id=? AND source=? AND confirmed=0 AND at>=? ORDER BY seq DESC LIMIT 1',
                (track['id'], source, time.time() - HISTORY_CONFIRMATION_WINDOW),
            ).fetchone()
            if pending:
                self.history_seq = pending['seq']
                self.history_confirmed = self.history_has_energy = False
            else:
                self.history_seq = self.store.add_history(track, features, confirmed, source)
                self.history_confirmed = confirmed
                self.history_has_energy = has_energy
            self.last_feature_save = now
        if confirmed and not self.history_confirmed:
            self.store.write('UPDATE history SET id=?,title=?,artist=?,analysis=?,confirmed=1,source=? WHERE seq=?',
                             (track['id'], track['title'], track.get('artist', ''),
                              json.dumps(features), source, self.history_seq))
            self.history_confirmed = True
            self.history_has_energy = has_energy
            self.last_feature_save = now
        elif confirmed and has_energy and (not self.history_has_energy or now - self.last_feature_save > 10):
            self.store.write('UPDATE history SET analysis=? WHERE seq=?', (json.dumps(features), self.history_seq))
            self.history_has_energy = True
            self.last_feature_save = now
        if confirmed:
            identified = dict(id=track['id'], title=track['title'], artist=track.get('artist', ''),
                              confirmed=True, source=source)
            artwork = track.get('artwork')
            if not artwork and self.last_confirmed_track.get('id') == track['id']:
                artwork = self.last_confirmed_track.get('artwork')
            if artwork:
                identified['artwork'] = artwork
            if new_play or any(self.last_confirmed_track.get(key) != value for key, value in identified.items()):
                self.last_confirmed_track = dict(identified, at=time.time())
                self.store.set('last_confirmed_track', self.last_confirmed_track)
        if confirmed and (has_energy or features.get('embedding')):
            self.heard_features[identity] = features
            if len(self.heard_features) > 200:
                self.heard_features.pop(next(iter(self.heard_features)))
            self.anchor_recommendations(track, features)
        self.last_song, self.last_seen = identity, now
        self.last_play_generation = self.live.generation

    async def align(self):
        last_time = 0.
        while True:
            await asyncio.sleep(2.)
            if not self.refs or self.live.quiet_blocks >= 8 or self.snapshot.get('mic') not in ('connected','replay'):
                self.aligned = self.pending_match = None
                continue
            samples, end = self.live.latest_samples_with_time(10)
            if end <= last_time or time.monotonic() - end > 3.:
                self.aligned = self.pending_match = None
                continue
            last_time = end
            generation = self.live.generation
            try:
                match = await asyncio.to_thread(match_excerpt, samples, list(self.refs.items()))
            except (ValueError, OSError) as error:
                LOG.warning('Local alignment: %s', error)
                match = None
            if self.live.generation != generation or self.live.quiet_blocks >= 8:
                self.aligned = self.pending_match = None
                continue
            previous = self.pending_match
            self.pending_match = (match, end) if match else None
            self.aligned = None
            if not (previous and match and time.monotonic() - end <= 5):
                continue
            old, prev_time = previous
            if (old.track_id == match.track_id and end - prev_time < 8 and
                abs(match.position - old.position - match.rate*(end-prev_time)) < .85):
                self.aligned = (match, end)

    async def track_beats(self):
        last_end = 0.
        while True:
            await asyncio.sleep(2.5)
            if not self.live.active_window:
                continue
            if self.has_local_match() and any(
                t.get('beat_grid') for t in self.tracks if t['id'] == self.aligned[0].track_id
            ):
                continue
            samples, end = self.live.latest_samples_with_time(16)
            if end <= last_end or time.monotonic() - end > 1.5:
                continue
            last_end, generation = end, self.live.generation
            try:
                grid = await asyncio.to_thread(build_beat_grid, samples)
            except ValueError as error:
                LOG.debug('Live beat analysis: %s', error)
                grid = None
            if generation == self.live.generation and grid:
                self.live_beat = (grid, end, len(samples) / RATE)

    def beat_readout(self, current, local):
        now = time.monotonic()
        if self.snapshot.get('mic') not in ('connected', 'replay'):
            return None
        if local is not None and local.get('beat_grid'):
            match, end = self.aligned
            state = beat_state(local['beat_grid'], current['position'], rate=match.rate, source='file')
            if state:
                return dict(state, valid_for=max(0., 5. - (now - end)))
        if self.live_beat is not None:
            grid, end, duration = self.live_beat
            age = now - end
            if 0 <= age < 5:
                state = beat_state(grid, duration + age, source='live')
                if state:
                    return dict(state, valid_for=5. - age)
        return None

    async def imports(self):
        while True:
            rows = self.store.rows("SELECT id,path FROM tracks WHERE status='queued' ORDER BY rowid LIMIT 1")
            refreshing = not rows and bool(self.reanalysis)
            if refreshing:
                rows = self.store.rows("SELECT id,path FROM tracks WHERE id=? AND status='ready'",
                                       (self.reanalysis.pop(0),))
            if not rows:
                await asyncio.sleep(.75)
                continue
            item = rows[0]
            ident, path = item['id'], Path(item['path'])
            if not refreshing:
                self.store.write("UPDATE tracks SET status='analyzing' WHERE id=?", (ident,))
                self.reload_crate()
            try:
                analysis = await asyncio.to_thread(self.analyzer.analyze_file, path)
                analysis['_model_version'] = self.analysis_version
                def index():
                    audio = read_audio(path)
                    grid = build_beat_grid(audio, bpm_hint=analysis.get('bpm'))
                    if not refreshing:
                        signature = describe(audio)
                        out = self.store.refs / (ident + '.npy')
                        with tempfile.NamedTemporaryFile(dir=self.store.refs, delete=False) as tmp:
                            np.save(tmp, signature)
                        os.replace(tmp.name, out)
                    return grid, waveform(audio), waveform_bands(audio)
                analysis['beat_grid'], analysis['waveform'], analysis['waveform_bands'] = await asyncio.to_thread(index)
                self.store.save_analysis(ident, analysis)
            except Exception as error:
                LOG.warning('Import failed for %s: %s', ident[:12], error)
                if not refreshing:
                    self.store.write("UPDATE tracks SET status='error',error=? WHERE id=?",
                                     ('Could not analyze this file. Check the audio format and import again.', ident))
            self.reload_crate()

    async def charts(self):
        async with self.chart_lock:
            try:
                fetched = await asyncio.wait_for(house_chart(), timeout=18)
                if fetched:
                    self.chart = [dict(t, id=discovery_id(t)) for t in fetched]
                    self.store.set('chart', self.chart)
                    self.store.set('chart_updated', time.time())
                    self.chart_detail = ''
                else:
                    self.chart_detail = 'House chart is empty. Deckhand will retry.'
            except CatalogCooldown as error:
                self.live.note_rate_limit(error.seconds)
                self.chart_detail = 'Showing cached discoveries while Shazam pauses requests.'
            except Exception as error:
                self.chart_detail = 'House chart offline. Showing any cached discoveries.'
                LOG.info('Chart refresh unavailable: %s', type(error).__name__)

    async def discovery_worker(self):
        while True:
            age = time.time() - self.store.setting('chart_updated', 0.)
            if not self.live.catalog_rate_limited and (age >= 6*3600 or not self.chart):
                await self.charts()
            await asyncio.sleep(300)

    async def artist_worker(self):
        while True:
            await asyncio.sleep(5)
            if self.live.catalog_rate_limited:
                continue
            artist = self.discovery_artist()
            cache = self.artist_cache.get(artist, {})
            if not artist or time.time() < cache.get('next', 0):
                continue
            try:
                rows = await asyncio.wait_for(artist_tracks(artist), timeout=15)
                self.artist_cache[artist] = {'next':time.time() + 86400, 'tracks':rows}
            except CatalogCooldown as error:
                self.live.note_rate_limit(error.seconds)
                continue
            except Exception as exc:
                LOG.info('Artist discovery unavailable: %s', type(exc).__name__)
                self.artist_cache[artist] = {'next': time.time()+900, 'tracks':cache.get('tracks', [])}
            if len(self.artist_cache) > 150:
                self.artist_cache.pop(min(self.artist_cache, key=lambda a:self.artist_cache[a]['next']))
            self.store.set('artist_discovery', self.artist_cache)

    def discovery_artist(self):
        return (self.last_confirmed_track.get('artist') or '').strip()

    async def artwork_for(self, track_id):
        related = self.artist_cache.get(self.discovery_artist(), {}).get('tracks', [])
        catalog = [*related, *self.chart]
        track = next((entry for entry in self.tracks if entry['id'] == track_id), None)
        if not track:
            track = next((entry for entry in catalog if discovery_id(entry) == track_id), None)
        if not track:
            saved = self.store.rows('SELECT title,artist FROM saved WHERE id=?', (track_id,))
            track = saved[0] if saved else None
        if not track or not track.get('title') or not track.get('artist'):
            return None

        identity = song_key(track)
        for match in [self.last_confirmed_track, *catalog]:
            if song_key(match) == identity and (artwork := https_artwork(match.get('artwork'))):
                return artwork
        async with self.artwork_lock:
            cached = self.artwork_cache.get(identity)
            if cached and cached['expires'] > time.time():
                return https_artwork(cached['url'])
            if self.live.recognition_mode == 'local' or self.live.catalog_rate_limited:
                return None
            delay = self.next_artwork_lookup - time.monotonic()
            if delay > 3.2:
                return None
            if delay > 0:
                await asyncio.sleep(delay)
            if self.live.recognition_mode == 'local' or self.live.catalog_rate_limited:
                return None
            self.next_artwork_lookup = time.monotonic() + 3.2
            try:
                artwork = https_artwork(await asyncio.wait_for(lookup_artwork(track['title'], track['artist']), timeout=10))
            except CatalogCooldown as error:
                self.live.note_rate_limit(error.seconds)
                return None
            except Exception as error:
                LOG.debug('Cover lookup unavailable: %s', type(error).__name__)
                self.next_artwork_lookup = time.monotonic() + 30
                return None
            self.artwork_cache.pop(identity, None)
            self.artwork_cache[identity] = {'url':artwork, 'expires':time.time() + (7 * 86400 if artwork else 86400)}
            while len(self.artwork_cache) > 400:
                self.artwork_cache.pop(next(iter(self.artwork_cache)))
            self.store.set('artwork_cache', self.artwork_cache)
            return artwork

    def start_discovery(self):
        if self.live.recognition_mode == 'auto':
            self.discovery_jobs = [asyncio.create_task(worker()) for worker in
                                   (self.discovery_worker, self.artist_worker)]

    async def stop_discovery(self):
        for job in self.discovery_jobs:
            job.cancel()
        await asyncio.gather(*self.discovery_jobs, return_exceptions=True)
        self.discovery_jobs = []

    async def set_recognition_mode(self, mode):
        async with self.mode_lock:
            if mode == self.live.recognition_mode:
                return
            self.store.set('recognition_mode', mode)
            self.live.set_recognition_mode(mode)
            await self.stop_discovery()
            self.start_discovery()

    def state(self):
        now = time.time()
        s = dict(self.snapshot)
        live_features = s.get('features') or {}
        s['features'] = {k:v for k,v in live_features.items() if k != 'embedding'}
        status, current, local, detail = self.resolve()
        s.update(status=status, track=current, detail=detail, cue=None,
                 beat=self.beat_readout(current, local))
        if local is not None:
            match, _ = self.aligned
            current.update(rate=match.rate, confidence=match.score)
            for field, future in zip(('cue', 'following_cue'),
                                     (c for c in self.markers(local) if c['time'] > current['position'])):
                s[field] = {**future, 'seconds':(future['time']-current['position'])/match.rate}
        history = self.store.rows('SELECT id,title,artist,at,confirmed,source,analysis FROM history '
                                  'ORDER BY seq DESC LIMIT 100')
        played = self.store.rows('SELECT id,title,artist,at,confirmed,source FROM history '
                                 'WHERE confirmed=1 ORDER BY seq DESC LIMIT 100')
        confirmations = {}
        for entry in played:
            confirmations.setdefault(entry['id'], entry['at'])
        history = [entry for entry in history if entry['confirmed'] or not
                   0 <= confirmations.get(entry['id'], 0) - entry['at'] <= HISTORY_CONFIRMATION_WINDOW]
        last_track = self.last_confirmed_track or next(iter(played or history), None)
        if last_track is not None:
            last_track = dict(last_track, confirmed=bool(last_track['confirmed']))
        saved_rows = self.store.rows('SELECT * FROM saved ORDER BY rowid DESC')
        saved = [{k:item[k] for k in ('id', 'title', 'artist')} for item in saved_rows]
        feedback = {row['song']: row for row in self.store.rows('SELECT * FROM feedback ORDER BY rowid DESC')}
        saved_ids = {song_key(item): item['id'] for item in saved}
        owned = {song_key(t) for t in self.tracks}
        recent = {song_key(p) for p in played if now-p['at'] < 45*60}
        if current:
            recent.add(song_key(current))
        known_tracks = {song_key(t): {**t, **self.heard_features.get(song_key(t), {})}
                        for t in [*saved, *played, *feedback.values()]}
        known_tracks.update({song_key(t): t for t in self.tracks if t['status'] == 'ready'})
        profile = taste_profile(known_tracks, played, saved, feedback)
        options = {'genre':{}, 'mood':{}}
        selections = {}
        for field in options:
            value = self.filters.get(field, '')
            selections[field] = {canonical(label) for label in ([value] if isinstance(value, str) else value)
                                 if label}

        def visible(track):
            keep = True
            for field in options:
                labels = {canonical(label):label for label in track_labels(track, field)}
                options[field].update(labels)
                selected = selections[field]
                keep = keep and (not selected or bool(selected.intersection(labels)))
            return keep

        def annotated(track):
            return dict(track, feedback=feedback.get(song_key(track), {}).get('value', 0))

        context = self.recommendation_context

        def ranked_reason(track, reason, direction):
            priority, label = energy_direction(context, track, direction)
            if self.recommendation_anchor:
                details = reason.split(' · ') if reason != 'From your crate' else []
                reason = ' · '.join(dict.fromkeys([label, *details]))
            return priority, reason

        artist = self.discovery_artist()
        related = self.artist_cache.get(artist, {}).get('tracks', [])
        catalog = {song_key(item): item for item in [*self.chart, *related]}
        energy_groups = {direction:[] for direction in ('lower', 'hold', 'raise')}

        def rank_library(track, direction, display, preference):
            evidence = transition_evidence(context, track, direction)
            similarity, reason = rank_evidence(evidence)
            adjustment = self.transitions.adjustment(evidence)
            priority, reason = ranked_reason(track, reason, direction)
            score = similarity + adjustment
            match_score = round(min(1., max(0., score)) * 100) if context and reason != 'From your crate' else None
            if abs(adjustment) > .01:
                reason += ' · Learned preference'
            return priority, score + preference, {**display, 'reason':reason, 'score':match_score}

        ranked, alternatives = [], []
        for t in self.tracks:
            key = song_key(t)
            if t['status'] != 'ready' or not visible(t) or key in recent:
                continue
            display = public_track(annotated(t))
            artwork = catalog.get(key, {}).get('artwork')
            if artwork:
                display['artwork'] = artwork
            preference = taste_score(t, profile, feedback)
            result = rank_library(t, self.direction, display, preference)
            priority, score, pick = result
            if self.recommendation_anchor:
                for movement, group in energy_groups.items():
                    if energy_direction(context, t, movement)[0] == 2:
                        group.append(result if movement == self.direction else rank_library(t, movement, display, preference))
                        break
            if self.recommendation_anchor and priority != 2:
                measured = track_energy(t)
                if measured is not None:
                    closeness = {'lower':measured, 'raise':-measured,
                                 'hold':abs(measured - self.recommendation_anchor['energy'])}[self.direction]
                    alternatives.append((closeness, score, pick))
            else:
                ranked.append(result)
        ranked.sort(key=lambda row:(-row[0], -row[1]))
        alternatives.sort(key=lambda row:(row[0], -row[1]))
        discovery = []
        candidates = [*related, *(dict(row, genre='House') for row in self.chart)]
        seen = set()
        for row in candidates:
            key = song_key(row)
            if key in owned or key in seen:
                continue
            known = self.heard_features.get(key)
            candidate = {**row, **(known or {})}
            if not visible(candidate) or key in recent:
                continue
            score, reason = (rank_track(context,known,self.direction)
                             if known else (0., 'House chart'))
            if row.get('source') == 'artist':
                if not known:
                    reason = 'Also by ' + artist
                score += .18
            score += taste_score(candidate, profile, feedback)
            priority, reason = ranked_reason(candidate, reason, self.direction)
            if self.recommendation_anchor and priority not in (0, 2):
                continue
            seen.add(key)
            display = public_track(annotated(candidate))
            discovery.append((priority, score, {**display, 'id':saved_ids.get(key,discovery_id(row)),
                                                'reason':reason, 'rank':row['rank'], 'source':row.get('source')}))
        discovery.sort(key=lambda row:(-row[0], -row[1], row[2]['rank']))
        manual_cues = {}
        for cue in self.store.rows("SELECT track_id,time,label,'dj' AS source FROM markers"):
            manual_cues.setdefault(cue['track_id'], []).append(cue)
        library = [public_track(annotated(dict(t, cue_count=len(self.merge_markers(t, manual_cues.get(t['id'], []))))))
                   for t in self.tracks]
        history_entries = []
        for entry in history:
            features = json.loads(entry.pop('analysis'))
            display = {**features, **entry, 'confirmed':bool(entry['confirmed'])}
            history_entries.append(public_track(annotated(display) if song_key(entry) in feedback else display))
        saved_details = {}
        imported_tracks = {t['id']: t for t in self.tracks}
        for item in saved_rows:
            key = song_key(item)
            candidate = catalog.get(key, {})
            imported = imported_tracks.get(item['library_id'])
            saved_details[item['id']] = {**public_track({**candidate, **known_tracks.get(key, {})}),
                                         'at':item['at'], 'owned':key in owned or imported is not None}
        return {**s, 'last_track':last_track, 'direction':self.direction, 'model_status':self.model_name(live_features),
                'started_at':self.started_at, 'server_time':now,
                'recognition_mode':self.live.recognition_mode, 'recognition_library_count':len(self.refs),
                'audio_input':self.live.audio_input(),
                'recommendation_anchor':self.recommendation_anchor,
                'recommendation_filters':self.filters,
                'recommendation_options':{'genres':sorted(options['genre'].values(), key=str.casefold),
                                          'moods':sorted(options['mood'].values(), key=str.casefold)},
                'transition_learning':self.transitions.status(),
                'feedback':[dict(id=t['id'], title=t['title'], artist=t['artist'], feedback=t['value'])
                            for t in feedback.values()],
                'crate':[row[2] for row in ranked[:24]],
                'crate_fallback':[] if ranked else [row[2] for row in alternatives[:24]],
                'energy_groups':{direction:[row[2] for row in sorted(group, key=lambda row:-row[1])[:24]]
                                 for direction, group in energy_groups.items()},
                'discovery':[row[2] for row in discovery[:12]],
                'chart_detail':self.chart_detail if self.live.recognition_mode == 'auto' else
                               'Showing cached discoveries. Online discovery is paused.',
                'library':library, 'history':history_entries, 'saved_details':saved_details,
                'saved':[annotated(t) if song_key(t) in feedback else t for t in saved]}

    def model_name(self, features):
        if features.get('model'):
            return 'Discogs-EffNet · GPU' if features.get('model_provider') == 'NativeTensorRT' else 'Discogs-EffNet · ' + str(features.get('model_provider') or 'on-device')
        return getattr(self.analyzer, 'model_status', None) or 'Waiting for on-device analysis'

    def markers(self, track):
        manual = self.store.rows("SELECT time,label,'dj' AS source FROM markers WHERE track_id=?", (track['id'],))
        return self.merge_markers(track, manual)

    @staticmethod
    def merge_markers(track, manual):
        return sorted(manual + [c for c in track.get('cues',[]) if
                                all(abs(c['time'] - m['time']) > 2. for m in manual)],
                      key=lambda c:c['time'])


def make_app(root=None, device=None, input_file=None):
    @asynccontextmanager
    async def lifespan(app):
        booth = Booth(root or os.getenv('DECKHAND_DATA', DEFAULT_DIR),
                      device or os.getenv('DECKHAND_DEVICE', 'auto'),
                      input_file or os.getenv('DECKHAND_INPUT_FILE'))
        app.state.booth = booth
        jobs = [asyncio.create_task(f()) for f in
                (booth.live.run, booth.align, booth.track_beats, booth.imports)]
        booth.start_discovery()
        try:
            yield
        finally:
            for job in jobs:
                job.cancel()
            await booth.stop_discovery()
            await asyncio.gather(*jobs, return_exceptions=True)
            booth.store.db.close()

    app = FastAPI(title='Deckhand', lifespan=lifespan, docs_url=None, redoc_url=None)
    app.mount('/static', StaticFiles(directory=STATIC), name='static')

    @app.middleware('http')
    async def same_origin(request: Request, call_next):
        origin = request.headers.get('origin')
        if request.method == 'POST' and origin and urlsplit(origin).netloc != request.headers.get('host'):
            return JSONResponse({'detail':'Open Deckhand directly to change the set.'}, status_code=403)
        return await call_next(request)

    @app.get('/')
    async def home():
        return FileResponse(STATIC / 'index.html')

    @app.get('/api/health')
    async def health():
        b = app.state.booth
        return {'ok': True, 'mic': b.snapshot.get('mic'),'status':b.snapshot.get('status'),
                'model':b.model_name(b.snapshot.get('features') or {})}

    @app.get('/api/state')
    async def get_state():
        return app.state.booth.state()

    @app.post('/api/recognize')
    async def recognize():
        return app.state.booth.live.request_recognition()

    @app.get('/api/audio-inputs')
    async def audio_inputs():
        live = app.state.booth.live
        return {'devices':await list_mac_audio_inputs() if live.selectable_audio_input else []}

    @app.post('/api/audio-input')
    async def audio_input(body: AudioInput):
        booth = app.state.booth
        if not booth.live.selectable_audio_input:
            raise HTTPException(409, 'Audio input selection is available during live capture on Mac.')
        devices = await list_mac_audio_inputs()
        selected = next((item for item in devices if item['id'] == body.device), None)
        if selected is None:
            raise HTTPException(422, 'That audio input is unavailable. Select a connected input.')
        booth.store.set('audio_input_device', body.device)
        booth.live.set_audio_input(body.device, selected['label'])
        return booth.live.audio_input()

    @app.post('/api/recognition-mode')
    async def recognition_mode(body: RecognitionMode):
        await app.state.booth.set_recognition_mode(body.mode)
        return {'mode': body.mode}

    @app.post('/api/direction')
    async def direction(body: Direction):
        b = app.state.booth
        b.store.set('direction',body.direction)
        b.direction = body.direction
        return {'direction':body.direction}

    @app.post('/api/recommendation-filters')
    async def recommendation_filters(body: RecommendationFilters):
        b = app.state.booth
        def clean(value):
            return value.strip() if isinstance(value, str) else list(dict.fromkeys(x.strip() for x in value if x.strip()))
        filters = {'genre':clean(body.genre), 'mood':clean(body.mood)}
        b.store.set('recommendation_filters', filters)
        b.filters = filters
        return filters

    @app.post('/api/feedback')
    async def feedback(body: Feedback):
        if not canonical(body.title):
            raise HTTPException(422, 'Choose a track to rate.')
        app.state.booth.store.set_feedback({'id':body.id, 'artist':body.artist, 'title':body.title}, body.value)
        return {'ok':True}

    @app.get('/api/transition-pair')
    async def transition_pair():
        b = app.state.booth
        anchor = b.recommendation_anchor
        if not anchor or not canonical(anchor['title']):
            raise HTTPException(409, 'Play an identified track to compare what to play next.')
        group = {track['id']: track for track in b.state()['energy_groups'][b.direction]}
        candidates = [track for track in b.tracks if track['id'] in group]
        try:
            token, pair = b.transitions.offer(anchor, b.recommendation_context, b.direction, candidates)
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        return {'token':token, 'anchor':public_track(anchor), 'direction':b.direction,
                'tracks':[{**group[ident], 'preview':f'/api/library/{quote(ident, safe="")}/audio'} for ident in pair]}

    @app.post('/api/transition-choice')
    async def transition_choice(body: TransitionChoice):
        b = app.state.booth
        try:
            return b.transitions.choose(body.token, body.chosen_id, b.recommendation_anchor, b.direction)
        except ValueError as error:
            raise HTTPException(409, str(error)) from error

    @app.post('/api/save')
    async def save(body: SaveTrack):
        app.state.booth.store.write('INSERT INTO saved(id,title,artist,at) VALUES(?,?,?,?) '
                                    'ON CONFLICT(id) DO UPDATE SET title=excluded.title, artist=excluded.artist',
                                    (body.id,body.title,body.artist,time.time()))
        return {'ok':True}

    @app.post('/api/unsave')
    async def unsave(body: Identity):
        app.state.booth.store.write('DELETE FROM saved WHERE id=?',(body.id,))
        return {'ok':True}

    @app.post('/api/import')
    async def import_files(files: list[UploadFile] = File(...), saved_id: str = Form('')):
        b = app.state.booth
        if saved_id and (len(files) != 1 or not b.store.rows('SELECT id FROM saved WHERE id=?', (saved_id,))):
            raise HTTPException(400, 'Choose one audio file for a saved discovery.')
        result = []
        for upload in files:
            name = Path(upload.filename or '').name
            temp = None
            try:
                extension = Path(name).suffix.lower()
                if extension not in EXTENSIONS:
                    raise ValueError('Choose an audio file such as MP3, WAV, FLAC or AIFF.')
                digest = hashlib.sha256()
                size = 0
                with tempfile.NamedTemporaryFile(dir=b.store.audio,delete=False) as dest:
                    temp = Path(dest.name)
                    while chunk := await upload.read(1024*1024):
                        size += len(chunk)
                        if size > MAX_BYTES:
                            raise ValueError('File exceeds 200 MB.')
                        digest.update(chunk)
                        dest.write(chunk)
                ident = digest.hexdigest()
                existing = b.store.rows('SELECT status FROM tracks WHERE id=?',(ident,))
                if existing:
                    if existing[0]['status'] == 'error':
                        b.store.write("UPDATE tracks SET status='queued',error='' WHERE id=?", (ident,))
                        status = 'queued'
                    else:
                        status = 'already imported'
                else:
                    tags = await asyncio.to_thread(metadata,temp,name)
                    final = b.store.audio / (ident+extension)
                    temp.replace(final)
                    b.store.write('INSERT OR IGNORE INTO tracks(id,title,artist,path,duration) VALUES(?,?,?,?,?)',
                                  (ident,tags['title'],tags['artist'],str(final),tags['duration']))
                    status = 'queued'
                if saved_id:
                    b.store.write('UPDATE saved SET library_id=? WHERE id=?', (ident, saved_id))
                result.append({'filename':name,'id':ident,'status':status})
            except (ValueError,OSError,subprocess.SubprocessError) as error:
                result.append({'filename':name,'status':'error','error':str(error) if isinstance(error,ValueError)
                               else 'Could not read the audio. Check the file and installed FFmpeg.'})
            finally:
                if temp:
                    temp.unlink(missing_ok=True)
                await upload.close()
        b.reload_crate()
        return {'files':result, 'imported':sum(r['status']=='queued' for r in result)}

    @app.get('/api/library/{track_id}/cues')
    async def get_cues(track_id: str):
        b = app.state.booth
        track = next((t for t in b.tracks if t['id']==track_id),None)
        if not track:
            raise HTTPException(404,'Track unavailable.')
        return b.markers(track)

    @app.get('/api/library/{track_id}/analysis')
    async def track_analysis(track_id: str, bands: bool = False):
        booth = app.state.booth
        track = next((t for t in booth.tracks if t['id'] == track_id), None)
        if not track:
            raise HTTPException(404, 'Track unavailable.')
        peaks = track.get('waveform', [])
        colored = track.get('waveform_bands', []) if bands else []
        if (not peaks or (bands and not colored)) and track['status'] == 'ready':
            rows = booth.store.rows('SELECT path FROM tracks WHERE id=?', (track_id,))
            if rows:
                try:
                    peaks, colored = await asyncio.to_thread(legacy_waveform, rows[0]['path'], bands)
                except (OSError, subprocess.SubprocessError):
                    LOG.debug('Waveform unavailable for %s', track_id)
        analysis = {'sections':track.get('sections', []), 'waveform':peaks, 'moods':sorted(track_labels(track, 'mood')),
                    'drop_model':track.get('drop_model')}
        if 'cue_model' in track:
            analysis['cue_model'] = track['cue_model']
        if bands:
            analysis['waveform_bands'] = colored
        return analysis

    @app.api_route('/api/library/{track_id}/audio', methods=['GET', 'HEAD'])
    async def track_audio(track_id: str, convert: bool = False):
        booth = app.state.booth
        rows = booth.store.rows('SELECT path FROM tracks WHERE id=?', (track_id,))
        if not rows or not (path := Path(rows[0]['path'])).is_file():
            raise HTTPException(404, 'Track audio is unavailable.')
        media_type = BROWSER_AUDIO.get(path.suffix.lower())
        if not media_type or (convert and media_type != 'audio/mpeg'):
            try:
                async with booth.preview_lock:
                    path = await asyncio.to_thread(browser_preview, path, booth.store.root / 'preview-cache')
            except (OSError, subprocess.SubprocessError):
                raise HTTPException(422, 'This audio file could not be prepared for playback.')
            media_type = 'audio/mpeg'
        return FileResponse(path, media_type=media_type, headers={'Cache-Control':'private, max-age=3600'})

    @app.get('/api/artwork/{track_id}')
    async def track_artwork(track_id: str):
        artwork = await app.state.booth.artwork_for(track_id)
        if artwork:
            return RedirectResponse(artwork, headers={'Cache-Control':'private, max-age=3600'})
        return Response(status_code=204, headers={'Cache-Control':'private, max-age=60'})

    @app.post('/api/library/{track_id}/cues')
    async def add_cue(track_id: str, cue: Cue):
        b = app.state.booth
        row = b.store.rows('SELECT duration FROM tracks WHERE id=?',(track_id,))
        if not row or cue.time >= row[0]['duration'] or not cue.label.strip():
            raise HTTPException(400,'Choose a timestamp within this track.')
        b.store.write('INSERT OR REPLACE INTO markers VALUES(?,?,?)',(track_id,cue.time,cue.label.strip()))
        return {'ok':True}

    return app


app = make_app()

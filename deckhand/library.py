"""Local crate, set history, discovery cache and DJ preferences."""
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import time
import unicodedata

import numpy as np


def canonical(value):
    text = unicodedata.normalize('NFKD', value or '').casefold()
    return ' '.join(''.join(c if c.isalnum() else ' ' for c in text).split())


def song_key(song):
    return canonical(song.get('artist')) + '/' + canonical(song.get('title'))


def discovery_id(song):
    return 'chart-' + hashlib.sha256(song_key(song).encode()).hexdigest()[:24]


def metadata(path: Path, filename: str):
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_format', '-show_streams',
                             '-of', 'json', str(path)], capture_output=True, check=True, timeout=30)
    probe = json.loads(result.stdout)
    if not any(s.get('codec_type') == 'audio' for s in probe.get('streams', [])):
        raise ValueError('This file has no audio stream.')
    fmt = probe.get('format', {})
    duration = float(fmt.get('duration') or 0)
    if not 2 <= duration <= 1800:
        raise ValueError('Import tracks between 2 seconds and 30 minutes long.')
    tags = {k.casefold(): v for k, v in fmt.get('tags', {}).items()}
    name = Path(filename).stem
    artist, separator, title = name.partition(' - ')
    return {'title': str(tags.get('title') or (title if separator else name))[:350],
            'artist': str(tags.get('artist') or (artist if separator else ''))[:350],
            'duration': duration}


def browser_preview(path: Path, cache: Path):
    """Create a seekable MP3 for audio formats the browser cannot decode."""
    cache.mkdir(exist_ok=True)
    target = cache / (path.stem + '.mp3')
    if target.is_file():
        target.touch()
        return target

    with tempfile.NamedTemporaryFile(dir=cache, suffix='.tmp', delete=False) as file:
        temporary = Path(file.name)
    try:
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(path), '-map', '0:a:0',
                        '-map_metadata', '-1', '-t', '1800', '-c:a', 'libmp3lame', '-b:a', '192k',
                        '-ar', '44100', '-ac', '2', '-f', 'mp3', str(temporary)],
                       check=True, capture_output=True, timeout=120)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)

    previews = sorted(cache.glob('*.mp3'), key=lambda file: file.stat().st_mtime, reverse=True)
    for expired in previews[12:]:
        if expired != target and time.time() - expired.stat().st_mtime > 600:
            expired.unlink(missing_ok=True)
    return target


class Library:
    def __init__(self, directory):
        self.root = Path(directory)
        self.audio = self.root / 'audio'
        self.refs = self.root / 'references'
        for folder in (self.root, self.audio, self.refs):
            folder.mkdir(exist_ok=True, parents=True)
        self.db = sqlite3.connect(self.root / 'deckhand.sqlite3')
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
          PRAGMA journal_mode=WAL;
          CREATE TABLE IF NOT EXISTS tracks (
            id TEXT PRIMARY KEY, title TEXT, artist TEXT, path TEXT, duration REAL,
            status TEXT DEFAULT 'queued', analysis TEXT DEFAULT '{}', error TEXT DEFAULT ''
          );
          CREATE TABLE IF NOT EXISTS saved (id TEXT PRIMARY KEY, title TEXT, artist TEXT);
          CREATE TABLE IF NOT EXISTS history (
            seq INTEGER PRIMARY KEY, id TEXT, title TEXT, artist TEXT, at REAL, analysis TEXT,
            confirmed INTEGER NOT NULL DEFAULT 1, source TEXT NOT NULL DEFAULT ''
          );
          CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value TEXT);
          CREATE TABLE IF NOT EXISTS feedback (
            song TEXT PRIMARY KEY, id TEXT NOT NULL, title TEXT NOT NULL, artist TEXT NOT NULL,
            value INTEGER NOT NULL CHECK (value IN (-1, 1))
          );
          CREATE TABLE IF NOT EXISTS markers (
            track_id TEXT, time REAL, label TEXT, PRIMARY KEY(track_id,time)
          );
        """)
        columns = {row['name'] for row in self.db.execute('PRAGMA table_info(history)')}
        if 'confirmed' not in columns:
            self.db.execute('ALTER TABLE history ADD COLUMN confirmed INTEGER NOT NULL DEFAULT 1')
        if 'source' not in columns:
            self.db.execute("ALTER TABLE history ADD COLUMN source TEXT NOT NULL DEFAULT ''")
        saved_columns = {row['name'] for row in self.db.execute('PRAGMA table_info(saved)')}
        if 'at' not in saved_columns:
            self.db.execute('ALTER TABLE saved ADD COLUMN at REAL')
        if 'library_id' not in saved_columns:
            self.db.execute('ALTER TABLE saved ADD COLUMN library_id TEXT')
        self.db.execute("UPDATE tracks SET status='queued' WHERE status='analyzing'")
        self.db.commit()

    def write(self, sql, args=()):
        with self.db:
            return self.db.execute(sql, args)

    def rows(self, sql, args=()):
        return [dict(r) for r in self.db.execute(sql, args)]

    def setting(self, key, fallback):
        item = self.db.execute('SELECT value FROM settings WHERE name=?', (key,)).fetchone()
        return json.loads(item[0]) if item else fallback

    def set(self, key, value):
        self.write('INSERT OR REPLACE INTO settings VALUES (?,?)', (key, json.dumps(value)))

    def tracks(self):
        result = self.rows('SELECT id,title,artist,status,error,duration,analysis FROM tracks ORDER BY title COLLATE NOCASE')
        for track in result:
            track.update(json.loads(track.pop('analysis')))
        return result

    def add_history(self, track, features, confirmed, source):
        return self.write('INSERT INTO history(id,title,artist,at,analysis,confirmed,source) VALUES(?,?,?,?,?,?,?)',
                          (track['id'], track['title'], track.get('artist', ''), time.time(),
                           json.dumps(features), confirmed, source)).lastrowid

    def save_analysis(self, track_id, analysis):
        self.write("UPDATE tracks SET status='ready',analysis=?,error='' WHERE id=?",
                   (json.dumps(analysis, allow_nan=False), track_id))

    def set_feedback(self, track, value):
        key = song_key(track)
        if value == 0:
            self.write('DELETE FROM feedback WHERE song=?', (key,))
        else:
            self.write('INSERT OR REPLACE INTO feedback(song,id,title,artist,value) VALUES (?,?,?,?,?)',
                       (key, track['id'], track['title'], track.get('artist', ''), value))


def track_labels(track, field):
    if field == 'genre':
        labels = set(track.get('genres') or []) | set(track.get('styles') or [])
        if track.get('genre'):
            labels.add(track['genre'])
        return labels
    return set(track.get('moods') or ([track['mood']] if track.get('mood') else []))


def taste_profile(tracks, history, saved, feedback):
    """Learn separate preferred and avoided sound profiles from the DJ's choices."""
    profiles = {1: [], -1: []}
    counts = {1: 0., -1: 0.}
    artists = {}
    weights = {song_key(track): 0.5 for track in history}
    weights.update({song_key(track): 1.0 for track in saved})
    weights.update({key: 3.0 * row['value'] for key, row in feedback.items()})
    for key, weight in weights.items():
        track = tracks.get(key, {})
        artist = canonical(track.get('artist') or feedback.get(key, {}).get('artist'))
        if artist:
            artists[artist] = artists.get(artist, 0.) + weight
        vector = track.get('embedding')
        if vector:
            sign = 1 if weight > 0 else -1
            embedding = np.asarray(vector, dtype=np.float64)
            if (embedding.ndim == 1 and np.isfinite(embedding).all()
                and (not profiles[sign] or embedding.shape == profiles[sign][0].shape)):
                profiles[sign].append(abs(weight) * embedding)
                counts[sign] += abs(weight)
    centers = {
        sign: np.sum(vectors, axis=0) / counts[sign] for sign, vectors in profiles.items() if vectors
    }
    return centers, artists


def taste_score(track, profile, feedback):
    centers, artists = profile
    offset = 0.12 * np.tanh(artists.get(canonical(track.get('artist')), 0.) / 3)
    value = feedback.get(song_key(track), {}).get('value', 0)
    vector = track.get('embedding')
    if vector:
        embedding = np.asarray(vector)
        for sign, center in centers.items():
            if center.shape == embedding.shape:
                similarity = float(np.clip(np.dot(embedding, center), 0., 1.))
                offset += 0.20 * sign * similarity
    return float(offset) + value * (0.18 if value > 0 else 1.2)


def _pitch(key):
    if not key:
        return None
    parts = key.replace('♭','b').replace('♯','#').lower().split()
    note = parts[0].removesuffix('min').removesuffix('maj').removesuffix('m')
    notes = dict(zip('c d e f g a b'.split(), (0,2,4,5,7,9,11)))
    if not note or note[0] not in notes:
        return None
    pitch = notes[note[0]] + note.count('#') - note[1:].count('b')
    minor = 'minor' in key.lower() or 'min' in key.lower() or key.strip().endswith('m')
    return (pitch + (3 if minor else 0)) % 12


def track_energy(track):
    value = track.get('energy')
    if isinstance(value, Real) and not isinstance(value, bool) and 0 <= value <= 1:
        return float(value)
    return None


def energy_direction(features, track, direction):
    """Order energy fits ahead of similarity, keeping unmeasured energy explicit."""
    energy, target = track_energy(features), track_energy(track)
    if energy is None or target is None:
        return 0, 'Energy unavailable'

    difference = round(target - energy, 5)
    if difference >= .08:
        movement, label = 'raise', 'Higher energy'
    elif difference <= -.08:
        movement, label = 'lower', 'Lower energy'
    else:
        movement, label = 'hold', 'Similar energy'
    if movement == direction:
        return 2, label
    return (1 if movement == 'hold' else -1), label


def transition_evidence(features, track, direction):
    evidence = {}
    a, b = features.get('embedding'), track.get('embedding')
    if a and b and len(a) == len(b):
        similarity = float(np.dot(a, b)) / max(1e-10, float(np.linalg.norm(a)*np.linalg.norm(b)))
        evidence['sound'] = (.50, min(1., max(0., similarity)), 'Similar sound')
    bpm, candidate_bpm = features.get('bpm'), track.get('bpm')
    if bpm and candidate_bpm:
        delta = candidate_bpm - bpm
        evidence['tempo'] = (.23, math.exp(-abs(delta)/6), f'{delta:+.0f} BPM' if abs(delta) >= .5 else 'Same tempo')
    energy, target = track_energy(features), track_energy(track)
    if energy is not None and target is not None:
        adjustment = {'hold':0., 'raise':.18, 'lower':-.18}[direction]
        goal = min(1., max(0., energy + adjustment))
        _, label = energy_direction(features, track, direction)
        evidence['energy'] = (.20, math.exp(-abs(goal-target)/.18), label)
    first, second = _pitch(features.get('key')), _pitch(track.get('key'))
    if first is not None and second is not None:
        related = (first-second) % 12 in (0, 5, 7)
        evidence['key'] = (.07, float(related), 'Compatible keys' if related else 'Different keys')
    moods, candidate_moods = track_labels(features, 'mood'), track_labels(track, 'mood')
    if moods and candidate_moods:
        similarity = len(moods & candidate_moods) / len(moods | candidate_moods)
        evidence['mood'] = (.12, similarity, 'Matching mood')
    return evidence


def rank_evidence(terms):
    evidence = terms.values()
    score = sum(w*s for w,s,_ in evidence) / (sum(w for w,_,_ in evidence) or 1)
    if evidence:
        reasons = [reason for w,s,reason in sorted(evidence, key=lambda e: -e[0]*e[1]) if s > .35][:2]
        return score, ' · '.join(reasons) or 'From your crate'
    return 0., 'From your crate'


def rank_track(features, track, direction):
    return rank_evidence(transition_evidence(features, track, direction))

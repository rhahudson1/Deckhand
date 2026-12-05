import hashlib
import io
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
import time
import wave

from fastapi.testclient import TestClient
import numpy as np
from scipy import signal

from deckhand.alignment import RATE, Match, describe, match_excerpt
from deckhand.library import Library, rank_track, song_key, taste_profile, taste_score
from deckhand.live import BLOCK_BYTES, LiveEngine, _mac_audio_inputs
from deckhand.server import Booth, make_app, waveform_bands


def test_signal():
    rng = np.random.default_rng(93)
    notes = rng.choice(np.geomspace(110,2200,52),240)
    t = np.arange(RATE // 4) / RATE
    envelope = np.sin(np.pi * np.arange(len(t)) / len(t)) ** 2
    return np.concatenate([.65*np.sin(2*np.pi*f*t)*envelope for f in notes]).astype('f4')


def encoded(samples):
    out = io.BytesIO()
    with wave.open(out, 'wb') as file:
        file.setparams((1,2,RATE,0,'NONE',''))
        file.writeframes((samples*30000).astype('<i2').tobytes())
    return out.getvalue()


class Alignment(unittest.TestCase):
    def test_waveform_bands_follow_frequency_content(self):
        t = np.arange(RATE) / RATE
        tones = np.concatenate([np.sin(2 * np.pi * frequency * t) for frequency in (90, 800, 4000)])
        columns = np.asarray(waveform_bands(tones, 12))
        self.assertEqual(columns.shape, (12, 4))
        self.assertAlmostEqual(columns[:, 0].max(), 1)
        for index, column in enumerate((1, 5, 9)):
            self.assertEqual(np.argmax(columns[column, 1:]), index)

    def test_exact_tempo_change_and_ambiguous_version(self):
        audio = test_signal()
        ref = describe(audio)
        clip = audio[RATE*10:RATE*20]
        for speed in (1., 1.06):
            query = signal.resample(clip,round(len(clip)/speed))
            match = match_excerpt(query, [('one', ref)])
            self.assertIsNotNone(match)
            self.assertAlmostEqual(match.position,20,delta=.3)
        self.assertIsNone(match_excerpt(clip, [('one',ref),('two',ref)]))
        self.assertIsNone(match_excerpt(np.zeros(RATE*10), [('one',ref)]))

    def test_energy_direction(self):
        source = dict(energy=.5,bpm=125.,key='A minor',embedding=[1.,0.])
        high,low = dict(source,energy=.68),dict(source,energy=.32)
        self.assertGreater(rank_track(source,high,'raise')[0],rank_track(source,low,'raise')[0])
        self.assertLess(rank_track(source,high,'lower')[0],rank_track(source,low,'lower')[0])


    def test_preference_feedback_generalizes_to_similar_sound(self):
        liked = dict(title='Liked', artist='One', embedding=[1., 0.])
        disliked = dict(title='Disliked', artist='Two', embedding=[0., 1.])
        rows = {song_key(liked): {'value': 1}, song_key(disliked): {'value': -1}}
        profile = taste_profile({song_key(t):t for t in (liked, disliked)}, [], [], rows)
        near_liked = dict(title='New A', artist='Unknown', embedding=[.94, .34])
        near_disliked = dict(title='New B', artist='Unknown', embedding=[.34, .94])
        self.assertGreater(taste_score(near_liked, profile, rows), taste_score(near_disliked, profile, rows))


class BoothAPITest(unittest.TestCase):
    def test_mac_audio_input_lists_only_audio_and_survives_restart(self):
        devices = _mac_audio_inputs([
            {'index': 4, 'name': 'Serato Virtual Audio'},
            {'index': 1, 'name': 'MacBook Pro Microphone'},
        ])
        with tempfile.TemporaryDirectory() as root, patch('deckhand.live.sys.platform', 'darwin'), \
                patch.object(LiveEngine, '_capture', new_callable=AsyncMock), \
                patch('deckhand.server.list_mac_audio_inputs', new_callable=AsyncMock, return_value=devices), \
                patch('deckhand.server.house_chart', new_callable=AsyncMock, return_value=[]):
            app = make_app(root)
            with TestClient(app) as client:
                self.assertEqual([d['id'] for d in client.get('/api/audio-inputs').json()['devices']],
                                 ['auto', 'Serato Virtual Audio', 'MacBook Pro Microphone'])
                live = app.state.booth.live
                live.blocks.append(bytes(BLOCK_BYTES))
                live.matches.track = {'id':'old', 'title':'Previous audio source'}
                self.assertEqual(client.post('/api/audio-input', json={'device':'unknown'}).status_code, 422)
                selection = client.post('/api/audio-input', json={'device':'Serato Virtual Audio'})
                self.assertEqual(selection.json(), {'device':'Serato Virtual Audio', 'name':'Serato Virtual Audio'})
                state = client.get('/api/state').json()
                self.assertEqual(state['audio_input']['device'], 'Serato Virtual Audio')
                self.assertEqual(state['recognition']['window_seconds'], 0)
                self.assertIsNone(state['track'])
            with TestClient(make_app(root)) as client:
                self.assertEqual(client.get('/api/state').json()['audio_input']['device'], 'Serato Virtual Audio')

    def test_filters_and_feedback_persist_and_can_be_cleared(self):
        with tempfile.TemporaryDirectory() as root:
            library = Library(root)
            library.set('recognition_mode', 'local')
            library.set('chart', [dict(id='chart-one', title='Cached', artist='Artist', rank=1)])
            library.db.close()
            with TestClient(make_app(root, device='unused')) as client:
                state = client.get('/api/state').json()
                self.assertEqual(state['recommendation_options']['genres'], ['House'])
                self.assertEqual(state['discovery'][0]['genre'], 'House')
                body = {'id':state['discovery'][0]['id'],'title':'Cached','artist':'Artist','value':-1}
                self.assertEqual(client.post('/api/feedback', json=body).status_code, 200)
                self.assertEqual(client.get('/api/state').json()['feedback'][0]['feedback'], -1)
                multiple = {'genre':['House', 'Tech House'], 'mood':[]}
                self.assertEqual(client.post('/api/recommendation-filters', json=multiple).json(), multiple)
                self.assertEqual(client.get('/api/state').json()['discovery'][0]['title'], 'Cached')
                filters = {'genre':'House','mood':'Dreamy'}
                self.assertEqual(client.post('/api/recommendation-filters', json=filters).json(), filters)
                self.assertEqual(client.get('/api/state').json()['discovery'], [])
            with TestClient(make_app(root, device='unused')) as client:
                self.assertEqual(client.get('/api/state').json()['recommendation_filters'], filters)
                self.assertEqual(client.post('/api/feedback', json={**body,'value':0}).status_code, 200)
                self.assertEqual(client.get('/api/state').json()['feedback'], [])
                self.assertEqual(client.post('/api/feedback', json={**body,'value':2}).status_code, 422)
                client.post('/api/recommendation-filters', json={})
                self.assertEqual(client.get('/api/state').json()['discovery'][0]['title'], 'Cached')

    def test_cloud_recheck_does_not_duplicate_an_uninterrupted_play(self):
        with tempfile.TemporaryDirectory() as root:
            booth = Booth(root, 'unused', None)
            song = {'id':'one', 'title':'One', 'artist':'Artist'}
            booth.remember(song, {})
            booth.last_seen -= 50
            booth.remember(song, {})
            self.assertEqual(len(booth.state()['history']), 1)
            booth.live.generation += 1
            booth.last_seen -= 50
            booth.remember(song, {})
            self.assertEqual(len(booth.state()['history']), 2)
            booth.store.db.close()

    def test_history_saves_first_match_and_promotes_the_same_entry(self):
        with tempfile.TemporaryDirectory() as root:
            booth = Booth(root, 'unused', None)
            track = {'id':'match','artist':'Artist','title':'First result'}
            candidate = dict(mic='connected', status='candidate', track=track, features={'energy':.63})
            booth.update_live(candidate)
            booth.update_live(candidate)
            first, = booth.state()['history']
            self.assertFalse(first['confirmed'])
            self.assertEqual(first['source'], 'shazam')
            self.assertNotIn(song_key(track), booth.heard_features)
            booth.update_live(dict(candidate, status='listening', track=None, features={}))
            self.assertEqual(booth.state()['history'], [first])
            other = {'id':'other','artist':'Another artist','title':'Another result'}
            booth.update_live(dict(candidate, track=other))
            booth.update_live(dict(candidate, status='locked'))
            confirmed, tentative = booth.state()['history'][::-1]
            self.assertTrue(confirmed['confirmed'])
            self.assertEqual(confirmed['at'], first['at'])
            self.assertFalse(tentative['confirmed'])
            booth.store.set('recognition_mode', 'local')
            booth.store.db.close()
            with TestClient(make_app(root, device='unused')) as client:
                self.assertEqual(client.get('/api/state').json()['history'], [tentative, confirmed])

    def test_existing_history_migrates_as_confirmed(self):
        with tempfile.TemporaryDirectory() as root:
            with sqlite3.connect(Path(root) / 'deckhand.sqlite3') as old:
                old.execute('CREATE TABLE history (seq INTEGER PRIMARY KEY, id TEXT, title TEXT, artist TEXT, at REAL, analysis TEXT)')
                old.execute("INSERT INTO history(id,title,artist,at,analysis) VALUES('old','Old title','Artist',1,'{}')")
            booth = Booth(root, 'unused', None)
            preserved, = booth.state()['history']
            self.assertEqual(preserved['title'], 'Old title')
            self.assertTrue(preserved['confirmed'])
            self.assertEqual(booth.state()['last_track'], preserved)
            booth.store.db.close()

    def test_booth_retains_the_most_recent_confirmed_title_when_the_match_clears(self):
        with tempfile.TemporaryDirectory() as root:
            booth = Booth(root, 'unused', None)
            listening = dict(mic='connected', status='listening', track=None, features={})
            self.assertIsNone(booth.state()['last_track'])
            first = dict(id='first', title='First result', artist='Artist', artwork='https://example.com/cover.jpg')
            second = dict(id='second', title='Another result', artist='Different artist')
            booth.update_live(dict(listening, status='candidate', track=first))
            booth.update_live(listening)
            self.assertEqual(booth.state()['last_track']['id'], 'first')
            self.assertFalse(booth.state()['last_track']['confirmed'])

            booth.update_live(dict(listening, status='locked', track=second))
            booth.update_live(dict(listening, status='locked', track=first))
            pending = dict(id='pending', title='Unverified result', artist='Another artist')
            booth.update_live(dict(listening, status='candidate', track=pending))
            self.assertEqual(booth.state()['track']['id'], 'pending')
            booth.update_live(listening)
            state = booth.state()
            self.assertIsNone(state['track'])
            self.assertIsNone(state['cue'])
            self.assertEqual(state['status'], 'listening')
            self.assertEqual(state['last_track'], {**first, 'at':state['last_track']['at'],
                                                  'confirmed':True, 'source':'shazam'})
            booth.store.db.close()

            restarted = Booth(root, 'unused', None)
            self.assertEqual(restarted.state()['last_track'], state['last_track'])
            self.assertIsNone(restarted.state()['track'])
            restarted.store.db.close()

    def test_energy_direction_uses_live_track_and_persists_when_it_clears(self):
        with tempfile.TemporaryDirectory() as root:
            booth = Booth(root, 'unused', None)
            current = dict(id='current', title='Playing now', artist='House Artist')
            booth.tracks = [
                dict(id='soft', title='Soft', status='ready', energy=.22),
                dict(id='similar', title='Similar', status='ready', energy=.53),
                dict(id='loud', title='Loud', status='ready', energy=.78),
            ]
            playback = dict(mic='connected', status='locked', track=current, features={'energy':.5})
            booth.update_live(playback)
            for choice, expected in [('raise','Loud'), ('hold','Similar'), ('lower','Soft')]:
                booth.direction = choice
                state = booth.state()
                self.assertEqual([track['title'] for track in state['crate']], [expected])
                self.assertEqual({key: [track['title'] for track in group] for key, group in state['energy_groups'].items()},
                                 {'lower': ['Soft'], 'hold': ['Similar'], 'raise': ['Loud']})
            booth.store.set('direction', 'lower')
            booth.update_live(dict(playback, status='listening', track=None, features={'energy':0.0}))
            state = booth.state()
            self.assertIsNone(state['track'])
            self.assertEqual(state['recommendation_anchor']['title'], 'Playing now')
            self.assertEqual(state['recommendation_anchor']['energy'], .5)
            self.assertEqual(state['crate'][0]['title'], 'Soft')
            booth.store.db.close()
            restarted = Booth(root, 'unused', None)
            self.assertEqual(restarted.state()['direction'], 'lower')
            self.assertEqual(restarted.state()['recommendation_anchor'], state['recommendation_anchor'])
            restarted.store.db.close()

    def test_crate_suggests_closest_measured_alternatives_when_direction_has_no_match(self):
        with tempfile.TemporaryDirectory() as root:
            booth = Booth(root, 'unused', None)
            booth.tracks = [
                dict(id='loud', title='Loud', status='ready', energy=.81, genre='House'),
                dict(id='near', title='Near', status='ready', energy=.65, genre='House'),
                dict(id='unknown', title='Unknown', status='ready', genre='House'),
                dict(id='played', title='Already played', status='ready', energy=.33, genre='House'),
            ]
            booth.remember(booth.tracks[-1], {'energy':.33})
            current = dict(id='current', title='Playing now')
            booth.update_live(dict(status='locked', track=current, mic='connected', features={'energy':.5}))
            booth.direction = 'lower'
            state = booth.state()
            self.assertEqual(state['crate'], [])
            self.assertEqual(state['energy_groups']['lower'], [])
            self.assertEqual(state['energy_groups']['hold'], [])
            self.assertEqual({track['id'] for track in state['energy_groups']['raise']}, {'loud', 'near'})
            self.assertEqual([item['title'] for item in state['crate_fallback']], ['Near', 'Loud'])
            self.assertTrue(state['crate_fallback'][0]['reason'].startswith('Higher energy'))
            booth.direction = 'raise'
            self.assertEqual(len(booth.state()['crate']), 2)
            self.assertEqual(booth.state()['crate_fallback'], [])
            booth.direction = 'lower'
            booth.filters = {'genre':'Techno', 'mood':''}
            self.assertEqual(booth.state()['crate_fallback'], [])
            booth.store.db.close()

    def test_shazam_artwork_is_cached_and_respects_library_only(self):
        artwork = 'https://is1-ssl.mzstatic.com/image/example.jpg'
        with tempfile.TemporaryDirectory() as root, \
                patch.object(LiveEngine, '_capture', new_callable=AsyncMock), \
                patch('deckhand.server.lookup_artwork', new_callable=AsyncMock, return_value=artwork) as lookup:
            library = Library(root)
            library.set('recognition_mode', 'manual')
            library.db.close()
            app = make_app(root)
            with TestClient(app) as client:
                app.state.booth.tracks = [
                    dict(id='first', title='Song', artist='Artist', status='ready'),
                    dict(id='second', title='Another', artist='Artist', status='ready'),
                ]
                path = '/api/artwork/first'
                response = client.get(path, follow_redirects=False)
                self.assertEqual((response.status_code, response.headers['location']), (307, artwork))
                self.assertEqual(client.get(path, follow_redirects=False).status_code, 307)
                lookup.assert_awaited_once_with('Song', 'Artist')
                client.post('/api/recognition-mode', json={'mode':'local'})
                self.assertEqual(client.get('/api/artwork/second').status_code, 204)
                self.assertEqual(client.get(path, follow_redirects=False).status_code, 307)
                lookup.assert_awaited_once()

    def test_cached_artist_discovery_uses_last_identified_track_when_live_title_clears(self):
        with tempfile.TemporaryDirectory() as root:
            booth = Booth(root, 'unused', None)
            entry = dict(id='first', title='Already playing', artist='House Artist')
            booth.chart = [dict(id='house-hit', title='Chart entry', artist='Other', rank=1)]
            booth.artist_cache['House Artist'] = {'tracks':[
                dict(id='related', title='Another release', artist='House Artist', rank=1, source='artist')
            ]}
            booth.update_live(dict(status='locked', track=entry, mic='connected', features={'energy':.5}))
            booth.live.active_window = True
            booth.update_live(dict(status='listening', track=None, mic='connected', features={'energy':.6}))
            state = booth.state()
            self.assertIsNone(state['track'])
            self.assertIsNone(state['recommendation_anchor']['artist'])
            self.assertEqual([item['title'] for item in state['discovery']], ['Another release', 'Chart entry'])
            self.assertIn('Also by House Artist', state['discovery'][0]['reason'])
            booth.chart.append(dict(id='house-related', title='Another release', artist='House Artist', rank=2))
            booth.filters = {'genre':'House', 'mood':''}
            self.assertEqual({item['title'] for item in booth.state()['discovery']}, {'Another release', 'Chart entry'})
            booth.store.db.close()

    def test_recognition_mode_persists_and_local_mode_works_without_catalog(self):
        with tempfile.TemporaryDirectory() as root:
            library = Library(root)
            library.set('recognition_mode', 'local')
            library.set('chart', [dict(id='chart-one', title='Cached', artist='Artist', rank=1)])
            library.db.close()
            with patch('deckhand.server.house_chart', new_callable=AsyncMock) as chart:
                with TestClient(make_app(root, device='unused')) as client:
                    state = client.get('/api/state').json()
                    self.assertEqual(state['recognition_mode'], 'local')
                    self.assertEqual(state['recognition_library_count'], 0)
                    self.assertEqual(state['discovery'][0]['title'], 'Cached')
                    self.assertFalse(client.post('/api/recognize').json()['accepted'])
                    self.assertEqual(client.post('/api/recognition-mode', json={'mode':'other'}).status_code, 422)
                    self.assertEqual(client.post('/api/recognition-mode', json={'mode':'auto'},
                                                 headers={'Origin':'http://other-host'}).status_code, 403)
                    self.assertEqual(client.post('/api/recognition-mode', json={'mode':'manual'}).json(),
                                     {'mode':'manual'})
                with TestClient(make_app(root, device='unused')) as client:
                    self.assertEqual(client.get('/api/state').json()['recognition_mode'], 'manual')
                chart.assert_not_awaited()

    def test_identify_now_uses_the_live_worker_and_requires_audio(self):
        with tempfile.TemporaryDirectory() as root, patch('deckhand.server.house_chart', return_value=[]):
            with TestClient(make_app(root, device='unused-test-device')) as client:
                reply = client.post('/api/recognize')
                self.assertEqual(reply.status_code, 200)
                self.assertFalse(reply.json()['accepted'])
                self.assertTrue(reply.json()['reason'])
                denied = client.post('/api/recognize', headers={'Origin':'http://other-host'})
                self.assertEqual(denied.status_code, 403)

    def test_conflict_and_local_edit_timing(self):
        with tempfile.TemporaryDirectory() as root:
            booth = Booth(root, 'unused', None)
            reference = dict(id='local', title='Playing (Extended Mix)', artist='Artist',
                             cues=[{'time':75.,'label':'Drop','source':'dj'}], status='ready')
            booth.tracks = [reference]
            booth.aligned = (Match('local',60.,1.,.9), time.monotonic())
            snapshot = dict(status='candidate',mic='connected',features={},level=.4,
                            track={'id':'1','title':'Playing','artist':'Artist'})
            booth.update_live(snapshot)
            s = booth.state()
            self.assertEqual(s['track']['source'],'crate')
            self.assertAlmostEqual(s['cue']['seconds'],15., delta=.4)
            booth.update_live(dict(snapshot, status='locked',
                                   track={'id':'2','title':'Different','artist':'Artist'}))
            s = booth.state()
            self.assertEqual(s['status'],'reacquiring')
            self.assertIsNone(s['cue'])
            self.assertEqual(len(s['history']),1)
            booth.aligned = (Match('local',60.,1.,.9),time.monotonic()-15)
            self.assertEqual(booth.state()['track']['id'],'2')
            self.assertIsNone(booth.state()['cue'])
            booth.store.db.close()

    def test_import_replay_persistence_and_controls(self):
        wav = encoded(test_signal()[:RATE*20])
        async def fixture_chart():
            return [dict(title='Chart entry',artist='Test artist',rank=1)]
        with tempfile.TemporaryDirectory() as root, patch('deckhand.server.house_chart',fixture_chart):
            app = make_app(root, device='unused-test-device')
            with TestClient(app) as client:
                self.assertEqual(client.get('/').status_code,200)
                self.assertEqual(client.post('/api/direction',json={'direction':'raise'}).status_code,200)
                self.assertEqual(client.post('/api/direction',json={'direction':'wrong'}).status_code,422)
                self.assertEqual(client.post('/api/direction',json={'direction':'lower'},
                                             headers={'Origin':'http://other-host'}).status_code,403)
                self.assertEqual(client.get('/api/state').json()['direction'],'raise')
                args = [('files',('Test Artist - Club Edit.wav',wav,'audio/wav')),
                        ('files',('fake.wav',b'invalid','audio/wav'))]
                resp = client.post('/api/import',files=args).json()['files']
                self.assertEqual([r['status'] for r in resp],['queued','error'])
                self.assertEqual(client.post('/api/import',files=args[:1]).json()['files'][0]['status'],
                                 'already imported')
                ident = hashlib.sha256(wav).hexdigest()
                for _ in range(80):
                    state = client.get('/api/state').json()
                    if state['library'][0]['status']=='ready':
                        break
                    time.sleep(.1)
                self.assertEqual(state['library'][0]['status'],'ready')
                self.assertEqual(state['recognition_library_count'],1)
                self.assertEqual(state['crate'][0]['title'],'Club Edit')
                self.assertEqual(state['discovery'][0]['title'],'Chart entry')
                self.assertEqual(client.post('/api/library/'+ident+'/cues',
                                             json={'time':8.,'label':'Drop'}).status_code,200)
                self.assertEqual(client.get('/api/library/'+ident+'/cues').json()[0]['label'],'Drop')
                analysis = client.get('/api/library/'+ident+'/analysis').json()
                self.assertEqual(len(analysis['waveform']), 256)
                self.assertAlmostEqual(max(analysis['waveform']), 1)
                colored = client.get('/api/library/'+ident+'/analysis?bands=true').json()['waveform_bands']
                self.assertGreater(len(colored), len(analysis['waveform']))
                self.assertEqual(len(colored[0]), 4)
                audio = '/api/library/'+ident+'/audio'
                response = client.get(audio, headers={'Range':'bytes=0-63'})
                self.assertEqual(response.status_code, 206)
                self.assertEqual(response.headers['content-type'], 'audio/wav')
                self.assertEqual(response.content[:4], b'RIFF')
                self.assertEqual(len(response.content), 64)
                converted = client.get(audio + '?convert=true', headers={'Range':'bytes=0-63'})
                self.assertEqual(converted.status_code, 206)
                self.assertEqual(converted.headers['content-type'], 'audio/mpeg')
                self.assertEqual(len(converted.content), 64)
                self.assertEqual(client.get('/api/state').json()['library'][0]['cue_count'],
                                 len(client.get('/api/library/'+ident+'/cues').json()))
                entry={'id':'test','title':'A','artist':'B'}
                self.assertEqual(client.post('/api/save',json=entry).status_code,200)
            with TestClient(make_app(root, device='unused-test-device')) as client:
                s = client.get('/api/state').json()
                self.assertEqual(s['saved'],[entry])
                self.assertEqual(s['direction'],'raise')
                self.assertEqual(len(s['library']),1)
                self.assertTrue(client.post('/api/unsave',json={'id':'test'}).json()['ok'])
                self.assertEqual(client.get('/api/state').json()['saved'],[])


if __name__=='__main__':
    unittest.main()

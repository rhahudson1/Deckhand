import asyncio
from contextlib import asynccontextmanager
import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
import wave

import numpy as np

from deckhand import live, macos_capture


def _music_block(index, amplitude=.0018):
    t = np.arange(live.BLOCK_BYTES // 2) / live.SAMPLE_RATE
    tone = np.sin(2 * np.pi * (220, 880, 440, 1760)[index % 4] * t)
    return (tone * amplitude * 32768).astype("<i2").tobytes()


def _feed(engine, blocks, end=None):
    end = time.monotonic() if end is None else end
    for i, pcm in enumerate(blocks):
        engine._receive(pcm, end - (len(blocks) - 1 - i) * live.BLOCK_SECONDS)


class LiveTests(unittest.TestCase):
    def test_window_gate_accepts_quiet_music_and_rejects_stationary_hiss(self):
        engine = live.LiveEngine(None, lambda snapshot: None)
        rng = np.random.default_rng(301)
        hiss = [(rng.normal(0, 12, live.BLOCK_BYTES//2)).astype("<i2").tobytes() for _ in range(48)]
        _feed(engine, hiss)
        self.assertEqual(engine._phase(), "quiet")
        self.assertFalse(engine.active_window)
        engine._reset_input()
        _feed(engine, [_music_block(i) for i in range(48)])
        self.assertLess(engine.level, .012)
        self.assertTrue(engine.active_window)
        self.assertEqual(engine._phase(), "ready")
        with wave.open(io.BytesIO(engine._query_pcm())) as clip:
            self.assertEqual(clip.getnframes(), live.SAMPLE_RATE*12)
            amplified = np.frombuffer(clip.readframes(clip.getnframes()), "<i2")
            self.assertGreater(np.abs(amplified).max(), 1000)

    def test_quiet_keeps_buffer_and_excludes_old_track_from_next_query(self):
        engine = live.LiveEngine(None, lambda snapshot: None)
        start = time.monotonic()-20
        blocks = [_music_block(i,.3) for i in range(48)]
        _feed(engine, blocks, start+12)
        _feed(engine, [bytes(live.BLOCK_BYTES)]*16, start+16)
        self.assertEqual(engine._phase(), "quiet")
        self.assertEqual(len(engine._pcm(12)), 48*live.BLOCK_BYTES)
        _feed(engine, [_music_block(i) for i in range(16)], start+20)
        self.assertTrue(engine.active_window)
        with wave.open(io.BytesIO(engine._query_pcm())) as clip:
            self.assertFalse(any(clip.readframes(4*live.SAMPLE_RATE)))

    def test_shazam_waits_for_eight_fresh_audible_seconds(self):
        states = []
        engine = live.LiveEngine(None, states.append)
        now = time.monotonic()
        _feed(engine, [bytes(live.BLOCK_BYTES)] * 48, now - 8)
        _feed(engine, [_music_block(i) for i in range(16)], now - 4)
        self.assertEqual(engine._phase(), 'waiting_for_passage')
        self.assertTrue(engine.active_window)
        self.assertEqual(states[-1]['recognition']['audible_seconds'], 4)
        self.assertFalse(engine._lookup_due())
        self.assertFalse(engine.request_recognition()['accepted'])
        _feed(engine, [_music_block(i) for i in range(16)], now)
        self.assertEqual(states[-1]['recognition']['audible_seconds'], 8)
        self.assertEqual(engine._phase(), 'ready')
        self.assertTrue(engine._lookup_due())

    def test_timestamps_recover_from_jitter_and_reset_only_after_gap(self):
        engine = live.LiveEngine(None, lambda snapshot: None)
        start=time.monotonic()-62
        for i in range(240):
            engine._receive(_music_block(i),start+i*(live.BLOCK_SECONDS+.008))
        self.assertGreaterEqual(len(engine.blocks),48)
        self.assertLessEqual(engine.last_arrival-engine.end_time,.401)
        engine._receive(_music_block(0),engine.last_arrival+2)
        self.assertEqual(engine._window_seconds(),.25)

    def test_manual_checks_for_silence_but_allows_quiet_room_signal(self):
        engine = live.LiveEngine(None, lambda snapshot: None)
        _feed(engine, [bytes(live.BLOCK_BYTES)]*48)
        self.assertFalse(engine.request_recognition()['accepted'])
        t=np.arange(live.BLOCK_BYTES//2)/live.SAMPLE_RATE
        low=(10*np.sin(2*np.pi*200*t)).astype('<i2').tobytes()
        _feed(engine, [low]*48)
        self.assertTrue(engine.request_recognition()['accepted'])
        self.assertFalse(engine.request_recognition()['accepted'])

    def test_capture_buffer_and_wav_match_the_original_samples(self):
        engine = live.LiveEngine(None, lambda state: None)
        block = np.arange(live.BLOCK_BYTES // 2, dtype="<i2").tobytes()
        engine.blocks.extend([block] * 48)
        engine.end_time = 42
        samples, stamp = engine.latest_samples_with_time(0.125)
        expected = np.frombuffer(block, dtype="<i2")[-2000:] / 32768.0
        np.testing.assert_allclose(samples, expected)
        self.assertEqual(stamp, 42)
        with wave.open(io.BytesIO(live._wav(engine._pcm(12)))) as audio:
            self.assertEqual(audio.getframerate(), live.SAMPLE_RATE)
            self.assertEqual(audio.getnframes(), live.SAMPLE_RATE * 12)
            self.assertEqual(audio.readframes(4000), block)
        engine._reset_input()
        self.assertEqual(engine.latest_samples().size, 0)

    def test_confirmations_and_expiry(self):
        state = live.MatchState()
        a, b = {"id": "a"}, {"id": "b"}
        state.accept(a, 100)
        state.accept(a, 100)
        self.assertEqual(state.status, "candidate")
        state.accept(a, 105)
        self.assertEqual(state.status, "locked")
        state.accept(b, 110)
        self.assertEqual(state.status, "candidate")
        state.accept(None, 115)
        self.assertIsNone(state.track)
        state.accept(b, 120)
        state.expire(139)
        self.assertEqual(state.status, "reacquiring")
        self.assertIsNone(state.track)

    def test_metadata_only_and_no_match(self):
        answer = {"track": {"key": 42, "title": "House Edit"}, "matches": [{"offset": float("nan")}]}
        track = live._track_from_answer(answer)
        self.assertEqual(track["id"], "42")
        self.assertIsNone(track["offset"])
        self.assertIsNone(live._track_from_answer({"matches": []}))
        with self.assertRaises(ValueError):
            live._track_from_answer({"track": {"title": "Incomplete"}})

    def test_capture_prefers_stable_usb_device(self):
        cards = ("card 1: APE [Jetson], device 0: I2S\n"
                 "card 3: USB [USB microphone], device 1: USB Audio")
        self.assertEqual(live._preferred_device(cards), "plughw:CARD=USB,DEV=1")
        self.assertEqual(live._preferred_device(""), "default")


class MacInputTests(unittest.TestCase):
    def test_raw_capture_downmixes_stereo_and_rejects_a_gap(self):
        audio = MagicMock()
        audio.query_devices.return_value = {'max_input_channels': 2}
        source = audio.RawInputStream.return_value.__enter__.return_value
        pcm = np.array([[30000, 30000], [2000, -1000]], dtype='<i2').tobytes()
        source.read.return_value = (pcm, False)
        output = io.BytesIO()
        macos_capture._capture(audio, 'auto', output, limit=2)
        np.testing.assert_array_equal(np.frombuffer(output.getvalue(), dtype='<i2'), [30000, 500])
        audio.check_input_settings.assert_called_once_with(device=None, samplerate=16_000,
                                                           channels=2, dtype='int16')
        source.read.return_value = (pcm, True)
        with self.assertRaisesRegex(RuntimeError, 'lost samples'):
            macos_capture._capture(audio, 'auto', io.BytesIO(), limit=2)


class CaptureCommandTests(unittest.IsolatedAsyncioTestCase):
    async def test_mac_capture_selects_audio_without_a_camera(self):
        with patch.object(live.sys, "platform", "darwin"):
            for requested in ("auto", "1", "USB Audio"):
                with self.subTest(device=requested):
                    engine = live.LiveEngine(None, lambda _: None, device=requested)
                    args = await engine._capture_command()
                    self.assertEqual(args, [live.sys.executable, "-m", "deckhand.macos_capture",
                                            "--device", requested])

    async def test_mac_capture_failure_explains_microphone_permissions(self):
        states = []
        published = asyncio.Event()

        def receive(snapshot):
            states.append(snapshot)
            published.set()

        with patch.object(live.sys, "platform", "darwin"), patch.object(
            live.asyncio, "create_subprocess_exec", AsyncMock(side_effect=PermissionError())
        ):
            engine = live.LiveEngine(None, receive)
            worker = asyncio.create_task(engine._capture())
            try:
                await asyncio.wait_for(published.wait(), 1)
            finally:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
        self.assertEqual(states[-1]["mic"], "unavailable")
        self.assertIn("Privacy & Security", states[-1]["detail"])


class RecognitionTests(unittest.IsolatedAsyncioTestCase):
    async def _one_answer(self, engine, answer, before_return=None):
        complete = asyncio.Event()
        prior_attempts = engine.attempts

        def finished(snapshot):
            if snapshot["recognition"]["attempts"] > prior_attempts and not engine.in_flight:
                complete.set()

        class Stub:
            async def recognize(self, wav):
                if before_return:
                    before_return()
                return answer

        @asynccontextmanager
        async def client():
            yield Stub()

        with patch.object(engine, "callback", finished), patch.object(live, "_shazam", client):
            task = asyncio.create_task(engine._recognize())
            try:
                await asyncio.wait_for(complete.wait(), 1)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    def test_local_mode_and_fresh_local_match_prevent_automatic_lookups(self):
        engine = live.LiveEngine(None, lambda s: None, has_local_match=lambda: True)
        _feed(engine, [_music_block(i) for i in range(48)])
        self.assertEqual(engine._phase(), "local_match")
        self.assertFalse(engine._lookup_due())
        self.assertTrue(engine.request_recognition()["accepted"])
        self.assertTrue(engine._lookup_due())
        with self.assertRaises(ValueError):
            engine.set_recognition_mode("unknown")
        engine.set_recognition_mode("local")
        self.assertFalse(engine.request_pending)
        self.assertEqual(engine._phase(), "local_only")
        self.assertFalse(engine._lookup_due())
        self.assertFalse(engine.request_recognition()["accepted"])

    async def test_manual_request_confirms_once_and_then_expires(self):
        engine = live.LiveEngine(None, lambda s: None, recognition_mode="manual")
        blocks = [_music_block(i) for i in range(48)]
        _feed(engine, blocks)
        self.assertEqual(engine._phase(), "manual")
        self.assertFalse(engine._lookup_due())
        self.assertTrue(engine.request_recognition()["accepted"])
        answer = {"track":{"key":"a", "title":"Test track"}, "matches":[{}]}
        await self._one_answer(engine, answer)
        self.assertEqual(engine._phase(), "candidate")
        engine.next_auto = engine.last_attempt_mono = 0
        engine._receive(blocks[0], time.monotonic())
        await self._one_answer(engine, answer)
        self.assertEqual(engine._phase(), "locked")
        engine.next_auto = engine.last_attempt_mono = 0
        self.assertFalse(engine._lookup_due())
        engine.matches.window_end -= live.MAX_MATCH_AGE + 1
        engine._publish()
        self.assertEqual(engine._phase(), "manual")
        self.assertIsNone(engine.matches.track)
        self.assertEqual(engine.attempts, 2)

    async def test_mode_switch_discards_an_in_flight_answer(self):
        engine = live.LiveEngine(None, lambda s: None)
        _feed(engine, [_music_block(i) for i in range(48)])
        await self._one_answer(engine, {"track":{"key":"a", "title":"Old mode"}, "matches":[{}]},
                               lambda: engine.set_recognition_mode("local"))
        self.assertEqual(engine._phase(), "local_only")
        self.assertFalse(engine._lookup_due())
        self.assertIsNone(engine.matches.track)

    async def test_repeated_no_matches_slow_down_automatic_requests(self):
        engine = live.LiveEngine(None, lambda s: None)
        _feed(engine, [_music_block(i) for i in range(48)])
        for delay in (30,60,120,120):
            engine.next_auto = engine.last_attempt_mono = 0
            await self._one_answer(engine, {"matches":[]})
            self.assertAlmostEqual(engine.next_auto - engine.last_attempt_mono, delay)
            self.assertFalse(engine._lookup_due())

    async def test_automatic_confirmed_title_expires_before_the_next_lookup(self):
        states = []
        engine = live.LiveEngine(None, states.append)
        blocks = [_music_block(i) for i in range(48)]
        _feed(engine, blocks)
        answer = {"track":{"key":"a", "title":"Track", "subtitle":"Artist"}, "matches":[{}]}
        await self._one_answer(engine, answer)
        self.assertIsNone(engine.last_match)
        engine.next_auto = engine.last_attempt_mono = 0
        engine._receive(blocks[0], time.monotonic())
        await self._one_answer(engine, answer)
        self.assertEqual(engine.matches.status, "locked")
        self.assertAlmostEqual(engine.next_auto - engine.last_attempt_mono, 60)
        engine.matches.window_end -= live.MAX_MATCH_AGE + 1
        engine._publish()
        self.assertIsNone(states[-1]["track"])
        confirmed = states[-1]["recognition"]["last_match"]
        self.assertEqual(confirmed["title"], "Track")
        self.assertEqual(confirmed["artist"], "Artist")
        self.assertIsInstance(confirmed["at"], float)
        self.assertFalse(engine._lookup_due())
        engine.next_auto = engine.last_attempt_mono = 0
        await self._one_answer(engine, {"matches":[]})
        self.assertEqual(engine.last_match, confirmed)
        engine.set_recognition_mode("local")
        self.assertIsNone(states[-1]["recognition"]["last_match"])

    def test_legacy_cooldown_and_consecutive_limits_survive_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cooldown"
            path.write_text(str(time.time() + 123))
            engine = live.LiveEngine(None, lambda s: None, cooldown_file=path)
            self.assertTrue(engine.catalog_rate_limited)
            engine.note_rate_limit(650)
            self.assertEqual(engine.limit_count, 1)
            self.assertGreaterEqual(engine._retry_in(), 649)
            restarted = live.LiveEngine(None, lambda s: None, cooldown_file=path)
            self.assertTrue(restarted.catalog_rate_limited)
            self.assertEqual(restarted.limit_count, 1)
            restarted.limit_until = 0
            restarted.note_rate_limit(90)
            self.assertEqual(restarted.limit_count, 2)
            self.assertGreaterEqual(restarted._retry_in(), 179)
            restarted.limit_until = 0
            restarted._catalog_responded()
            self.assertFalse(path.exists())

    async def test_catalog_outage_preserves_the_microphone_and_local_analysis(self):
        states = []
        published = asyncio.Event()

        def observe(snapshot):
            states.append(snapshot)
            if snapshot["recognition"]["last_outcome"] == "error":
                published.set()

        class Offline:
            async def recognize(self, _):
                raise ConnectionError("offline")

        @asynccontextmanager
        async def client():
            yield Offline()

        engine = live.LiveEngine(None, observe)
        _feed(engine, [_music_block(i) for i in range(48)])
        engine.features = {"bpm": 122.0}
        with patch.object(live, "_shazam", client):
            task = asyncio.create_task(engine._recognize())
            try:
                await asyncio.wait_for(published.wait(), 1)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(states[-1]["mic"], "connected")
        self.assertEqual(states[-1]["status"], "catalog_unavailable")
        self.assertEqual(states[-1]["features"]["bpm"], 122.0)
        engine.mic = "unavailable"
        engine._publish()
        self.assertEqual(states[-1]["status"], "unavailable")

    async def test_cooldown_survives_silence_and_restart_without_sending_again(self):
        published = asyncio.Event()
        class RateLimit:
            async def recognize(self, _):
                raise live.CatalogCooldown(120)
        @asynccontextmanager
        async def client():
            yield RateLimit()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'cooldown'
            states=[]
            def observe(snapshot):
                states.append(snapshot)
                if snapshot["recognition"]["last_outcome"] == "rate_limited":
                    published.set()
            engine=live.LiveEngine(None,observe,cooldown_file=path)
            _feed(engine, [_music_block(i) for i in range(48)])
            with patch.object(live, "_shazam", client):
                task=asyncio.create_task(engine._recognize())
                await asyncio.wait_for(published.wait(),1)
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            self.assertEqual(engine.attempts,1)
            _feed(engine,[bytes(live.BLOCK_BYTES)]*48)
            self.assertEqual(states[-1]['recognition']['phase'],'cooldown')
            self.assertEqual(states[-1]['status'],'catalog_unavailable')
            self.assertEqual(states[-1]['recognition']['last_http_status'],429)
            self.assertFalse(engine.request_recognition()['accepted'])
            restarted=live.LiveEngine(None,states.append,cooldown_file=path)
            _feed(restarted,[_music_block(i) for i in range(48)])
            self.assertEqual(restarted._phase(),'cooldown')
            self.assertGreater(restarted._retry_in(),115)
            self.assertFalse(restarted.request_recognition()['accepted'])

    async def test_completed_old_request_cannot_repopulate_a_disconnected_input(self):
        states = []
        called = asyncio.Event()
        engine = live.LiveEngine(None, states.append)
        _feed(engine, [_music_block(i) for i in range(48)])

        class Client:
            async def recognize(self, _):
                engine._reset_input()
                engine.mic = "unavailable"
                called.set()
                return {"track": {"key": 1, "title": "old"}, "matches": [{}]}

        @asynccontextmanager
        async def client():
            yield Client()

        with patch.object(live, "_shazam", client):
            task = asyncio.create_task(engine._recognize())
            await asyncio.wait_for(called.wait(), 1)
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.assertIsNone(engine.matches.track)

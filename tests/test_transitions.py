import json
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from deckhand.library import Library
from deckhand.live import LiveEngine
from deckhand.server import make_app
from deckhand.transitions import evaluate_choices, recording_group


ANCHOR = {"bpm": 120., "key": "A minor", "energy": .5, "mood": "Groovy", "embedding": [1., 0.]}


def fixture_tracks():
    embeddings = ([1., 0.], [.75, .65], [.40, .92], [0., 1.])
    return [dict(ANCHOR, id=ident, title=f"Library track {ident}", artist="Fixture artist",
                 status="ready", embedding=list(embedding))
            for ident, embedding in zip("abcd", embeddings)]


class TransitionTests(unittest.TestCase):
    def test_choices_change_ranking_and_survive_restart(self):
        with tempfile.TemporaryDirectory() as root, patch.object(LiveEngine, "_capture", new_callable=AsyncMock):
            store = Library(root)
            store.set("recognition_mode", "local")
            store.db.close()
            app = make_app(root, device="unused")

            @app.post("/test-anchor/{anchor_index}")
            async def set_anchor(anchor_index: int):
                app.state.booth.remember({"id": f"anchor-{anchor_index}", "title": f"Anchor {anchor_index}",
                                          "artist": "Source"}, ANCHOR)

            with TestClient(app) as client:
                booth = app.state.booth
                booth.tracks = fixture_tracks()
                self.assertEqual(client.get("/api/transition-pair").status_code, 409)
                for anchor_index in range(2):
                    client.post(f"/test-anchor/{anchor_index}")
                    before = client.get("/api/state").json()
                    self.assertEqual(before["energy_groups"]["hold"][0]["id"], "a")
                    seen = set()
                    for _ in range(3):
                        response = client.get("/api/transition-pair")
                        self.assertEqual(response.status_code, 200, response.text)
                        pair = response.json()
                        self.assertEqual(pair["anchor"]["id"], f"anchor-{anchor_index}")
                        tracks = pair["tracks"]
                        self.assertTrue(all(track["preview"].endswith("/audio") for track in tracks))
                        ids = tuple(sorted(track["id"] for track in tracks))
                        self.assertNotIn(ids, seen)
                        seen.add(ids)
                        body = {"token": pair["token"], "chosen_id": ids[-1]}
                        result = client.post("/api/transition-choice", json=body)
                        self.assertEqual(result.status_code, 200, result.text)
                        self.assertEqual(client.post("/api/transition-choice", json=body).status_code, 409)
                    self.assertEqual(result.json()["active"], anchor_index == 1)
                after = client.get("/api/state").json()
                self.assertEqual(after["energy_groups"]["hold"][0]["id"], "d")
                self.assertEqual(after["transition_learning"]["choices"], 6)
                stale = client.get("/api/transition-pair").json()
                client.post("/api/direction", json={"direction": "raise"})
                denied = client.post("/api/transition-choice", json={"token": stale["token"], "chosen_id": "d"})
                self.assertEqual(denied.status_code, 409)
            app = make_app(root, device="unused")
            with TestClient(app) as restarted:
                app.state.booth.tracks = fixture_tracks()
                restarted.post("/api/direction", json={"direction": "hold"})
                state = restarted.get("/api/state").json()
                self.assertEqual(state["energy_groups"]["hold"][0]["id"], "d")
                self.assertEqual(state["transition_learning"]["choices"], 6)

    def test_held_out_evaluation_keeps_anchor_groups_together(self):
        self.assertEqual(recording_group({"artist": "Original artist", "title": "Original artist - Song (DJ Edit)"}),
                         recording_group({"artist": "Original artist", "title": "Song [Extended Mix]"}))
        rows = [{"anchor_group": album, "feature_delta": json.dumps([.6, 0, 0, 0, 0]), "baseline_margin": -.1}
                for album in ("one", "two", "three") for _ in range(3)]
        result = evaluate_choices(rows)
        self.assertEqual(result["evaluated"], 9)
        self.assertEqual(result["baseline_accuracy"], 0.)
        self.assertEqual(result["learned_accuracy"], 1.)
        self.assertNotIn("learned_accuracy", evaluate_choices(rows[:6]))


if __name__ == "__main__":
    unittest.main()

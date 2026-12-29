"""Exercise storage using a temporary file, never the learner's database."""
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select

from backend.app.api.v1.study import search, search_key
from backend.app.db.engine import make_engine, make_session_factory
from backend.app.db.models import Revision
from backend.app.services.user_storage import StorageError, UserStorageService


class StudyTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.url = "sqlite:///" + (Path(temp.name) / "db.sqlite3").as_posix()
        self.now = datetime(2026, 12, 1, tzinfo=timezone.utc)
        self.connect()
        self.token, _ = self.store.opt_in()

    def connect(self):
        self.engine = make_engine(self.url)
        self.addCleanup(self.engine.dispose)
        self.store = UserStorageService(make_session_factory(self.engine), clock=lambda: self.now)

    def test_resume_and_revision_after_restart(self):
        self.store.save_progress(self.token, "1:1-1:7", 0, "1:1:1")
        self.store.save_progress(self.token, "1:1-1:7", 2, "1:1:3")
        self.store.revision_queue(self.token, "1:1", "save")
        self.engine.dispose()
        self.connect()
        self.assertEqual(self.store.list_progress(self.token)[1][0].last_valid_word_id, "1:1:3")
        self.assertEqual(self.store.revision_queue(self.token)[0]["ayah"], "1:1")

    def test_schedule_and_reset(self):
        for days in (1, 3, 7, 14, 30, 30):
            card, = self.store.revision_queue(self.token, "1:2", "recalled")
            self.assertEqual(card["next_review"], self.now + timedelta(days=days))
            self.now = card["next_review"]
        card, = self.store.revision_queue(self.token, "1:2", "again")
        self.assertEqual((card["streak"], card["attempts"], card["next_review"]), (0,7,self.now))
        self.assertEqual(self.store.revision_queue(self.token, "1:2", "remove"), [])

    def test_isolation_and_deletion(self):
        self.store.revision_queue(self.token, "1:1", "save")
        other, _ = self.store.opt_in()
        self.assertEqual(self.store.revision_queue(other), [])
        self.store.delete_client(self.token)
        with self.assertRaises(StorageError):
            self.store.revision_queue(self.token)
        with self.engine.connect() as connection:
            self.assertIsNone(connection.execute(select(Revision)).first())

    def test_opt_out_and_expiry(self):
        self.store.set_progress_enabled(self.token, False)
        with self.assertRaises(StorageError):
            self.store.revision_queue(self.token, "1:1", "save")
        self.now += timedelta(days=90)
        self.assertEqual(self.store.purge_expired(), 1)

    def test_search_preserves_uthmani(self):
        text = search("1:1", 0)["results"][0]["text"]
        self.assertNotEqual(text, search_key(text))
        self.assertEqual(search("بسم الله", 0)["results"][0]["text"], text)
        self.assertEqual(search("2:999", 0)["results"], [])


class SpeechWindowTest(unittest.TestCase):
    def test_preview_delayed_frames_and_pause_boundary(self):
        from types import SimpleNamespace

        import numpy as np

        from ml.acoustic.ctc_vocab import build_vocabulary_mapping, jonatasgrosman_vocabulary
        from ml.acoustic.sliding_window import SlidingWindowCtc

        vocab = jonatasgrosman_vocabulary()
        size = len(vocab.tokens)

        class Model:
            info = SimpleNamespace(frame_shift_ms=20.0)

            def log_probs(self, samples):
                return np.full((len(samples) // 320, size), -np.log(size))

        window = SlidingWindowCtc(Model(), build_vocabulary_mapping(vocab),
                                  left_context_s=1, min_step_s=.5, lookahead_ms=240)
        first = window.push(np.zeros(8000, dtype=np.int16))
        self.assertEqual(first.preview.num_frames, 25)
        self.assertEqual(first.posteriors.num_frames, 13)
        self.assertIsNone(window.push(np.zeros(1600, dtype=np.int16)).posteriors)
        tail = window.finish().posteriors
        self.assertEqual((tail.start_ms, tail.num_frames), (260, 17))
        self.assertIsNone(window.finish().posteriors)
        resumed = window.push(np.zeros(8000, dtype=np.int16)).posteriors
        self.assertEqual(resumed.start_ms, 600)

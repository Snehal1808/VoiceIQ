import unittest
from contextlib import contextmanager
from types import SimpleNamespace

from src.diarization.pyannote_engine import (
    _checkpoint_safe_globals,
    assign_speakers,
)


class SpeakerAssignmentTests(unittest.TestCase):
    def test_segment_uses_speaker_with_largest_time_overlap(self):
        segments = [{"start": 1.0, "end": 4.0, "speaker": "Unknown"}]
        turns = [
            {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_00"},
            {"start": 2.0, "end": 4.0, "speaker": "SPEAKER_01"},
        ]

        assign_speakers(segments, turns)
        self.assertEqual(segments[0]["speaker"], "SPEAKER_01")

    def test_segment_without_overlap_remains_unknown(self):
        segments = [{"start": 5.0, "end": 6.0, "speaker": "Unknown"}]
        turns = [{"start": 1.0, "end": 2.0, "speaker": "SPEAKER_00"}]

        assign_speakers(segments, turns)
        self.assertEqual(segments[0]["speaker"], "Unknown")

    def test_only_torch_version_is_allowlisted(self):
        class TorchVersion:
            pass

        received = []

        @contextmanager
        def fake_safe_globals(classes):
            received.extend(classes)
            yield

        fake_torch = SimpleNamespace(
            serialization=SimpleNamespace(safe_globals=fake_safe_globals),
            torch_version=SimpleNamespace(TorchVersion=TorchVersion),
        )

        with _checkpoint_safe_globals(fake_torch):
            pass

        self.assertEqual(received, [TorchVersion])

    def test_missing_safe_globals_uses_noop_context(self):
        fake_torch = SimpleNamespace(serialization=SimpleNamespace())

        with _checkpoint_safe_globals(fake_torch):
            result = "loaded"

        self.assertEqual(result, "loaded")


if __name__ == "__main__":
    unittest.main()

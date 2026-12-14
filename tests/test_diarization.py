import unittest

from src.diarization.pyannote_engine import assign_speakers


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


if __name__ == "__main__":
    unittest.main()

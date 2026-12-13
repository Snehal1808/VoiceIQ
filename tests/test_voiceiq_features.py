import unittest

from src.summarization.meeting_summary import summarize
from src.summarization.qa import answer_question


SAMPLE_SEGMENTS = [
    {
        "start": 0.0,
        "end": 3.2,
        "speaker": "SPEAKER_00",
        "text": "We completed the audio upload and transcription modules.",
    },
    {
        "start": 4.0,
        "end": 6.5,
        "speaker": "SPEAKER_01",
        "text": "The team will review the results on Friday.",
    },
]


class AskVoiceIQTests(unittest.TestCase):
    def test_local_retrieval_returns_timestamped_evidence(self):
        response = answer_question(
            "Which audio modules were completed?",
            SAMPLE_SEGMENTS,
            groq_api_key=None,
        )
        self.assertIn("audio upload", response["answer"].lower())
        self.assertEqual(response["mode"], "Transcript search (no Groq API key)")
        self.assertTrue(response["evidence"])
        self.assertEqual(response["evidence"][0]["speaker"], "SPEAKER_00")
        self.assertEqual(response["evidence"][0]["start"], 0.0)

    def test_unmatched_question_does_not_invent_an_answer(self):
        response = answer_question(
            "What is the weather tomorrow?",
            SAMPLE_SEGMENTS,
            groq_api_key=None,
        )
        self.assertIn("couldn't find enough", response["answer"].lower())
        self.assertEqual(response["evidence"], [])

    def test_empty_question_is_handled(self):
        response = answer_question("", SAMPLE_SEGMENTS)
        self.assertEqual(response["answer"], "Please enter a question.")

    def test_summary_without_api_key_is_marked_as_fallback(self):
        response = summarize(SAMPLE_SEGMENTS, groq_api_key=None)
        self.assertEqual(response["provider"], "Extractive fallback")
        self.assertTrue(response["note"])
        self.assertEqual(response["decisions"], [])
        self.assertEqual(response["action_items"], [])


if __name__ == "__main__":
    unittest.main()

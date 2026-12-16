import json
import re

from src.summarization.groq_utils import DEFAULT_MODEL, create_chat_completion

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "how", "i",
    "in", "is", "it", "its", "me", "my", "of", "on", "or", "our", "please",
    "said", "she", "should", "so", "that", "the", "their", "them", "then",
    "there", "they", "this", "to", "was", "we", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "you", "your",
}


def _tokens(text):
    return {
        token.lower()
        for token in re.findall(r"[A-Za-z0-9']+", str(text))
        if len(token) > 1 and token.lower() not in STOP_WORDS
    }


def _rank_segments(question, segments, limit=6):
    query_terms = _tokens(question)
    ranked = []

    for index, segment in enumerate(segments):
        text_terms = _tokens(segment.get("text", ""))
        overlap = query_terms.intersection(text_terms)
        if not overlap:
            continue

        # Prefer segments that cover more of the query, with a small preference
        # for concise evidence rather than long unrelated utterances.
        score = len(overlap) / max(1, len(query_terms))
        score += min(len(overlap), 4) * 0.015
        ranked.append((score, index, segment))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [
        (index, segment)
        for score, index, segment in ranked[:limit]
        if score > 0
    ]


def _evidence_record(index, segment):
    return {
        "id": f"S{index}",
        "start": float(segment.get("start", 0.0)),
        "end": float(segment.get("end", 0.0)),
        "speaker": str(segment.get("speaker", "Unknown")),
        "text": str(segment.get("text", "")),
    }


def _fallback_answer(question, matches, mode="Transcript search (no Groq API key)"):
    if not matches:
        return {
            "answer": (
                "I couldn't find enough matching evidence in this recording's "
                "transcript to answer that confidently."
            ),
            "evidence": [],
            "mode": mode,
        }

    evidence = [_evidence_record(index, segment) for index, segment in matches]
    excerpts = [
        f'{item["speaker"]} ({item["start"]:.2f}s–{item["end"]:.2f}s): '
        f'"{item["text"]}"'
        for item in evidence[:4]
    ]
    return {
        "answer": (
            "Here are the transcript passages most relevant to your question. "
            "They are excerpts, not an inferred summary:\n\n"
            + "\n".join(excerpts)
        ),
        "evidence": evidence,
        "mode": mode,
    }


def answer_question(question, segments, groq_api_key=None):
    """Answer from transcript evidence and return validated segment citations."""
    question = str(question).strip()
    if not question:
        return {"answer": "Please enter a question.", "evidence": [], "mode": "None"}

    matches = _rank_segments(question, segments)
    if not groq_api_key:
        return _fallback_answer(question, matches)

    # Give the model the complete timestamped transcript when practical.
    transcript_lines = []
    for index, segment in enumerate(segments):
        transcript_lines.append(
            f'[S{index}] [{float(segment.get("start", 0.0)):.2f}s-'
            f'{float(segment.get("end", 0.0)):.2f}s] '
            f'{segment.get("speaker", "Unknown")}: {segment.get("text", "")}'
        )
    transcript = "\n".join(transcript_lines)
    if len(transcript) > 45000:
        # Preserve relevant evidence first for long recordings, then fill with
        # chronological context without exceeding the request budget.
        selected = {index for index, _ in matches}
        ordered = sorted(selected)
        selected_lines = [transcript_lines[index] for index in ordered]
        context = "\n".join(selected_lines)
        if len(context) < 30000:
            for index, line in enumerate(transcript_lines):
                if index not in selected and len(context) + len(line) + 1 < 30000:
                    context += "\n" + line
        transcript = context

    try:
        from groq import Groq

        client = Groq(api_key=groq_api_key, timeout=90.0)
        response, used_model = create_chat_completion(
            client,
            model=DEFAULT_MODEL,
            temperature=0.1,
            response_format={"type": "json_object"},
            max_tokens=1000,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Ask VoiceIQ. Answer questions using only the supplied "
                        "meeting transcript. Do not use outside knowledge or invent facts. "
                        "If the transcript does not contain the answer, say so. Return JSON "
                        "with keys: answer (string) and evidence_ids (array of segment IDs "
                        "such as S0 or S4). Cite only IDs that directly support the answer. "
                        "Do not invent segment IDs."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\n\n"
                        f"Timestamped transcript:\n{transcript}"
                    ),
                },
            ],
        )
        payload = json.loads(response.choices[0].message.content)
        answer = str(payload.get("answer") or "The model did not return an answer.")
        raw_evidence_ids = payload.get("evidence_ids", [])
        if isinstance(raw_evidence_ids, str):
            raw_evidence_ids = [raw_evidence_ids]
        elif not isinstance(raw_evidence_ids, list):
            raw_evidence_ids = []
        valid_ids = set(
            re.findall(r"S\\d+", " ".join(str(item) for item in raw_evidence_ids))
        )
        evidence = []
        for index, segment in enumerate(segments):
            if f"S{index}" in valid_ids:
                evidence.append(_evidence_record(index, segment))

        if not evidence and matches:
            evidence = [_evidence_record(index, segment) for index, segment in matches[:3]]

        return {
            "answer": answer,
            "evidence": evidence,
            "mode": f"Groq LLM ({used_model}) with transcript evidence",
        }

    except Exception as exc:
        # Keep Q&A usable when the provider is unavailable or the API key is invalid.
        fallback = _fallback_answer(
            question,
            matches,
            mode="Transcript search (Groq unavailable)",
        )
        fallback["warning"] = f"{type(exc).__name__}: {exc}"
        return fallback

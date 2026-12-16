import json
import re

from src.summarization.groq_utils import DEFAULT_MODEL, create_chat_completion

MAX_CHUNK_CHARS = 16000


def _transcript_lines(segments):
    lines = []
    for index, segment in enumerate(segments):
        start = float(segment.get("start", 0.0))
        end = float(segment.get("end", 0.0))
        speaker = segment.get("speaker", "Unknown")
        text = str(segment.get("text", "")).strip()
        if text:
            lines.append(
                f"[S{index}] [{start:.2f}s-{end:.2f}s] {speaker}: {text}"
            )
    return lines


def _chunks(lines, max_chars=MAX_CHUNK_CHARS):
    chunks, current, current_size = [], [], 0
    for line in lines:
        if current and current_size + len(line) + 1 > max_chars:
            chunks.append("\n".join(current))
            current, current_size = [], 0
        current.append(line)
        current_size += len(line) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks


def _parse_json(content):
    text = (content or "").strip()
    text = re.sub(r"^\s*```(?:json)?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"```\s*$", "", text)
    return json.loads(text.strip())


def _as_string_list(value):
    if not isinstance(value, list):
        return []
    result = []
    for item in value:
        if isinstance(item, str) and item.strip():
            result.append(item.strip())
        elif isinstance(item, dict):
            label = (
                item.get("title")
                or item.get("topic")
                or item.get("decision")
                or item.get("text")
            )
            if label:
                result.append(str(label).strip())
    return result


def _normalize_summary(data):
    action_items = []
    for item in data.get("action_items", []) if isinstance(data, dict) else []:
        if isinstance(item, str):
            action_items.append({
                "task": item,
                "owner": "Not specified",
                "deadline": "Not specified",
                "evidence": "",
            })
        elif isinstance(item, dict):
            action_items.append({
                "task": str(item.get("task") or item.get("description") or "Task not specified"),
                "owner": str(item.get("owner") or "Not specified"),
                "deadline": str(item.get("deadline") or "Not specified"),
                "evidence": str(item.get("evidence") or ""),
            })

    speaker_contributions = []
    for item in data.get("speaker_contributions", []) if isinstance(data, dict) else []:
        if isinstance(item, dict):
            speaker_contributions.append({
                "speaker": str(item.get("speaker") or "Unknown"),
                "contribution": str(item.get("contribution") or item.get("summary") or ""),
            })
        elif isinstance(item, str):
            speaker_contributions.append({
                "speaker": "Unknown",
                "contribution": item,
            })

    return {
        "overview": str(data.get("overview") or "No overview was returned."),
        "key_points": _as_string_list(data.get("key_points", [])),
        "topics": _as_string_list(data.get("topics", [])),
        "decisions": _as_string_list(data.get("decisions", [])),
        "action_items": action_items,
        "speaker_contributions": speaker_contributions,
        "unresolved_questions": _as_string_list(data.get("unresolved_questions", [])),
        "provider": "Groq",
        "note": "",
    }


def _request_summary(client, model, transcript):
    system_prompt = (
        "You are VoiceIQ, a careful meeting intelligence analyst. "
        "Use only the supplied timestamped transcript. Do not invent facts, "
        "participants, decisions, owners, deadlines, or commitments. "
        "Distinguish confirmed decisions from suggestions. An action item must "
        "be an explicit task or commitment in the transcript. If owner or deadline "
        "is unclear, write 'Not specified'. Keep the output concise and factual. "
        "Return valid JSON with exactly these keys: overview (string), "
        "key_points (array of strings), topics (array of strings), "
        "decisions (array of strings), action_items (array of objects with "
        "task, owner, deadline, evidence), speaker_contributions (array of "
        "objects with speaker and contribution), unresolved_questions (array of strings)."
    )
    response, used_model = create_chat_completion(
        client,
        model=model,
        temperature=0.2,
        response_format={"type": "json_object"},
        max_tokens=2200,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Analyze this transcript:\n\n" + transcript},
        ],
    )
    summary = _normalize_summary(_parse_json(response.choices[0].message.content))
    summary["model"] = used_model
    return summary


def _fallback_summary(segments, warning=None):
    lines = [
        f"{segment.get('speaker', 'Unknown')}: {segment.get('text', '').strip()}"
        for segment in segments
        if str(segment.get("text", "")).strip()
    ]
    preview = " ".join(lines[:8])
    if len(preview) > 1200:
        preview = preview[:1200].rsplit(" ", 1)[0] + "…"

    return {
        "overview": preview or "No speech was detected.",
        "key_points": [],
        "topics": [],
        "decisions": [],
        "action_items": [],
        "speaker_contributions": [],
        "unresolved_questions": [],
        "provider": "Extractive fallback",
        "note": "Add a Groq API key to generate an AI-written meeting summary.",
        "warning": warning,
    }


def summarize(segments, groq_api_key=None):
    """Generate structured meeting intelligence; use a clearly labelled fallback without Groq."""
    if not segments:
        return _fallback_summary([])

    lines = _transcript_lines(segments)
    transcript_chunks = _chunks(lines)
    if not groq_api_key:
        return _fallback_summary(segments)

    try:
        from groq import Groq

        client = Groq(api_key=groq_api_key, timeout=90.0)
        model = DEFAULT_MODEL

        if len(transcript_chunks) == 1:
            return _request_summary(client, model, transcript_chunks[0])

        # Map-reduce for longer recordings: summarize each timestamped chunk,
        # then consolidate the intermediate outputs without discarding later sections.
        partials = []
        for chunk_number, chunk in enumerate(transcript_chunks, start=1):
            partial = _request_summary(client, model, chunk)
            partials.append(
                f"PART {chunk_number}:\n{json.dumps(partial, ensure_ascii=False)}"
            )

        combined = (
            "These are chronological partial analyses of one meeting. "
            "Consolidate them into one final report. Preserve distinct decisions "
            "and action items, remove duplicates, and do not add unsupported facts.\n\n"
            + "\n\n".join(partials)
        )
        return _request_summary(client, model, combined)

    except Exception as exc:
        return _fallback_summary(
            segments,
            warning=f"Groq summary generation failed: {type(exc).__name__}: {exc}",
        )

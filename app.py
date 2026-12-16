import base64
import hashlib
import json
import mimetypes
import tempfile
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from src.pipeline.orchestrator import analyze_audio
from src.summarization.qa import answer_question

st.set_page_config(page_title="VoiceIQ", page_icon="🎙️", layout="wide")
st.title("🎙️ VoiceIQ")
st.caption(
    "Speech intelligence: transcription · speaker diarization · "
    "emotion analysis · meeting intelligence"
)


def emotion_text(segment):
    label = segment.get("emotion_label")
    if not label:
        label = str(segment.get("emotion") or "Not analyzed").replace("_", " ").title()
    confidence = segment.get("emotion_confidence")
    if confidence is None:
        return label
    return f"{label} · {float(confidence) * 100:.0f}% confidence"


def render_synced_player(audio_bytes, filename, result):
    """Render a self-contained audio player with clickable timeline and transcript."""
    max_embed_bytes = 12 * 1024 * 1024
    if len(audio_bytes) > max_embed_bytes:
        st.warning(
            "This recording is larger than 12 MB. The standard audio player is shown "
            "instead; synchronized transcript seeking is disabled for this file."
        )
        mime = mimetypes.guess_type(filename)[0] or "audio/wav"
        st.audio(audio_bytes, format=mime)
        return

    extension = Path(filename).suffix.lower()
    mime = {
        ".m4a": "audio/mp4",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
    }.get(extension, "audio/wav")
    audio_url = f"data:{mime};base64,{base64.b64encode(audio_bytes).decode('ascii')}"

    segments = [
        {
            "start": float(item.get("start", 0.0)),
            "end": float(item.get("end", 0.0)),
            "speaker": str(item.get("speaker", "Unknown")),
            "text": str(item.get("text", "")),
            "emotion": emotion_text(item),
        }
        for item in result.get("segments", [])
    ]
    turns = [
        {
            "start": float(item.get("start", 0.0)),
            "end": float(item.get("end", 0.0)),
            "speaker": str(item.get("speaker", "Unknown")),
        }
        for item in result.get("diarization_turns", [])
    ]
    duration = float(result.get("metadata", {}).get("duration", 0.0))
    colors = ["#38BDF8", "#A78BFA", "#34D399", "#F59E0B", "#F472B6", "#F87171"]

    segments_json = json.dumps(segments, ensure_ascii=False).replace("</", "<\\/")
    turns_json = json.dumps(turns, ensure_ascii=False).replace("</", "<\\/")
    colors_json = json.dumps(colors)

    template = r"""
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  body { margin:0; padding:12px; background:#111827; color:#e5e7eb;
         font-family:Arial,sans-serif; }
  .panel { border:1px solid #374151; border-radius:12px; padding:14px; margin-bottom:12px; }
  audio { width:100%; margin:4px 0 10px; }
  .muted { color:#9ca3af; font-size:12px; }
  .lane { display:grid; grid-template-columns:110px 1fr; gap:10px; align-items:center; margin:10px 0; }
  .lane-name { font-size:12px; font-weight:600; overflow-wrap:anywhere; }
  .track { position:relative; height:25px; background:#273449; border-radius:6px; overflow:hidden; }
  .turn { position:absolute; top:3px; height:19px; min-width:3px; border:0;
          border-radius:4px; cursor:pointer; opacity:.9; }
  .turn:hover { outline:2px solid white; }
  .transcript { max-height:390px; overflow-y:auto; display:flex; flex-direction:column; gap:7px; }
  .segment { text-align:left; width:100%; color:#e5e7eb; background:#1f2937;
             border:1px solid #374151; border-radius:8px; padding:10px; cursor:pointer; }
  .segment:hover { border-color:#60a5fa; background:#26364d; }
  .segment.active { border:2px solid #38bdf8; background:#17334b; }
  .meta { color:#93c5fd; font-size:11px; margin-bottom:5px; }
  .emotion { color:#c4b5fd; font-size:11px; margin-top:5px; }
  .axis { display:flex; justify-content:space-between; color:#9ca3af; font-size:10px;
          margin-left:120px; }
  button:focus-visible { outline:2px solid #f9fafb; }
</style>
</head>
<body>
  <div class="panel">
    <strong>Audio player</strong>
    <audio id="vq-audio" controls preload="metadata" src="__AUDIO_URL__"></audio>
    <div class="muted">Click a speaker-turn bar or transcript segment to jump to that point in the recording.</div>
  </div>
  <div class="panel">
    <strong>Speaker timeline</strong>
    <div id="speaker-lanes"></div>
    <div class="axis"><span>0:00</span><span id="duration-label"></span></div>
  </div>
  <div class="panel">
    <strong>Timestamped transcript</strong>
    <div id="transcript-list" class="transcript"></div>
  </div>
<script>
const segments = __SEGMENTS__;
const turns = __TURNS__;
const colors = __COLORS__;
const totalDuration = Math.max(__DURATION__, 0.1);
const audio = document.getElementById("vq-audio");
const transcriptList = document.getElementById("transcript-list");
const speakerLanes = document.getElementById("speaker-lanes");
const durationLabel = document.getElementById("duration-label");
let activeIndex = -1;

function formatTime(value) {
  const seconds = Math.max(0, Math.floor(value));
  return Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
}
durationLabel.textContent = formatTime(totalDuration);

function seekTo(start) {
  audio.currentTime = Math.max(0, Math.min(totalDuration, start));
  audio.play().catch(() => {});
}

const speakerIds = [...new Set(turns.map(turn => turn.speaker))];
speakerIds.forEach((speaker, index) => {
  const lane = document.createElement("div");
  lane.className = "lane";
  const label = document.createElement("div");
  label.className = "lane-name";
  label.textContent = speaker;
  const track = document.createElement("div");
  track.className = "track";
  turns.filter(turn => turn.speaker === speaker).forEach(turn => {
    const bar = document.createElement("button");
    bar.className = "turn";
    const left = Math.max(0, turn.start / totalDuration * 100);
    const width = Math.max(0.7, (turn.end - turn.start) / totalDuration * 100);
    bar.style.left = left + "%";
    bar.style.width = Math.min(width, 100 - left) + "%";
    bar.style.background = colors[index % colors.length];
    bar.title = speaker + " · " + formatTime(turn.start) + "–" + formatTime(turn.end);
    bar.addEventListener("click", () => seekTo(turn.start));
    track.appendChild(bar);
  });
  lane.appendChild(label);
  lane.appendChild(track);
  speakerLanes.appendChild(lane);
});

const transcriptButtons = [];
segments.forEach((segment, index) => {
  const button = document.createElement("button");
  button.className = "segment";
  button.dataset.index = String(index);

  const meta = document.createElement("div");
  meta.className = "meta";
  meta.textContent = "[" + segment.start.toFixed(2) + "s – " +
                     segment.end.toFixed(2) + "s] " + segment.speaker;

  const text = document.createElement("div");
  text.textContent = segment.text;

  const emotion = document.createElement("div");
  emotion.className = "emotion";
  emotion.textContent = segment.emotion;

  button.appendChild(meta);
  button.appendChild(text);
  button.appendChild(emotion);
  button.addEventListener("click", () => seekTo(segment.start));
  transcriptList.appendChild(button);
  transcriptButtons.push(button);
});

audio.addEventListener("timeupdate", () => {
  const current = audio.currentTime;
  const found = segments.findIndex(
    segment => current >= segment.start && current <= segment.end
  );
  if (found !== activeIndex) {
    transcriptButtons.forEach((button, index) => {
      button.classList.toggle("active", index === found);
    });
    activeIndex = found;
    if (found >= 0) {
      transcriptButtons[found].scrollIntoView({block:"nearest", behavior:"smooth"});
    }
  }
});
</script>
</body>
</html>
"""
    document = (
        template.replace("__AUDIO_URL__", audio_url)
        .replace("__SEGMENTS__", segments_json)
        .replace("__TURNS__", turns_json)
        .replace("__COLORS__", colors_json)
        .replace("__DURATION__", str(duration))
    )
    components.html(document, height=690, scrolling=True)


def render_speaker_analytics(result):
    st.subheader("Speaker analytics")
    status = result.get("diarization_status", "disabled")
    if status == "disabled":
        st.info("Speaker diarization was disabled for this analysis.")
        return
    if status == "failed":
        st.warning("Speaker diarization failed. The transcript is available, but speaker labels are unavailable.")
        if result.get("diarization_error"):
            st.caption(result["diarization_error"])
        return
    if status == "no_speakers_detected":
        st.warning("The model ran but did not detect speaker turns. Try a clearer recording.")
        return

    speakers = result.get("speakers", [])
    if not speakers:
        st.warning("No speakers were detected in this recording.")
        return

    total_activity = float(result.get("total_detected_speech_time", 0.0))
    overlaps = result.get("overlap_events", [])
    st.caption(
        f"{len(speakers)} speakers · {result.get('total_speaking_turns', 0)} "
        f"detected turns · {total_activity:.1f}s of speaker activity"
    )

    columns = st.columns(min(3, len(speakers)))
    for index, speaker in enumerate(speakers):
        with columns[index % len(columns)]:
            with st.container(border=True):
                st.markdown(f"**{speaker['speaker_id']}**")
                st.metric("Speaking time", f"{speaker['estimated_speaking_time']:.1f}s")
                st.metric("Participation", f"{speaker['speaking_percentage']:.1f}%")
                st.caption(
                    f"{speaker['turn_count']} turns · "
                    f"average {speaker['average_turn_duration']:.1f}s"
                )
                st.caption(
                    f"Longest turn: {speaker['longest_turn']:.1f}s · "
                    f"overlap events: {speaker['overlap_count']}"
                )
                st.progress(
                    min(max(float(speaker["speaking_percentage"]) / 100, 0), 1)
                )
                distribution = speaker.get("emotion_distribution", {})
                if distribution:
                    top_emotion = max(distribution, key=distribution.get)
                    st.caption(
                        "Most frequent vocal label: "
                        f"{top_emotion.title()} ({distribution[top_emotion]})"
                    )
                confidence = speaker.get("average_emotion_confidence")
                if confidence is not None:
                    st.caption(f"Average emotion confidence: {confidence * 100:.0f}%")

    # Use native Streamlit elements instead of Altair/PyArrow-backed charts.
    # This keeps the analytics tab usable on deployments with a broken Arrow wheel.
    st.markdown("**Speaking-time comparison**")
    max_speaking_time = max(
        (float(speaker.get("estimated_speaking_time", 0.0)) for speaker in speakers),
        default=0.0,
    )
    for speaker in speakers:
        speaking_time = max(
            0.0, float(speaker.get("estimated_speaking_time", 0.0))
        )
        ratio = speaking_time / max_speaking_time if max_speaking_time > 0 else 0.0
        st.markdown(
            f"**{speaker['speaker_id']}** — {speaking_time:.1f}s "
            f"({float(speaker.get('speaking_percentage', 0.0)):.1f}%)"
        )
        st.progress(min(max(ratio, 0.0), 1.0))

    if overlaps:
        st.markdown("**Overlapping speech events**")
        st.caption(
            "These are simultaneous speech intervals. They are not automatically "
            "interpreted as interruptions."
        )
        for event in overlaps:
            speaker_names = ", ".join(
                str(name) for name in event.get("speakers", [])
            ) or "Unknown speakers"
            st.write(
                f"- {float(event.get('start', 0.0)):.2f}s–"
                f"{float(event.get('end', 0.0)):.2f}s "
                f"({float(event.get('duration', 0.0)):.2f}s): {speaker_names}"
            )
    else:
        st.caption("No overlapping speech intervals were detected.")

    emotion_rows = [
        (speaker["speaker_id"], emotion.title(), int(count))
        for speaker in speakers
        for emotion, count in speaker.get("emotion_distribution", {}).items()
    ]
    if emotion_rows:
        st.markdown("**Vocal-expression distribution by speaker**")
        for speaker_id, emotion_label, count in emotion_rows:
            st.write(f"- **{speaker_id}** — {emotion_label}: {count} segment(s)")


def render_summary(summary):
    st.subheader("Meeting intelligence")
    if not summary:
        st.info("Meeting summary generation was disabled.")
        return

    st.caption(f"Summary source: {summary.get('provider', 'Unknown')}")
    if summary.get("warning"):
        st.warning(summary["warning"])
    if summary.get("note"):
        st.info(summary["note"])

    st.markdown("**Executive summary**")
    st.write(summary.get("overview", "No summary available."))

    for key, title in [
        ("key_points", "Key discussion points"),
        ("topics", "Topics discussed"),
        ("decisions", "Decisions"),
        ("unresolved_questions", "Unresolved questions"),
    ]:
        values = summary.get(key, [])
        if values:
            st.markdown(f"**{title}**")
            for value in values:
                st.write(f"- {value}")

    action_items = summary.get("action_items", [])
    if action_items:
        st.markdown("**Action items**")
        for index, item in enumerate(action_items, start=1):
            if isinstance(item, dict):
                st.markdown(
                    f"{index}. **{item.get('task', 'Task not specified')}** "
                    f"— Owner: {item.get('owner', 'Not specified')} · "
                    f"Deadline: {item.get('deadline', 'Not specified')}"
                )
                if item.get("evidence"):
                    st.caption(f"Evidence: {item['evidence']}")
            else:
                st.write(f"{index}. {item}")

    contributions = summary.get("speaker_contributions", [])
    if contributions:
        st.markdown("**Speaker contributions**")
        for item in contributions:
            st.write(
                f"**{item.get('speaker', 'Unknown')}:** "
                f"{item.get('contribution', '')}"
            )


def render_ask_voiceiq(result, groq_key):
    st.subheader("Ask VoiceIQ")
    st.caption(
        "Ask questions about this recording. Answers are grounded in the transcript "
        "and include timestamped evidence."
    )
    if not groq_key:
        st.info(
            "No Groq API key is configured. Ask VoiceIQ will use local transcript "
            "keyword retrieval. Add a Groq key in the sidebar for natural-language answers."
        )

    history = st.session_state.setdefault("voiceiq_chat_history", [])
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            for evidence in message.get("evidence", []):
                st.caption(
                    f"{evidence['speaker']} · "
                    f"{evidence['start']:.2f}s–{evidence['end']:.2f}s: "
                    f"{evidence['text']}"
                )

    with st.form("voiceiq_qa_form", clear_on_submit=True):
        question = st.text_input(
            "Your question",
            placeholder="e.g. What did the team complete this week?",
        )
        submitted = st.form_submit_button("Ask VoiceIQ", type="primary")

    if submitted and question.strip():
        st.session_state.voiceiq_chat_history.append({
            "role": "user",
            "content": question,
            "evidence": [],
        })
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the transcript..."):
                response = answer_question(
                    question,
                    result.get("segments", []),
                    groq_api_key=groq_key or None,
                )
            st.markdown(response["answer"])
            st.caption(f"Answer mode: {response.get('mode', 'Unknown')}")
            if response.get("warning"):
                st.caption(f"LLM fallback: {response['warning']}")
            for evidence in response.get("evidence", []):
                st.caption(
                    f"{evidence['speaker']} · "
                    f"{evidence['start']:.2f}s–{evidence['end']:.2f}s: "
                    f"{evidence['text']}"
                )
        st.session_state.voiceiq_chat_history.append({
            "role": "assistant",
            "content": response["answer"],
            "evidence": response.get("evidence", []),
        })


with st.sidebar:
    st.header("Configuration")
    hf_token = st.text_input(
        "Hugging Face token",
        type="password",
        help=(
            "Required for speaker separation. Accept both pyannote/speaker-diarization-3.1 "
            "and pyannote/segmentation-3.0 model conditions."
        ),
    )
    enable_diarization = st.checkbox(
        "Enable speaker diarization",
        value=True,
        help="Enabled by default. Requires the Hugging Face token above.",
    )
    enable_emotion = st.checkbox(
        "Enable emotion classification",
        value=False,
        help="Optional and CPU-intensive. Enable only when vocal-expression labels are needed.",
    )
    enable_summary = st.checkbox("Generate meeting summary", value=True)
    groq_key = st.text_input("Groq API key (optional)", type="password")
    st.caption("Credentials are used for this session only.")
    with st.expander("Runtime diagnostics"):
        from importlib.metadata import PackageNotFoundError, version

        for package_name in ("torch", "torchaudio", "pyannote.audio", "numpy"):
            try:
                installed_version = version(package_name)
            except PackageNotFoundError:
                installed_version = "not installed"
            st.caption(f"{package_name}: {installed_version}")
        st.caption(
            "After a dependency change, verify that these versions match "
            "requirements.txt. The app process must be restarted to load new packages."
        )
    st.caption(
        "CPU-friendly defaults: pyannote and Whisper are cached; Whisper uses a smaller "
        "search beam; emotion analysis starts off."
    )
    st.caption("Set GROQ_MODEL in deployment secrets to override the default Groq model.")

st.markdown("### Add an audio recording")
input_mode = st.radio(
    "Choose how to provide audio",
    ["Record voice", "Upload audio"],
    horizontal=True,
    key="voiceiq_audio_source",
)

audio_bytes = None
audio_filename = None
audio_mime = "audio/wav"

if input_mode == "Record voice":
    st.caption(
        "Record directly from your microphone. Your browser will ask for microphone "
        "permission. VoiceIQ records at 16 kHz, which is suitable for speech recognition."
    )
    recording = st.audio_input(
        "Record a voice message",
        sample_rate=16000,
        key="voiceiq_microphone_recording",
    )
    if recording is not None:
        audio_bytes = recording.getvalue()
        audio_filename = "microphone_recording.wav"
        audio_mime = "audio/wav"
else:
    uploaded = st.file_uploader(
        "Choose an audio recording",
        type=["wav", "mp3", "m4a", "ogg", "flac"],
        key="voiceiq_audio_file_upload",
    )
    if uploaded is not None:
        audio_bytes = uploaded.getvalue()
        audio_filename = Path(uploaded.name).name
        audio_mime = mimetypes.guess_type(audio_filename)[0] or "audio/wav"

if audio_bytes:
    source_fingerprint = hashlib.sha256(
        input_mode.encode("utf-8") + b":" + audio_filename.encode("utf-8") + b":" + audio_bytes
    ).hexdigest()

    if st.session_state.get("voiceiq_source_fingerprint") != source_fingerprint:
        st.session_state["voiceiq_source_fingerprint"] = source_fingerprint
        st.session_state.pop("voiceiq_analysis_result", None)
        st.session_state.pop("voiceiq_audio_bytes", None)
        st.session_state["voiceiq_chat_history"] = []

    st.audio(audio_bytes, format=audio_mime)

    if st.button("Analyze recording", type="primary", key="voiceiq_analyze_recording"):
        suffix = Path(audio_filename).suffix.lower() or ".wav"
        audio_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(audio_bytes)
                audio_path = tmp.name

            with st.spinner(
                "Analyzing audio. The first model run may take several minutes..."
            ):
                result = analyze_audio(
                    audio_path,
                    enable_diarization=enable_diarization,
                    enable_emotion=enable_emotion,
                    enable_summary=enable_summary,
                    hf_token=hf_token or None,
                    groq_api_key=groq_key or None,
                )

            st.session_state["voiceiq_analysis_result"] = result
            st.session_state["voiceiq_audio_bytes"] = audio_bytes
            st.session_state["voiceiq_filename"] = audio_filename
            st.session_state["voiceiq_chat_history"] = []
            st.success("Analysis completed")
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.exception(exc)
        finally:
            if audio_path:
                Path(audio_path).unlink(missing_ok=True)
else:
    # Clear a previous result when the selected recording is removed or the
    # user switches to an input mode that has no recording selected yet.
    if st.session_state.get("voiceiq_source_fingerprint"):
        st.session_state.pop("voiceiq_source_fingerprint", None)
        st.session_state.pop("voiceiq_analysis_result", None)
        st.session_state.pop("voiceiq_audio_bytes", None)
        st.session_state.pop("voiceiq_filename", None)
        st.session_state["voiceiq_chat_history"] = []
    st.info(
        "Record a voice message above or select an audio file to begin analysis."
    )

result = st.session_state.get("voiceiq_analysis_result")
if result:
    st.divider()
    metadata = result.get("metadata", {})
    st.subheader("Analysis overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Duration", f"{metadata.get('duration', 0):.1f}s")
    col2.metric("Speakers", len(result.get("speakers", [])))
    col3.metric("Transcript segments", len(result.get("segments", [])))
    col4.metric("Language", str(metadata.get("language", "Unknown")).upper())

    diarization_status = result.get("diarization_status", "disabled")
    if diarization_status == "completed":
        st.success(
            f"Speaker separation completed: {len(result.get('speakers', []))} speaker(s) detected."
        )
        unassigned = int(result.get("unassigned_transcript_segments", 0))
        if unassigned:
            st.warning(
                f"{unassigned} transcript segment(s) could not be matched to a speaker."
            )
    elif diarization_status == "failed":
        st.warning(
            "Speaker separation failed. VoiceIQ retained the transcript without speaker labels."
        )
        if result.get("diarization_error"):
            st.caption(result["diarization_error"])
    elif diarization_status == "no_speakers_detected":
        st.warning("The diarization model ran but did not detect speaker turns.")
    else:
        st.info("Speaker separation was disabled for this analysis.")

    tabs = st.tabs([
        "Transcript & playback",
        "Speaker analytics",
        "Meeting intelligence",
        "Ask VoiceIQ",
    ])

    with tabs[0]:
        st.markdown("### Synchronized audio and transcript")
        render_synced_player(
            st.session_state.get("voiceiq_audio_bytes", b""),
            st.session_state.get("voiceiq_filename", "recording.wav"),
            result,
        )
        st.markdown("### Transcript")
        segments = result.get("segments", [])
        speaker_options = ["All speakers"] + sorted({
            segment.get("speaker", "Unknown") for segment in segments
        })
        selected_speaker = st.selectbox("Filter transcript by speaker", speaker_options)
        for segment in segments:
            if selected_speaker != "All speakers" and segment.get("speaker") != selected_speaker:
                continue
            confidence = segment.get("emotion_confidence")
            emotion_label = emotion_text(segment)
            st.markdown(
                f"**[{segment['start']:.2f}s – {segment['end']:.2f}s] "
                f"{segment.get('speaker', 'Unknown')}** · _{emotion_label}_"
            )
            st.write(segment.get("text", ""))
            if confidence is not None:
                st.progress(min(max(float(confidence), 0.0), 1.0))

    with tabs[1]:
        render_speaker_analytics(result)

    with tabs[2]:
        render_summary(result.get("summary"))

    with tabs[3]:
        render_ask_voiceiq(result, groq_key)

    st.divider()
    st.download_button(
        "Download full analysis (JSON)",
        data=json.dumps(result, indent=2, ensure_ascii=False),
        file_name="voiceiq_analysis.json",
        mime="application/json",
    )

else:
    st.info(
        "Upload an audio recording and click **Analyze recording**. "
        "Your analysis will remain available in this session while you explore the tabs."
    )

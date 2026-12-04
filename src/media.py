import os
import re
import time
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

MODEL_NAME = "gemini-3.5-flash-lite"  # update if "model not found"
model = genai.GenerativeModel(MODEL_NAME)

AUDIO_PROMPT = (
    "Transcribe this audio accurately. Put every sentence or short passage "
    "on its own line, starting with a timestamp in the format [MM:SS]. "
    "Output only the transcript."
)
VIDEO_PROMPT = (
    "Transcribe the speech in this video. Put every sentence or short passage "
    "on its own line, starting with a timestamp in the format [MM:SS]. "
    "Where something important is shown on screen, add a line like "
    "[MM:SS] (Visual: short description). Output only the transcript."
)


def transcribe(path, is_video=False):
    f = genai.upload_file(path)
    while f.state.name == "PROCESSING":
        time.sleep(2)
        f = genai.get_file(f.name)
    if f.state.name == "FAILED":
        raise RuntimeError("Gemini could not process this file.")
    resp = model.generate_content([f, VIDEO_PROMPT if is_video else AUDIO_PROMPT])
    try:
        genai.delete_file(f.name)
    except Exception:
        pass
    return resp.text


def transcript_to_chunks(text, source, kind, lines_per_chunk=6):
    """Group transcript lines into chunks that keep their start timestamp."""
    pattern = re.compile(r"^\[(\d{1,2}:\d{2}(?::\d{2})?)\]\s*(.*)")
    chunks, current, start_ts = [], [], None

    def flush():
        if current:
            chunks.append({"text": " ".join(current), "source": source,
                           "location": start_ts or "00:00", "type": kind})

    count = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = pattern.match(line)
        if m:
            if count >= lines_per_chunk:
                flush()
                current, count, start_ts = [], 0, None
            if start_ts is None:
                start_ts = m.group(1)
            current.append(m.group(2))
            count += 1
        else:
            current.append(line)
    flush()
    return chunks
"""An agent that listens to a recording and answers in text: audio in, text out, no model.

Attach a WAV recording in the chat panel and it answers with what the
recording is -- how long, at what rate, how many channels, how loud at its
peak, and the pitch of its main tone. Standard library only, and nothing
guessed, so an evaluation suite can state every answer in advance.

What it shows of the protocol:

- `input_modalities=["text", "audio"]` in the manifest: the chat panel and the
  evaluation runner send a recording as an audio part, and refuse a file this
  agent could not read rather than sending it;
- `request.audio_clips`, the audio parts of the message, base64 with their type;
- a text-only reply to a message that was not text.
"""

from __future__ import annotations

import base64
import io
import math
import struct
import wave

from hopsworks_agents.protocol import AgentApp, AgentError, AgentResponse


HELP = "Attach a WAV recording and I will tell you its length, rate, loudness and pitch."

app = AgentApp(
    name="Audio inspector",
    description="Describes a WAV recording you attach: length, rate, loudness, pitch.",
    input_modalities=["text", "audio"],
    output_modalities=["text"],
    welcome_message=f"Hello! {HELP}",
    placeholder="Attach a WAV recording",
)

_FORMATS = {1: "b", 2: "h", 4: "i"}


def _samples(recording: wave.Wave_read) -> list[int]:
    """The first channel's samples, signed."""
    width = recording.getsampwidth()
    channels = recording.getnchannels()
    raw = recording.readframes(recording.getnframes())
    if width not in _FORMATS:
        raise AgentError(
            f"I read 8-, 16- and 32-bit WAV, not {8 * width}-bit.",
            "bad_audio",
            400,
        )
    values = struct.unpack(f"<{len(raw) // width}{_FORMATS[width]}", raw)
    if width == 1:
        # 8-bit WAV is unsigned
        values = [v + 128 if v < 0 else v - 128 for v in values]
    return list(values[::channels])


def describe(data: bytes, name: str = "the recording") -> str:
    """One sentence about a WAV recording."""
    try:
        recording = wave.open(io.BytesIO(data), "rb")
    except (wave.Error, EOFError) as exc:
        raise AgentError(
            f"I could not read {name} as a WAV recording: {exc}", "bad_audio", 400
        ) from exc
    with recording:
        rate = recording.getframerate()
        channels = recording.getnchannels()
        full_scale = 2 ** (8 * recording.getsampwidth() - 1)
        samples = _samples(recording)
    if not samples:
        return f"{name} is empty."
    seconds = len(samples) / rate
    peak = max(abs(s) for s in samples)
    loudness = (
        "silent" if peak == 0 else f"peak {20 * math.log10(peak / full_scale):.1f} dBFS"
    )
    # Zero crossings per second over two: the main tone's pitch, for a tone.
    crossings = sum(
        1 for a, b in zip(samples, samples[1:]) if (a < 0 <= b) or (b < 0 <= a)
    )
    pitch = round(crossings / seconds / 2) if peak else 0
    tone = f", main tone about {pitch} Hz" if pitch else ""
    layout = "mono" if channels == 1 else f"{channels} channels"
    return f"{name}: {seconds:.2f} s at {rate} Hz, {layout}, {loudness}{tone}."


@app.chat
async def chat(request, ctx):
    if not request.audio_clips:
        return AgentResponse.text(HELP)
    sentences = []
    for index, part in enumerate(request.audio_clips, start=1):
        if "wav" not in part.media_type:
            raise AgentError(
                f"I read WAV recordings only, not {part.media_type}.", "bad_audio", 400
            )
        name = "the recording" if len(request.audio_clips) == 1 else f"recording {index}"
        sentences.append(describe(base64.b64decode(part.data), name))
    text = " ".join(sentences)
    return AgentResponse.text(text[0].upper() + text[1:])


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)

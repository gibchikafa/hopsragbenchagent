"""An agent that reads a picture and returns one: image in, image out, no model.

Attach a picture in the chat panel and it answers with what the picture is --
its size, its format, its average colour and the colour most of it is -- and
sends back a grayscale copy. Nothing it says is guessed, so an evaluation
suite can state every answer in advance, and the picture it returns is graded
by the part checks (`response_part`) and shown on the run page.

What it shows of the protocol:

- `input_modalities=["text", "image"]` in the manifest: the chat panel and the
  evaluation runner send a picture as an image part, and refuse a file this
  agent could not read rather than sending it;
- `request.images`, the image parts of the message, base64 with their type;
- a reply of a text part and an image part (`AgentResponse.parts`).
"""

from __future__ import annotations

import base64
import io

from hopsworks_agents.protocol import (
    AgentApp,
    AgentError,
    AgentResponse,
    ImageContent,
    TextContent,
)
from PIL import Image, UnidentifiedImageError


HELP = "Attach a picture (PNG, JPEG, GIF or WebP) and I will describe it and send it back in gray."

#: The most pixels a side the colours are read from.
SAMPLE_SIDE = 256

#: Names for the colours a picture is mostly made of, by the nearest of these.
COLOURS = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "gray": (128, 128, 128),
    "red": (220, 30, 30),
    "green": (30, 160, 60),
    "blue": (30, 60, 220),
    "yellow": (240, 220, 40),
    "orange": (245, 140, 30),
    "purple": (130, 50, 170),
    "pink": (240, 130, 180),
    "brown": (130, 80, 40),
    "cyan": (40, 200, 220),
}

app = AgentApp(
    name="Image inspector",
    description="Describes a picture you attach and sends it back in gray.",
    input_modalities=["text", "image"],
    output_modalities=["text", "image"],
    welcome_message=f"Hello! {HELP}",
    placeholder="Attach a picture",
)


def _nearest(rgb: tuple[int, int, int]) -> str:
    return min(
        COLOURS,
        key=lambda name: sum((a - b) ** 2 for a, b in zip(rgb, COLOURS[name])),
    )


def _open(part) -> Image.Image:
    try:
        picture = Image.open(io.BytesIO(base64.b64decode(part.data)))
        picture.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise AgentError(
            f"I could not read the attached {part.media_type} as a picture.",
            "bad_image",
            400,
        ) from exc
    return picture


def describe(picture: Image.Image) -> str:
    """One sentence about a picture: size, format, average colour, the colour most of it is."""
    rgb = picture.convert("RGB")
    width, height = rgb.size
    # The colours are read from at most SAMPLE_SIDE pixels a side, picked without
    # blending, so a photograph costs what a thumbnail does and a small picture
    # is read exactly.
    sample = rgb
    if max(rgb.size) > SAMPLE_SIDE:
        scale = SAMPLE_SIDE / max(rgb.size)
        sample = rgb.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.NEAREST,
        )
    raw = sample.tobytes()
    pixels = [tuple(raw[i : i + 3]) for i in range(0, len(raw), 3)]
    mean = tuple(round(sum(channel) / len(pixels)) for channel in zip(*pixels))
    named: dict[str, int] = {}
    for pixel in pixels:
        name = _nearest(pixel)
        named[name] = named.get(name, 0) + 1
    mostly, count = max(named.items(), key=lambda item: (item[1], item[0]))
    share = round(100 * count / len(pixels))
    return (
        f"A {width}x{height} {picture.format or 'image'} picture. "
        f"Average colour #{mean[0]:02x}{mean[1]:02x}{mean[2]:02x}; "
        f"mostly {mostly} ({share}% of pixels)."
    )


def _gray_png(picture: Image.Image) -> str:
    out = io.BytesIO()
    picture.convert("L").save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


@app.chat
async def chat(request, ctx):
    if not request.images:
        return AgentResponse.text(HELP)
    sentences = []
    grays = []
    for part in request.images:
        picture = _open(part)
        sentences.append(describe(picture))
        grays.append(ImageContent(media_type="image/png", data=_gray_png(picture)))
    text = " ".join(sentences) + " The gray copy is attached."
    return AgentResponse.parts(TextContent(text=text), *grays)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)

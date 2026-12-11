"""The benchmark's named face boxes, drawn on the frame and put into words.

ludius says whose face is where; nothing here detects or recognises. Drawing
is this suite's choice, so it can be turned off and the names still reach the
model as text.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, ImageDraw

from ludius_agent.binding import ImageBytes

COLORS = ("cyan", "yellow", "magenta", "lime", "orange", "red")


def display_name(person: str) -> str:
    """A person as the model reads them; the wire keeps the benchmark's lowercase id."""
    return person.title()


@dataclass(frozen=True)
class Face:
    person: str
    box: tuple[int, int, int, int]


def parse_faces(wire) -> tuple[Face, ...]:
    """`[{"person", "box": [x0, y0, x1, y1]}]`, exactly, or a ValueError."""
    if not isinstance(wire, list):
        raise ValueError("faces must be a list")
    faces = []
    for item in wire:
        if not isinstance(item, dict) or set(item) != {"person", "box"}:
            raise ValueError("a face is exactly a person and a box")
        person, box = item["person"], item["box"]
        if not isinstance(person, str) or not person.strip():
            raise ValueError("a face names its person")
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(type(v) is not int for v in box)
            or box[0] >= box[2]
            or box[1] >= box[3]
        ):
            raise ValueError("a box is four integers x0 < x1, y0 < y1")
        faces.append(Face(person, tuple(box)))
    return tuple(faces)


# A request to a closed reasoning model through an OpenAI-compatible proxy was
# refused once its encoded images passed about 6.8 MB (measured: 29 frames of
# 230 KB passed, 30 did not; a PNG frame is 2.1 MB). At quality 85 a
# 1920-wide frame is at most 175 KB.
JPEG_QUALITY = 85


def as_jpeg(image: ImageBytes) -> ImageBytes:
    """The frame re-encoded small enough for many of them to share one request."""
    out = io.BytesIO()
    Image.open(io.BytesIO(image.data)).convert("RGB").save(out, "JPEG", quality=JPEG_QUALITY)
    return ImageBytes(out.getvalue(), "jpg")


def annotate(
    image: ImageBytes, faces: tuple[Face, ...], *, draw_boxes: bool
) -> tuple[ImageBytes, str]:
    """The frame the model sees and the line that says who is in it.

    A colour belongs to a name, sorted, so one person keeps one colour across
    the frames of a view no matter what order the boxes arrived in — and a
    face the panorama's seam cut in two is two boxes of one colour and one line.
    """
    people = sorted({face.person for face in faces})
    if not people:
        return image, "Faces recognized: none"
    frame = Image.open(io.BytesIO(image.data)).convert("RGB")
    # Held to the frame whether or not anything is drawn: a box the frame
    # cannot hold is the benchmark naming a face in some other picture.
    for face in faces:
        if face.box[2] > frame.width or face.box[3] > frame.height or min(face.box) < 0:
            raise ValueError(f"{face.person}'s box {face.box} is outside the {frame.size} frame")
    if not draw_boxes:
        return image, f"Faces recognized: {', '.join(display_name(p) for p in people)}"
    # Drawing's own limit and no one else's: text names any number of people.
    if len(people) > len(COLORS):
        raise ValueError(
            f"{len(people)} people in view and only {len(COLORS)} colours to tell them by"
        )
    color = dict(zip(people, COLORS, strict=False))
    draw = ImageDraw.Draw(frame)
    for face in faces:
        draw.rectangle(face.box, outline=color[face.person], width=3)
    out = io.BytesIO()
    frame.save(out, "PNG")
    return ImageBytes(out.getvalue(), "png"), "\n".join(
        f"{color[p]} box: {display_name(p)}" for p in people
    )

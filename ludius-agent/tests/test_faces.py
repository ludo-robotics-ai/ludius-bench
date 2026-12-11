"""Boxes and names arrive from the benchmark; this suite only draws and words them."""

import io

import httpx
import pytest
from PIL import Image

from ludius_agent.binding import ImageBytes
from ludius_agent.environment.async_client import AsyncServeClient
from ludius_agent.environment.faces import annotate, parse_faces
from ludius_agent.environment.wire import NoRenderer, ViewNotFound

EMILY = {"person": "emily", "box": [10, 10, 30, 40]}
MINA = {"person": "mina", "box": [50, 10, 70, 40]}


def frame() -> ImageBytes:
    out = io.BytesIO()
    Image.new("RGB", (100, 50), "black").save(out, "PNG")
    return ImageBytes(out.getvalue(), "png")


def pixel(image: ImageBytes, at) -> tuple:
    return Image.open(io.BytesIO(image.data)).convert("RGB").getpixel(at)


def test_boxes_are_drawn_in_a_colour_the_text_names():
    image, text = annotate(frame(), parse_faces([MINA, EMILY]), draw_boxes=True)
    assert text == "cyan box: Emily\nyellow box: Mina"
    assert pixel(image, (10, 20)) == (0, 255, 255)
    assert pixel(image, (50, 20)) == (255, 255, 0)


def test_a_colour_follows_the_name_not_the_order_it_arrived_in():
    _, text = annotate(frame(), parse_faces([EMILY]), draw_boxes=True)
    assert text == "cyan box: Emily"
    _, text = annotate(frame(), parse_faces([EMILY, MINA]), draw_boxes=True)
    assert text == "cyan box: Emily\nyellow box: Mina"


def test_a_face_cut_by_the_seam_is_two_boxes_one_line():
    halves = [
        {"person": "emily", "box": [0, 10, 8, 40]},
        {"person": "emily", "box": [92, 10, 100, 40]},
    ]
    image, text = annotate(frame(), parse_faces(halves), draw_boxes=True)
    assert text == "cyan box: Emily"
    assert pixel(image, (0, 20)) == pixel(image, (99, 20)) == (0, 255, 255)


def test_without_boxes_the_frame_is_untouched_and_the_names_remain():
    source = frame()
    image, text = annotate(source, parse_faces([MINA, EMILY]), draw_boxes=False)
    assert image is source
    assert text == "Faces recognized: Emily, Mina"


def test_nobody_in_view_says_so_either_way():
    for draw in (True, False):
        _, text = annotate(frame(), (), draw_boxes=draw)
        assert text == "Faces recognized: none"


@pytest.mark.parametrize(
    "wire",
    [
        {"faces": []},
        [{"person": "emily"}],
        [{"person": "", "box": [0, 0, 1, 1]}],
        [{"person": "emily", "box": [0, 0, 1]}],
        [{"person": "emily", "box": [0, 0, 1, 1.5]}],
        [{"person": "emily", "box": [5, 0, 1, 1]}],
        [{"person": "emily", "box": [0, 0, 1, 1], "extra": 1}],
    ],
)
def test_a_malformed_face_is_refused(wire):
    with pytest.raises(ValueError):
        parse_faces(wire)


@pytest.mark.parametrize(("status", "error"), [(404, ViewNotFound), (503, NoRenderer)])
async def test_the_faces_of_a_view_are_absent_the_way_the_view_is(status, error):
    async def serve(request):
        assert request.url.path == "/view/k1/faces"
        return httpx.Response(status, json={"detail": "no such thing"})

    client = AsyncServeClient("http://world", timeout=5, transport=httpx.MockTransport(serve))
    try:
        with pytest.raises(error, match="no such thing"):
            await client.faces("k1")
    finally:
        await client.aclose()


@pytest.mark.parametrize("draw", [True, False])
@pytest.mark.parametrize("box", [[90, 10, 101, 40], [10, 10, 30, 51]])
def test_a_box_outside_the_frame_is_refused_whether_or_not_it_is_drawn(box, draw):
    with pytest.raises(ValueError, match="outside"):
        annotate(frame(), parse_faces([{"person": "emily", "box": box}]), draw_boxes=draw)


def test_more_people_than_colours_is_a_limit_of_drawing_only():
    crowd = parse_faces([{"person": f"p{n}", "box": [n, 0, n + 1, 1]} for n in range(7)])
    assert annotate(frame(), crowd, draw_boxes=False)[1].startswith("Faces recognized: P0, P1")
    with pytest.raises(ValueError, match="colours"):
        annotate(frame(), crowd, draw_boxes=True)

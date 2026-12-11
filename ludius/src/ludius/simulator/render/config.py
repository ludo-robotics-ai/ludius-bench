"""What the renderer was set to, which is part of what a run is.

Two runs at different resolutions or sample counts did not see the same
pictures, so these go in the cache key and in the log, and their scores never
share a table.
"""

from __future__ import annotations

import os
import sys
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

# What a refusal over a missing asset says to do.
FETCH_ASSETS = "install a week with tools/fetch.py week, which brings the assets it runs with"

# Cycles device names. CPU works everywhere and is slow enough to be a choice
# rather than a fallback. A closed set, like every other vocabulary here, so a
# wrong one is refused at construction rather than deep inside Blender.
Device = Literal["METAL", "OPTIX", "CUDA", "HIP", "ONEAPI", "CPU"]
DEVICES: tuple[str, ...] = get_args(Device)


def default_device() -> Device:
    """The device to draw with, or a crash saying to name one.

    METAL on macOS because that is what a Mac has; anywhere else there is no
    right guess, and guessing CPU would turn a missing GPU into a run that is
    forty times slower and says nothing. Set `LUDIUS_RENDER_DEVICE` to choose.
    """
    named = os.environ.get("LUDIUS_RENDER_DEVICE")
    if named:
        if named not in DEVICES:
            raise ValueError(f"LUDIUS_RENDER_DEVICE is {named!r}; expected one of {list(DEVICES)}")
        return named
    if sys.platform == "darwin":
        return "METAL"
    raise RuntimeError(
        f"no render device default off macOS — set LUDIUS_RENDER_DEVICE to one of {list(DEVICES)}"
    )


class RenderConfig(BaseModel):
    """The observation is a 360°x180° equirectangular frame, and Cycles draws it.

    There is no backend field: EEVEE cannot render a panoramic camera and does
    not say so — it accepts the setting and returns a flat perspective frame.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Even, because `height` is `width // 2` and an odd width would truncate
    # into a frame that is not quite 2:1 without saying so.
    width: int = Field(default=1920, gt=0, multiple_of=2)
    # Sixteen rather than 128: a frame goes from 6.6 s to 2.4 s on an RTX 5090,
    # and from 37-57 s to 5.6-11 s on an M4 Pro, where the spread is the laptop's
    # own GPU being shared with a desktop. Cutting samples is the one measured
    # render trade that costs the expression anything, and it is
    # a step rather than a slope — the cost is paid going below 128 at all, and
    # 16 does not pay it again while being three times faster than 48.
    #
    # The face-legibility table below was measured at 128 and not again at 16.
    # What the 128-versus-16 comparison establishes is weaker than that table:
    # that the expression's shape survives as well as redrawing at another seed
    # preserves it, not that six moods are still six.
    samples: int = Field(default=16, gt=0)
    # Which GPU draws it. Not in the cache key below: the cache lives inside one
    # run's directory, so it is never shared across machines, and two Cycles
    # devices at the same resolution and sample count draw the same picture.
    device: Device = Field(default_factory=default_device)

    @property
    def height(self) -> int:
        """Equirectangular is 360 by 180, so the frame is always 2:1."""
        return self.width // 2

    def key(self) -> str:
        return f"w{self.width}-s{self.samples}"

"""Drawing a scene: the equirect camera, the avatars, the light and the cache."""


class RenderError(RuntimeError):
    """A scene or an asset this renderer cannot draw. Raised rather than exiting,
    because rendering runs inside the serving process."""

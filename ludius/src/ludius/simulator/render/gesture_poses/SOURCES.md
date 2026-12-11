# Sampled gesture poses

Each `<name>.json` here is one frame of a **Microsoft Rocketbox** animation clip,
its curated upper-body local bone rotations (arms, hands/fingers, spine, neck,
head — never the pelvis or legs), **retargeted onto the avatar**. The avatars and
the clips share the `Bip01` skeleton but NOT the same rest: the avatars bind in an
A-pose (arms ~45° out) while the clips rest arms-down (~43° apart). So the bake
matches the clip bone's WORLD orientation on the avatar, parent bone first,
and stores the avatar's local rotations — a plain local-rotation copy would splay
the arms. `person.gesture.apply_gesture` lays the stored pose over the standing stance.

- **Source**: [microsoft/Microsoft-Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox),
  `Assets/Animations/all_animations_max_motextr_static/` (the fixed-root variant).
- **License**: MIT (© Microsoft). Each JSON records its `source` clip, `frame`,
  and a short `sha256_source` so the bake is auditable and reproducible.
- The `Gesture` vocabulary (`scene/vocabulary.py`) is a curated SUBSET of these
  poses, not their equal: every sampled name it lists must have a pose file here
  (`tests/test_gesture_poses.py` enforces that one direction), but a baked pose
  with no vocabulary entry is a candidate, not a broken gesture. The vocabulary's
  38 sampled gestures are the human-scrubbed captures in `mit_manual_capture/`;
  each JSON self-records the `source` clip, `frame`, and `sha256_source` it came
  from, so provenance lives per-file rather than in a table here.

The source `.max.fbx` clips are not vendored in git (only the baked poses are).
Reproducibility is pinned two ways:
- **Upstream**: each pose JSON records `source` + `sha256_source`; the clip is at
  the GitHub path above (MIT, stable).
- **Mirror**: the maintainers' data hub keeps a copy of the source clips,
  outside the assets a fetch pulls, so checkouts stay lean.

The `mit_manual_capture/` poses were picked by hand, one frame per clip.

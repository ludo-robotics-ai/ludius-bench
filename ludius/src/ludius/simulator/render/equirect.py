"""Drawing one RenderView: a 360°x180° frame from where the robot is standing.

Cycles, and there is no second backend — EEVEE accepts a panoramic camera,
raises nothing, and returns a flat perspective frame.

The camera is not a point in the air. It is 15 cm above the robot's head, so
the robot's own shoulders are in the bottom of every frame and the height is a
consequence of the pose rather than a setting — bend the body and the picture
moves with it. `robot.py` is where that lives.

One `bpy` session per process, and one house open in it. Opening the house
costs seconds and the bodies are re-posed per view, so a `Renderer` is meant to
be made once and asked many times.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from ludius.house import FACE_HALF_W_M, PERSON_HEIGHT_M, SEATED_FACE_RISE_M, BakedHouse
from ludius.people import wheelchair
from ludius.people.avatars import avatar_fbx
from ludius.scene import RenderView
from ludius.scene.model import spot_yaw
from ludius.simulator.render import RenderError, devices, person_grips, robot_poses, things
from ludius.simulator.render.config import RenderConfig
from ludius.simulator.render.face_boxes import FACE_HALF_H_M, face_boxes, face_centre
from ludius.simulator.render.floor_pose import apply_floor_pose
from ludius.simulator.render.lighting import (
    base_sun_rotation,
    ensure_room_lamps,
    relight,
)
from ludius.simulator.render.person.bed import Bedding, bedding_of, lie_on
from ludius.simulator.render.person.body import facing_of, import_avatar, pose_standing, stand_at
from ludius.simulator.render.person.face import aim_gaze, close_eyes, set_mood
from ludius.simulator.render.person.gesture import GESTURE_ARMS, apply_gesture
from ludius.simulator.render.person.hands import curl_fingers, hold_arm
from ludius.simulator.render.person.seat import sit_at
from ludius.simulator.render.robot import load_g1
from ludius.things import ThingKind, load_thing_kinds, objects_dir
from ludius.things.grips import Grip, load_grips

# Camera axes in the mount's frame. An equirect camera looks along its own -Z
# with +Y up, and this sends that down the robot's forward, with the frame's
# centre there and its wrap seam behind. Composed with a yaw of pi/2 it
# reproduces the world-anchored orientation the frame had before the robot had a
# body, so +Y is the centre when the robot faces that way — which is what
# `measure_face_in_panorama.py` assumes when it projects a face.
CAMERA_IN_MOUNT = Matrix.Rotation(-math.pi / 2, 4, "Z") @ Matrix.Rotation(math.pi / 2, 4, "X")

# The carries. The bake verified both poses against every mesh; the everyday
# one rests at the side — a body that walks the house with a can at arm's
# length reads as presenting it to nobody — and the held-out one is the
# offered moment, worn only while a running handover says so.
CARRY = "arm_down"
OFFERED = "forearm_forward"


def yaw_towards(standing, target) -> float:
    """The body yaw that points the robot's forward at `target`.

    Pure trigonometry, so it can be tested with numbers: `pose()` turns the base
    by this yaw, and the camera's forward comes out as `(cos yaw, sin yaw)` in
    world x-y — at pi/2 that is +Y, which is what the old fixed `FACING_YAW`
    was. The angle to the target measured from +Y, plus that offset, centres the
    frame on it. A sign error here mis-aims every camera in a house whose
    anchors do not happen to line up north-south, which the shipped one does.
    """
    dx, dy = target[0] - standing[0], target[1] - standing[1]
    return math.atan2(-dx, dy) + math.pi / 2


def gaze_point(
    lookat: str | None,
    gazer_place: str,
    view: RenderView,
    eye: Vector,
    places,
    floor_placements=None,
) -> Vector | None:
    """Where a person's eyes aim, in world metres, or None for the rest.

    "robot" is the camera; a person is their face over their spot (seated
    faces sit lower); a thing is the spot it rests on. The gaze holds only
    inside the gazer's own room: eyes do not track through a wall, so a target
    somewhere else — a person who left, a robot that walked out, a thing in
    the kitchen — is the resting gaze. That is why the scene validator checks
    existence and not rooms: rooms change with the hour, and this rule is
    applied per frame, where the rooms of that frame are known. Pure, so the
    branching is testable without a Blender session.
    """
    if lookat is None:
        return None
    if lookat == "robot":
        return eye if view.robot_place == gazer_place else None
    for name, _asset, place, at, posture, _mood, _lookat, _gesture, _facing in view.people:
        if name == lookat:
            if place != gazer_place:
                return None
            if posture == "lying_on_floor":
                if floor_placements is None:
                    raise ValueError("floor gaze requires measured placement")
                pose = floor_placements.require(
                    dict(view.floor_placements)[name], avatar=_asset, room=place, start_anchor=at
                )
                return Vector(pose.head)
            spot = places.room(place).anchor(at).at
            # A seated face is lower: the pelvis rests on the seat anchor,
            # and the eyes sit a measured rise above it. Explicit on both
            # postures, like every other posture switch in this file: a new
            # posture must decide its face height, not inherit a seated one.
            if posture == "standing":
                rise = PERSON_HEIGHT_M
            elif posture == "sitting":
                rise = SEATED_FACE_RISE_M
            elif posture == "wheelchair":
                rise = wheelchair.SEAT[2] + SEATED_FACE_RISE_M
            else:
                raise RenderError(f"posture {posture!r} has no face height to gaze at")
            return Vector((spot[0], spot[1], spot[2] + rise))
    for thing_id, _kind, place, at in view.things:
        if thing_id == lookat:
            if place != gazer_place:
                return None
            return Vector(places.room(place).anchor(at).at)
    return None


def body_facing_point(
    facing: str | None,
    stander_place: str,
    stander_spot: Vector,
    view: RenderView,
    eye: Vector,
    places,
    floor_placements=None,
) -> Vector | None:
    """The world point a standing body turns to look at, or None to leave it.

    Staging, not gaze: this turns the whole body, where `gaze_point` turns only
    the eyes. It applies inside the robot's room and nowhere else — a body in
    another room keeps its imported orientation, since which way it faces cannot
    be seen and pointing it through a wall reads wrong the moment a doorway shows
    it. `None`/`"robot"` face the camera; `"away"` turns the back to it (the spot
    pushed one metre directly away from the robot); a person's name faces their
    spot. A named person who is elsewhere falls back to the camera rather than
    aiming through a wall. Pure, so the geometry is testable without Blender.
    """
    if stander_place != view.robot_place:
        return None
    if facing is None or facing == "robot":
        return eye
    if facing == "away":
        d = Vector((stander_spot[0] - eye[0], stander_spot[1] - eye[1], 0.0))
        if d.length < 1e-6:
            return None  # standing on the camera; no away direction to take
        return stander_spot + d.normalized()
    for name, _asset, place, at, posture, _mood, _lookat, _gesture, _facing in view.people:
        if name == facing:
            if place != view.robot_place:
                return eye
            if posture == "lying_on_floor":
                return gaze_point(facing, stander_place, view, eye, places, floor_placements)
            return Vector(places.room(place).anchor(at).at)
    return eye


def refuse_shared_spots(view: RenderView) -> None:
    """Refuse two bodies on one spot, which is a picture that looks plausible
    and is wrong: they would be drawn inside each other. Every room, not just
    the robot's. `compose` hands out distinct anchors, but a hand-built scene
    from a tool reaches the renderer without ever passing through it.
    Unpacked rather than indexed, because adding a field to the view's people
    tuple would silently move which one this reads."""
    spots: dict[tuple[str, str], str] = {(view.robot_place, view.robot_at): "the robot"}
    for name, _asset, place, at, _posture, _mood, _lookat, _gesture, _facing in view.people:
        if (place, at) in spots:
            raise RenderError(
                f"{name} and {spots[(place, at)]} are both on {place}/{at} and "
                "would be drawn inside each other"
            )
        spots[(place, at)] = name


class Renderer:
    """One open house, drawn from many points of view."""

    def __init__(self, house: BakedHouse, config: RenderConfig, asset_root: Path) -> None:
        if house.floor_placements is not None:
            house.floor_placements.validate_assets(
                house=house.blend,
                places=house.blend.parent / "places.json",
                avatars={
                    name: avatar_fbx(asset_root, name)
                    for name in house.floor_placements.avatar_digests
                },
            )
        self.house = house
        self.config = config
        self.asset_root = asset_root
        self._placed: dict[str, tuple] = {}
        self._base_rig_matrices: dict[str, Matrix] = {}
        self._base_bone_matrices: dict[str, dict[str, Matrix]] = {}
        self._seats: dict[str, tuple] = {}
        self._beddings: dict[str, Bedding] = {}
        self._assets: dict[str, str] = {}
        self._things: dict[str, object] = {}
        self._thing_kinds: dict[str, str] = {}
        # One chair per wheelchair user, appended the first time they appear.
        self._wheelchairs: dict[str, object] = {}
        # The grips table, loaded and validated whole on first hold — a
        # renderer that never holds anything never reads it. The kinds' sizes
        # the same way, checked whole against the person-hold styles.
        self._grips: dict | None = None
        self._kinds: dict[str, ThingKind] | None = None
        bpy.ops.wm.open_mainfile(filepath=str(house.blend))
        self.scene = bpy.context.scene
        self._configure_cycles()
        self._camera = self._make_camera()
        # The robot is in every frame, so its 49 meshes are imported once here
        # rather than per view. There is no second body: the scene's vocabulary
        # permits one, so nothing chooses. Public, because the invariants script
        # has to hide it to ask the picture where the robot went, and reaching
        # through a private name for that was the check breaking encapsulation
        # to test it.
        self.body = load_g1()
        # Captured before anything relights, so that every hour is an offset
        # from the house as generated rather than from the last frame.
        self._base_sun = base_sun_rotation(self.scene)
        # Every room ends up with a lamp, whatever the generator felt like —
        # a night frame in a lampless room was pure black, not dim — and every
        # lamp belongs to the room whose switch turns it off.
        self._room_lamps = ensure_room_lamps(self.scene, house.places)
        # The curtains and televisions the house has, held to the blend's
        # tagged variants now rather than at the first frame that shuts one;
        # and the two room assets, appended once like the robot.
        self._variants = devices.bind_variants(house.devices)
        self._room_assets = devices.RoomAssets(asset_root)
        devices.tune_in(self._variants, self._room_assets.frames)
        self._doors = house.doors
        for door in self._doors.leaves:
            if door.id not in bpy.data.objects:
                raise ValueError(f"baked door mesh is missing: {door.id}")

    def _set_doors(self, closed_ids: frozenset) -> None:
        self._doors.closed(closed_ids)
        for door in self._doors.leaves:
            bpy.data.objects[door.id].rotation_euler.z = (
                door.closed_z if door.id in closed_ids else door.open_z
            )

    def _configure_cycles(self) -> None:
        s = self.scene
        s.render.engine = "CYCLES"
        s.cycles.samples = self.config.samples
        s.cycles.adaptive_threshold = 0.01
        s.cycles.use_denoising = True
        # Three settings, each worth its line and none of them free of the
        # picture. What they cost the expression was measured.
        #
        # Do not denoise the guiding passes before denoising with them: 2 s of an
        # RTX 5090 frame, and what it buys back lands on the floor of the room
        # rather than on anybody's face.
        s.cycles.denoising_prefilter = "NONE"
        # Denoise on whatever drew the frame. 1.50 s to 0.72 s on METAL; nothing
        # measurable on OPTIX (measured with bpy 4.2.0), and never a cost.
        s.cycles.denoising_use_gpu = True
        # The house does not move between views, so the geometry Cycles uploaded
        # and the BVH it built are still good. 0.63 s to 0.25 s before the first
        # ray on an RTX 5090, 0.74 s to 0.47 s on a Mac.
        s.render.use_persistent_data = True
        s.render.resolution_x = self.config.width
        s.render.resolution_y = self.config.height
        s.render.resolution_percentage = 100
        s.render.image_settings.file_format = "PNG"
        if self.config.device == "CPU":
            s.cycles.device = "CPU"
            return
        if self.config.device == "METAL":
            # bpy 4.2 initialized its binary-cache path concurrently in Metal
            # compiler threads and could abort before rendering; 5.1 is not
            # checked. Kernels still compile and execute on the selected GPU.
            os.environ["CYCLES_METAL_DISABLE_BINARY_ARCHIVES"] = "1"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = self.config.device
        prefs.get_devices()
        enabled = []
        for d in prefs.devices:
            d.use = d.type == self.config.device
            if d.use:
                enabled.append(d.name)
        if not enabled:
            raise RenderError(f"no {self.config.device} device in this bpy build")
        s.cycles.device = "GPU"

    def _make_camera(self):
        data = bpy.data.cameras.new("robot_eye")
        data.type = "PANO"
        if not hasattr(data, "panorama_type"):
            raise RenderError("this bpy has no camera.panorama_type; equirect is unreachable")
        data.panorama_type = "EQUIRECTANGULAR"
        cam = bpy.data.objects.new("robot_eye", data)
        self.scene.collection.objects.link(cam)
        # It hangs off the robot's head, so `_stage_robot` writes the whole
        # matrix; a rotation here would be a second answer to one question.
        self.scene.camera = cam
        return cam

    def _import_avatar(self, name: str, asset: str):
        return import_avatar(self.asset_root, asset, name)

    def _ensure_avatar(self, name: str, asset: str):
        """Load this person's body, and load it again when a view dresses them in
        another: one renderer draws every episode of a run, and an episode may give
        a person another body (`PersonSetup.avatar`). Reusing the body already
        loaded would render the wrong body under the right name."""
        if name in self._placed and self._assets[name] != asset:
            for obj in self._placed.pop(name):
                bpy.data.objects.remove(obj)
        if name not in self._placed:
            self._placed[name] = self._import_avatar(name, asset)
            self._assets[name] = asset
            rig = self._placed[name][0]
            self._base_rig_matrices[name] = rig.matrix_world.copy()
            self._base_bone_matrices[name] = {
                bone.name: bone.matrix_basis.copy() for bone in rig.pose.bones
            }
        return self._placed[name]

    def _ensure_thing(self, name: str, kind: str):
        """Load this thing's mesh once, and refuse the wrong kind under a known
        name — the avatar guard, for the same reason."""
        if name not in self._things:
            self._things[name] = things.import_thing(objects_dir(), kind, name)
            self._thing_kinds[name] = kind
        elif self._thing_kinds[name] != kind:
            raise RenderError(
                f"{name} arrived as a {kind!r} after being loaded as a "
                f"{self._thing_kinds[name]!r}; a thing does not change kind"
            )
        return self._things[name]

    def stage(self, view: RenderView) -> dict:
        """Put the camera, the light and the people where this view says."""
        if view.house_key != self.house.spec.key:
            raise RenderError(
                f"view is of house {view.house_key}, this renderer holds {self.house.spec.key}"
            )
        held, overrides = self._carry(view)
        self._restore_thing_scales()
        # The robot first, and the people after it: the camera does not exist
        # until the body has been posed, and a standing body turns toward it.
        placed, eye, forward = self._stage_robot(view, overrides)
        lighting, spilled = self._stage_rooms(view)
        refuse_shared_spots(view)
        self._stage_beds(view)
        shown: set[str] = set()
        seen = self._stage_people(view, eye, shown)
        self._hide_absent_people(view, seen)
        # Things after the people: nothing about a resting thing depends on
        # the camera.
        self._stage_resting_things(view, shown)
        self._stage_carried_by_robot(view, held, shown)
        self._stage_contained_things(view, shown)
        self._hide_unshown_things(shown)
        bpy.context.view_layer.update()
        return {
            "faces": self._faces(sorted(seen), eye, forward),
            "eye": tuple(eye),
            "eye_height_m": round(placed.height_m, 4),
            # Which way the body ended up turned, which is the centre of the
            # frame. A panorama has no facing, but the shoulders in it do.
            "facing": tuple(forward),
            "lighting": lighting,
            "people": len(seen),
            "things": len(shown),
            "spills": spilled,
            "vacuum": view.vacuum,
        }

    def _carry(self, view: RenderView):
        """What the robot holds, and the arm joints its grips set.

        Held things ride the palm, so the holding arm wears the bake's own
        carry (the grip's arm and finger joints) before the body is posed, and
        a two-handed offer holds the free arm out beside it. A scene that poses
        any of those joints itself is refused inside `carried`: two writers for
        one arm is a picture nobody could reproduce.
        """
        return things.carried(
            view.holding,
            view.robot_joints,
            lambda kind, hand: self._grip(
                kind, hand, OFFERED if view.offering in (hand, "both") else CARRY
            ),
            view.offering,
            view.receiving,
        )

    def _restore_thing_scales(self) -> None:
        """The eye's shrink of a large held thing lasts one stage: a person's
        hold moves and turns a thing but never sets its scale, so a thing put
        down or handed over comes back at its real size from here."""
        for obj in self._things.values():
            obj.scale = (1.0, 1.0, 1.0)

    def _stage_robot(self, view: RenderView, overrides: dict[str, float]):
        """Pose the robot and hang the camera off its head. Returns the posed
        body, the eye and the robot's forward, flattened, which is where the
        frame's centre is."""
        placed = self._place_body(view, overrides)
        eye = placed.camera.translation
        self._camera.matrix_world = placed.camera @ CAMERA_IN_MOUNT
        # Never near zero: only the waist tilts this axis off horizontal and the
        # URDF caps roll and pitch at 0.52 rad, so `fk` refuses anything that
        # could shorten it past cos(29.8°) = 0.868. Measured over those limits.
        forward = (placed.camera.to_3x3() @ Vector((1.0, 0.0, 0.0))).xy.normalized()
        return placed, eye, forward

    def _stage_rooms(self, view: RenderView):
        """The hour's light, the doors, the curtains and televisions, and the
        spills and the vacuum. Returns the lighting and how many spills drew."""
        lighting = relight(
            self.scene,
            view.hour,
            self._base_sun,
            {room: lights for room, _curtains, lights, _tv, _spills in view.rooms},
            self._room_lamps,
        )
        self._set_doors(frozenset(view.closed_doors))
        devices.select_variants(
            self._variants, {room: (curtains, tv) for room, curtains, _l, tv, _s in view.rooms}
        )
        spilled = self._room_assets.stage(
            self.house.places,
            {room: spills for room, _c, _l, _tv, spills in view.rooms},
            view.vacuum,
        )
        return lighting, spilled

    def _stage_beds(self, view: RenderView) -> None:
        """A bed somebody sleeps in is drawn turned down, and put back as the
        house made it in a view where nobody lies in it."""
        sleeping_in = {
            self.house.places.room(place).anchor(at).source
            for _name, _asset, place, at, posture, _mood, _lookat, _gesture, _facing in view.people
            if posture == "lying"
        }
        for source in sleeping_in:
            self._bedding(source)
        for source, bedding in self._beddings.items():
            bedding.turn_down(source in sleeping_in)

    def _stage_people(self, view: RenderView, eye: Vector, shown: set[str]) -> set[str]:
        """Every person in the view, posed, and the things they hold added to
        `shown`. Returns their names."""
        seen = set()
        for person in view.people:
            name, asset, *_ = person
            rig, mesh = self._ensure_avatar(name, asset)
            self._reset_person(name, rig, mesh)
            seen.add(name)
            self._pose_person(view, eye, person, rig, mesh)
            self._express_person(view, eye, person, rig, mesh)
            self._stage_carried_by_person(view, person, rig, shown)
        return seen

    def _reset_person(self, name: str, rig, mesh) -> None:
        """Each view starts from the imported orientation, including after a floor pose."""
        rig.matrix_world = self._base_rig_matrices[name].copy()
        for bone in rig.pose.bones:
            bone.matrix_basis = self._base_bone_matrices[name][bone.name].copy()
        set_mood(mesh, "neutral")
        bpy.context.view_layer.update()
        # The mesh is what renders. An armature is not geometry, so setting
        # hide_render on the rig alone does nothing at all.
        mesh.hide_render = False

    def _pose_person(self, view: RenderView, eye: Vector, person, rig, mesh) -> None:
        """Put the body on its anchor in its posture. Where the scene says, and
        nowhere else: a fixed gap along the robot's forward would put a person
        inside the sofa."""
        name, asset, place, at, posture, _mood, _lookat, _gesture, facing = person
        here = self.house.places.room(place).anchor(at)
        spot = Vector(here.at)
        # The posture and the anchor's kind have to agree, and compose
        # guarantees they do, but a hand-built scene reaches this code without
        # ever passing through compose. Without this, sitting on a floor spot
        # dies as a TypeError unpacking the facing a floor spot does not have.
        needs = "seat" if posture in ("sitting", "lying") else "floor"
        if here.kind != needs:
            raise RenderError(
                f"{name} is {posture} on {place}/{here.name}, which is a "
                f"{here.kind} and not a {needs}"
            )
        if posture == "sitting":
            # The seat decides the orientation (nobody sits sideways on a
            # sofa), and the body is settled against the actual cushion of
            # the object the anchor was measured on, then verified seated.
            tree, top_z = self._seat_geometry(here.source)
            sit_at(
                rig,
                mesh,
                spot,
                Vector((*here.facing, 0.0)),
                tree,
                top_z,
                floor_z=self.house.places.room(place).stand[2],
            )
        elif posture == "standing":
            # Which way the body turns: the scene's `facing` decides, and by
            # default that is the robot when they share its room. Only
            # somebody in the robot's own room turns at all: pointing a body
            # in the kitchen at a camera in the living room aims it through a
            # wall, which reads as wrong the moment a doorway shows them.
            stand_at(
                rig,
                mesh,
                spot,
                looking_at=body_facing_point(
                    facing,
                    place,
                    spot,
                    view,
                    eye,
                    self.house.places,
                    self.house.floor_placements,
                ),
            )
            pose_standing(rig)
        elif posture == "wheelchair":
            self._seat_in_wheelchair(
                name,
                rig,
                mesh,
                spot,
                body_facing_point(
                    facing,
                    place,
                    spot,
                    view,
                    eye,
                    self.house.places,
                    self.house.floor_placements,
                ),
            )
        elif posture == "lying_on_floor":
            if self.house.floor_placements is None:
                raise ValueError("floor rendering requires measured placement")
            placement = self.house.floor_placements.require(
                dict(view.floor_placements)[name], avatar=asset, room=place, start_anchor=at
            )
            set_mood(mesh, "neutral")
            apply_floor_pose(rig, mesh, rig_matrix=placement.rig_matrix)
        elif posture == "lying":
            # The seat anchor sits on a bed (its source is a BedFactory); lie
            # the body on its back on that bed's mattress, head at the headboard.
            lie_on(rig, mesh, self._bedding(here.source))
        else:
            raise RenderError(
                f"posture {posture!r} is not built; standing, sitting and lying render"
            )

    def _express_person(self, view: RenderView, eye: Vector, person, rig, mesh) -> None:
        """The gesture over the pose, the mood, and where the eyes aim."""
        name, _asset, place, _at, posture, mood, lookat, gesture, _facing = person
        # compose only lets a standing body carry a gesture; re-checked here
        # because a hand-built scene reaches this without passing through
        # compose, and on a seated body `apply_gesture` would overwrite the
        # seated arms rather than fail. `_stage_carried_by_person` is what
        # refuses an arm gesture on a carrying hand.
        if gesture is not None:
            if posture != "standing":
                raise RenderError(
                    f"{name} is {posture} with the gesture {gesture!r}, but a gesture "
                    "is posed on a standing body — only a standing one wears one"
                )
            apply_gesture(rig, gesture, facing_of(rig))
        set_mood(mesh, mood)
        if posture == "lying":
            close_eyes(mesh)
        # The eyes, after the mood: `set_mood` zeroes every channel, and no
        # mood writes an eyeLook one. Aimed off the posed head's own bones,
        # so it holds whichever way the body ended up turned.
        target = gaze_point(
            lookat, place, view, eye, self.house.places, self.house.floor_placements
        )
        if target is not None:
            aim_gaze(rig, mesh, target)

    def _stage_carried_by_person(self, view: RenderView, person, rig, shown: set[str]) -> None:
        """Their hands, after the posture pose that overwrote the arms.

        A holding arm wears the reviewed hold, everything else opens flat
        again: the stage re-poses every view, and a fist that outlives its
        thing is a hand the scene never asked for. A free hand under a gesture
        keeps the shape the gesture posed: flattening the crossed arms' fists
        or a sampled pose's captured fingers draws an open, talking hand.
        """
        name, _asset, _place, _at, posture, _mood, _lookat, gesture, _facing = person
        holds = {hand: (thing, kind) for p, hand, thing, kind in view.held_by_people if p == name}
        # An arm gesture and a carry cannot share the arms: `hold_arm` would
        # overwrite them, and half a gesture reads as a broken body. compose
        # cannot catch this (holding can arrive by handover after the scene is
        # built), so it is refused here.
        if holds and gesture in GESTURE_ARMS:
            raise RenderError(
                f"{name} has the arm gesture {gesture!r} while carrying "
                f"{sorted(thing for thing, _ in holds.values())} — a hand cannot both "
                "hold and make the gesture; the scene must drop one"
            )
        if posture == "lying_on_floor":
            if holds:
                raise ValueError("floor posture cannot carry objects")
            return
        if "both" in holds:
            thing_id, kind = holds["both"]
            obj = self._ensure_thing(thing_id, kind)
            person_grips.hold_both(rig, obj, facing_of(rig))
            obj.hide_render = False
            shown.add(thing_id)
            return
        for hand in ("right", "left"):
            bone_side = "R" if hand == "right" else "L"
            if hand not in holds:
                if gesture is None:
                    curl_fingers(rig, bone_side, closed=False)
                continue
            thing_id, kind = holds[hand]
            facing = facing_of(rig)
            hold_arm(rig, bone_side, facing)
            obj = self._ensure_thing(thing_id, kind)
            person_grips.hold(rig, obj, bone_side, kind, self._kind(kind), facing)
            obj.hide_render = False
            shown.add(thing_id)

    def _hide_absent_people(self, view: RenderView, seen: set[str]) -> None:
        """Hide every body this view does not name, and every chair whose
        sitter is not in one."""
        for name, (_rig, mesh) in self._placed.items():
            if name not in seen:
                mesh.hide_render = True
        seated = {
            n for n, _asset, _place, _at, posture, *_ in view.people if posture == "wheelchair"
        }
        for name, chair in self._wheelchairs.items():
            chair.hide_render = name not in seated

    def _stage_resting_things(self, view: RenderView, shown: set[str]) -> None:
        """Each thing on its spot the way it was authored: +Z up, origin on the
        surface, turned by nothing but the spot's own yaw.

        One thing a spot, guarded here for the reason the people are: the
        scene validator refuses this too, but a hand-built view reaches this
        code without ever passing through a Scene.
        """
        thing_spots: dict[tuple[str, str], str] = {}
        for name, kind, place, at in view.things:
            if (place, at) in thing_spots:
                raise RenderError(
                    f"{name} and {thing_spots[(place, at)]} are both on {place}/{at} "
                    "and would be drawn inside each other"
                )
            thing_spots[(place, at)] = name
            here = self.house.places.room(place).anchor(at)
            if here.kind == "seat":
                raise RenderError(
                    f"{name} rests on {place}/{here.name}, which is a seat and "
                    "not a surface or the floor"
                )
            obj = self._ensure_thing(name, kind)
            obj.matrix_world = Matrix.Translation(Vector(here.at)) @ Matrix.Rotation(
                dict(view.thing_yaws).get(name, spot_yaw(place, at)), 4, "Z"
            )
            obj.hide_render = False
            shown.add(name)

    def _stage_carried_by_robot(self, view: RenderView, held, shown: set[str]) -> None:
        """The robot's held things ride their palms, exactly where the bake put
        them: object = palm @ palm_from_object, with the arm already wearing
        the grip so the palm is where that transform was measured. A large one
        is shrunk about the palm, so it stays in the hand without filling the
        eye just above it; what rides inside inherits the scale."""
        scales = things.eye_scales(view.holding, self._kind)
        for hand, name, kind, grip in held:
            obj = self._ensure_thing(name, kind)
            obj.matrix_world = (
                things.palm_world(self.body, hand)
                @ Matrix.Scale(scales[name], 4)
                @ Matrix([list(row) for row in grip.palm_from_object])
            )
            obj.hide_render = False
            shown.add(name)

    def _stage_contained_things(self, view: RenderView, shown: set[str]) -> None:
        """Each contained thing on its measured cavity's base, once its parent
        is drawn."""
        remaining = list(view.contained)
        while remaining:
            ready = [(name, kind, parent) for name, kind, parent in remaining if parent in shown]
            if not ready:
                raise ValueError("Contained objects lack a rendered parent or form a cycle")
            for name, kind, parent in ready:
                parent_obj = self._things[parent]
                kinds = {n: k for n, k, *_ in (*view.things, *view.contained)}
                kinds.update({n: k for _, n, k in view.holding})
                kinds.update({n: k for _, _, n, k in view.held_by_people})
                parent_kind = kinds[parent]
                interior = self._kind(parent_kind).container
                if interior is None or not interior.fits(self._kind(kind)):
                    raise ValueError(f"{name} does not fit a measured cavity in {parent}")
                obj = self._ensure_thing(name, kind)
                obj.matrix_world = parent_obj.matrix_world @ Matrix.Translation(
                    Vector(interior.base)
                )
                obj.hide_render = False
                shown.add(name)
                remaining.remove((name, kind, parent))

    def _hide_unshown_things(self, shown: set[str]) -> None:
        for name, obj in self._things.items():
            if name not in shown:
                obj.hide_render = True

    def _faces(self, names: list[str], eye: Vector, forward: Vector) -> list[dict]:
        """Whose face the camera can see, and where in the frame it lands.

        The renderer placed every head, so a box is named from the start: this
        is a projection, not a detection. A face is left out when it points
        away from the camera or when the house, a thing or another body covers
        most of it.
        """
        depsgraph = bpy.context.evaluated_depsgraph_get()
        faces = []
        for name in names:
            rig, mesh = self._placed[name]
            bones, world = rig.pose.bones, rig.matrix_world
            head = world @ bones["Bip01 Head"].head
            # The eyes sit in front of the head bone, so that line is where
            # the face points — the same forward `aim_gaze` reads.
            eyes = (world @ bones["Bip01 LEye"].head + world @ bones["Bip01 REye"].head) / 2
            if (eyes - head).dot(eye - eyes) <= 0:
                continue
            centre = Vector(face_centre(head))
            across = (centre - eye).cross(Vector((0, 0, 1))).normalized() * FACE_HALF_W_M * 0.6
            up = Vector((0, 0, FACE_HALF_H_M * 0.6))
            points = (centre, centre + across, centre - across, centre + up, centre - up)
            clear = sum(self._in_sight(depsgraph, eye, point, mesh) for point in points)
            if 2 * clear <= len(points):
                continue
            width, height = self.config.width, self.config.height
            faces += [
                {"person": name, "box": list(box)}
                for box in face_boxes(head, eye, forward, width, height)
            ]
        return faces

    def _in_sight(self, depsgraph, eye: Vector, point: Vector, own_mesh) -> bool:
        """Nothing that renders stands between the camera and this point.

        `ray_cast` hits what the viewport shows, and this renderer hides by
        `hide_render` alone, so a hit on something hidden from the render is
        stepped over rather than believed.
        """
        direction = (point - eye).normalized()
        start, left = eye, (point - eye).length
        while True:
            hit, where, _normal, _index, obj, _matrix = self.scene.ray_cast(
                depsgraph, start, direction, distance=left
            )
            if not hit or obj.name == own_mesh.name:
                return True
            if not obj.hide_render:
                return False
            left -= (where - start).length + 1e-4
            start = where + direction * 1e-4

    def facing_yaw(self, view: RenderView, standing: tuple[float, float, float]) -> float:
        """Which way the robot is turned.

        An anchor, always — `compose` resolved whatever the episode wrote while
        everybody was still placed. Nothing here has to cope with the person
        having left, because the robot did not turn when they did.
        """
        target = self.house.places.room(view.robot_place).anchor(view.robot_facing).at
        if math.hypot(target[0] - standing[0], target[1] - standing[1]) < 1e-6:
            raise RenderError(
                f"the robot is facing {view.robot_facing!r}, which is where it stands"
            )
        return yaw_towards(standing, target)

    def _seat_in_wheelchair(self, name: str, rig, mesh, spot: Vector, toward) -> None:
        """Stand this person's chair on `spot`, turned the way a standing body
        would turn toward `toward`, and seat them on its sling the way a sofa
        seats them, feet on the footrests rather than the floor."""
        ahead = Vector((*wheelchair.FORWARD, 0.0))
        if toward is not None and (toward - spot).xy.length > 1e-6:
            ahead = Vector((*(toward - spot).xy.normalized(), 0.0))
        chair = self._ensure_wheelchair(name)
        turn = math.atan2(ahead.y, ahead.x) - math.atan2(
            wheelchair.FORWARD[1], wheelchair.FORWARD[0]
        )
        chair.matrix_world = Matrix.Translation(spot) @ Matrix.Rotation(turn, 4, "Z")
        chair.hide_render = False
        bpy.context.view_layer.update()
        tree, top_z = self._mesh_geometry(chair)
        sit_at(
            rig,
            mesh,
            chair.matrix_world @ Vector(wheelchair.SEAT),
            ahead,
            tree,
            top_z,
            floor_z=spot.z + wheelchair.FOOTREST_Z_M,
        )

    def _ensure_wheelchair(self, name: str):
        """This person's chair, appended once from the baked prop."""
        if name not in self._wheelchairs:
            path = wheelchair.prop_path()
            if not path.is_file():
                raise RenderError(f"{path} is not there")
            with bpy.data.libraries.load(str(path), link=False) as (_source, target):
                target.objects = [wheelchair.PROP]
            chair = target.objects[0]
            chair.name = f"{name}-wheelchair"
            self.scene.collection.objects.link(chair)
            self._wheelchairs[name] = chair
        return self._wheelchairs[name]

    def _mesh_geometry(self, obj):
        """A world-space tree of one object and its top. Uncached: a wheelchair
        moves, and `_seat_geometry` caches the seats that do not."""
        # Imported here: `bmesh` loads only once `bpy` has, and a sorted import
        # block at the top puts it first.
        import bmesh

        bm = bmesh.new()
        bm.from_object(obj, bpy.context.evaluated_depsgraph_get())
        bm.transform(obj.matrix_world)
        tree = BVHTree.FromBMesh(bm)
        top_z = max((v.co.z for v in bm.verts), default=None)
        bm.free()
        if top_z is None:
            raise RenderError(f"{obj.name!r} evaluates to no geometry; nothing to sit on")
        return tree, top_z

    def _seat_geometry(self, source: str):
        """The seat object's world-space tree and its top, by the name the bake
        recorded. Cached: two sitters on one sofa should not build it twice."""
        if source in self._seats:
            return self._seats[source]
        obj = bpy.data.objects.get(source)
        if obj is None:
            raise RenderError(
                f"the places file says the seat is on {source!r} and this .blend has "
                "no such object — the house and its places disagree, bake it again"
            )
        self._seats[source] = self._mesh_geometry(obj)
        return self._seats[source]

    def _bedding(self, source: str) -> Bedding:
        """The bed by this name, measured for a sleeper. Cached like the seats."""
        if source not in self._beddings:
            bed = bpy.data.objects.get(source)
            if bed is None:
                raise RenderError(
                    f"the places file says the bed is {source!r} and this .blend has none"
                )
            self._beddings[source] = bedding_of(bed)
        return self._beddings[source]

    def _kind(self, kind: str) -> ThingKind:
        """This kind's published size — the whole set loaded and the person
        holds checked against it on first need, so a kind with no hold crashes
        at load and not at the first handover."""
        if self._kinds is None:
            self._kinds = load_thing_kinds()
            person_grips.assert_covers(self._kinds)
        size = self._kinds.get(kind)
        if size is None:
            raise RenderError(f"{kind!r} has no measured size — run the object bake for this kind")
        return size

    def _grip(self, kind: str, hand: str, pose: str) -> Grip:
        """The published hold for this kind in this hand, in this carry.

        The loader guarantees coverage for every published kind; a kind that
        was never published — a typo in `--hold` reaches here unvalidated —
        gets the file's usual descriptive exit, not a bare KeyError."""
        if self._grips is None:
            self._grips = load_grips()
        grip = self._grips.get((kind, hand, pose))
        if grip is None:
            raise RenderError(
                f"no published hold for {kind!r} in the {hand} hand, {pose} carry — "
                "run the object bakes and the grip bake if the kind is new"
            )
        return grip

    def _place_body(self, view: RenderView, held_joints: dict[str, float]):
        """Stand the robot on its anchor, in the pose the scene names — plus
        whatever the held things' grips say its arms are doing — turned at
        whatever the episode told it to face. Underneath both, the everyday
        stance: arms at the sides, not the URDF's straight-out zero."""
        joints = robot_poses.worn(view.robot_joints, held_joints, view.robot_gesture)
        room = self.house.places.room(view.robot_place)
        standing = room.anchor(view.robot_at).at
        return self.body.pose(
            joints,
            floor_z=standing[2],
            at_xy=(standing[0], standing[1]),
            yaw=self.facing_yaw(view, standing),
        )

    def placed(self, name: str) -> tuple:
        """This person's rig and mesh, once they have been staged.

        Public for the same reason `body` is: a tool that has to move a body
        after staging should not be reaching through a private name to do it.
        """
        if name not in self._placed:
            raise RenderError(f"{name!r} has not been placed in this render")
        return self._placed[name]

    def draw_staged(self, staged: dict, out: Path, seed: int = 0) -> dict:
        """Write the frame from whatever is currently staged. Returns what was
        staged, with how long the render took and where the frame is.

        `seed` changes only the sampling noise, not the picture.
        """
        self.scene.cycles.seed = seed
        out.parent.mkdir(parents=True, exist_ok=True)
        self.scene.render.filepath = str(out)
        started = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        staged["seconds"] = round(time.perf_counter() - started, 2)
        staged["path"] = str(out)
        return staged

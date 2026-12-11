"""A character's profile in one episode leaves out what the robot must remember."""

from types import SimpleNamespace

from ludius.capabilities.api import episode_profiles
from ludius.episodes.model import FactItem, PreferenceItem

PROFILES = {
    "aria": {
        "identity": "Aria is a 29-year-old AI researcher.",
        "preferences": [
            {"id": "bedtime-wine", "text": "Likes one glass of white wine before bed."},
            {"id": "caffeine", "text": "Drinks only decaf coffee."},
        ],
    },
    "theo": {
        "identity": "Theo is a doctor.",
        "preferences": [{"id": "bedtime-wine", "text": "Prefers red wine."}],
    },
}


def test_a_preference_the_episode_tests_is_not_the_characters_to_say():
    # Theo's preference with the same id stays: the episode tests Aria's. A fact
    # sharing a preference's id tests no preference, so caffeine stays too.
    episode = SimpleNamespace(
        requires=(
            PreferenceItem(kind="preference", person="aria", id="bedtime-wine"),
            FactItem(kind="fact", person="aria", id="caffeine"),
        )
    )
    profiles, remembered = episode_profiles(PROFILES, episode)
    assert [p["id"] for p in profiles["aria"]["preferences"]] == ["caffeine"]
    assert profiles["aria"]["identity"] == PROFILES["aria"]["identity"]
    assert profiles["theo"] == PROFILES["theo"]
    # Kept whole, apart from the profile, for the check that sees it.
    assert remembered == {"aria": [PROFILES["aria"]["preferences"][0]], "theo": []}
    assert [p["id"] for p in PROFILES["aria"]["preferences"]] == ["bedtime-wine", "caffeine"]

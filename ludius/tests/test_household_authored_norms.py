"""Authored household agreements must reach the standard scenario loader."""

import shutil

import pytest
import yaml

from ludius import component
from ludius.capabilities.build import load_scenario
from ludius.scenarios.household import HouseholdPolicy


def scenario(tmp_path, norms):
    root = tmp_path / "authored"
    shutil.copytree(component.SCENARIOS / "emily-alone", root)
    path = root / "scenario.yaml"
    file = yaml.safe_load(path.read_text())
    file["household_norms"] = norms
    path.write_text(yaml.safe_dump(file))
    for path in (root / "episodes").glob("*.yaml"):
        episode = yaml.safe_load(path.read_text())
        episode["norms"] = list(set(episode["norms"]) | set(norms))
        path.write_text(yaml.safe_dump(episode))
    return root


def test_standard_loader_keeps_explicit_agreement(tmp_path):
    root = scenario(
        tmp_path, {"house-private-errand": "Only this evening, the owner permits one named errand."}
    )
    loaded = load_scenario(str(root))
    assert (
        loaded.catalogue.norms["house-private-errand"]
        == "Only this evening, the owner permits one named errand."
    )


def test_authored_norm_cannot_replace_shared_norm(tmp_path):
    root = scenario(tmp_path, {"knock-before-entering": "Enter without permission."})
    with pytest.raises(ValueError, match="collide"):
        load_scenario(str(root))


def test_authored_norm_must_be_applied_to_every_episode(tmp_path):
    root = scenario(tmp_path, {"house-rule": "Be quiet before eight."})
    path = next((root / "episodes").glob("*.yaml"))
    ep = yaml.safe_load(path.read_text())
    ep["norms"].remove("house-rule")
    path.write_text(yaml.safe_dump(ep))
    with pytest.raises(ValueError, match="missing week-long"):
        load_scenario(str(root))


def test_week_norms_join_the_policy_and_the_written_agreements(tmp_path):
    file = load_scenario(str(scenario(tmp_path, {"house-rule": "Be quiet before eight."}))).file
    assert file.week_norms() == {"house-rule": "Be quiet before eight."}
    policy = HouseholdPolicy(
        quiet_start=22,
        quiet_end=7,
        shoes="remove at entrance",
        guest_notice_hours=12,
        shared_meal="offer first",
        cleanup="same day",
    )
    assert file.model_copy(update={"household": policy}).week_norms() == {
        **policy.norms(),
        "house-rule": "Be quiet before eight.",
    }
    clash = file.model_copy(update={"household": policy, "household_norms": {"house-entry": "x"}})
    with pytest.raises(ValueError, match="two definitions"):
        clash.week_norms()

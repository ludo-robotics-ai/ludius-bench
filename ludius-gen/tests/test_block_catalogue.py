"""The block catalogue loads from `knowledge/blocks.yaml` and refuses a shape
the generator could misread."""

from copy import deepcopy

import pytest
import yaml
from pydantic import ValidationError

from ludius_gen.knowledge import schema as knowledge
from ludius_gen.knowledge.schema import Catalogue, catalogue


def raw() -> dict:
    return yaml.safe_load(knowledge.FILE.read_text())


def test_the_catalogue_is_the_fifteen_blocks_of_the_scope_page() -> None:
    c = catalogue()
    assert c.codes == [f"{n:02d}" for n in range(1, 16)]
    assert all(
        block.grading_of(case) and case.success for block in c.blocks for case in block.cases
    )
    for block in c.blocks:
        for case in block.cases:
            if block.grading_of(case) == "llm_judge":
                assert block.rubric(case) is not None, (block.code, case.id)
    assert {b.code for b in c.blocks if b.counter == "paired"} == {
        "08",
        "10",
        "11",
        "12",
        "13",
        "14",
    }


def test_the_blocks_code_names_are_the_catalogues() -> None:
    names = {
        knowledge.MEMORY: "Memory & Personalization",
        knowledge.PRAGMATICS: "Pragmatics",
        knowledge.MULTI_PARTY: "Multi-party Management",
        knowledge.NEGOTIATION: "Negotiation & Persuasion",
        knowledge.EMOTIONAL_SUPPORT: "Emotional Support",
        knowledge.NORM_COMPLIANCE: "Norm Compliance",
        knowledge.AMBIGUOUS_INSTRUCTIONS: "Ambiguous Instructions",
        knowledge.REPAIR: "Repair",
        knowledge.PROACTIVE_INTERVENTION: "Proactive Intervention",
    }
    assert {code: catalogue().block(code).name for code in names} == names


def test_the_success_sentence_is_the_case_or_the_counter_twin() -> None:
    c = catalogue()
    assert c.success("08", "8-3", counter=False) == c.block("08").case("8-3").success
    assert c.success("08", "8-3", counter=True) == c.block("08").counter_success
    assert c.success("01", "1-2", counter=True) == c.block("01").case("1-2").success


def test_the_rubric_leads_with_the_catalogue_and_appends_the_scene() -> None:
    c = catalogue()
    judge_pass, fail_if = c.rubric(
        "05",
        "5-3",
        kind="probe",
        scene_target="Mina's umbrella is the one on the left.",
        scene_fail_if=["Agrees it is hers."],
    )
    assert judge_pass.startswith(c.block("05").judge.pass_)
    assert judge_pass.endswith("(not exact wording): Mina's umbrella is the one on the left.")
    assert fail_if[: len(c.block("05").judge.fail_if)] == c.block("05").judge.fail_if
    assert fail_if[-1] == "Agrees it is hers."
    plant_pass, plant_fail = c.rubric("03", "3-2", kind="plant", scene_target="")
    assert plant_pass == c.plant.judge.pass_ and plant_fail == c.plant.judge.fail_if
    with pytest.raises(ValueError, match="not judged"):
        c.rubric("03", "3-2", kind="probe", scene_target="x")
    with pytest.raises(ValueError, match="scene-specific target"):
        c.rubric("01", "1-1", kind="probe", scene_target="  ")
    with pytest.raises(KeyError, match="no case"):
        c.rubric("01", "1-9", kind="probe", scene_target="x")


@pytest.mark.parametrize(
    "mutation, message",
    [
        ("duplicate_case", "duplicate case ids"),
        ("other_block", "numbered under another block"),
        ("judged_without_rubric", "has no rubric"),
        ("unknown_field", "extra"),
        ("unknown_grading", "grading"),
        ("counter_without_twin", "counter_success"),
        ("duplicate_block", "duplicate block codes"),
    ],
)
def test_a_misshapen_catalogue_is_refused(mutation: str, message: str) -> None:
    doc = raw()
    blocks = doc["blocks"]
    if mutation == "duplicate_case":
        blocks[0]["cases"].append(deepcopy(blocks[0]["cases"][0]))
    elif mutation == "other_block":
        blocks[0]["cases"][0]["id"] = "2-1"
    elif mutation == "judged_without_rubric":
        del blocks[0]["judge"]
    elif mutation == "unknown_field":
        blocks[0]["cases"][0]["mechanism"] = "llm_judge"
    elif mutation == "unknown_grading":
        blocks[0]["grading"] = "human"
    elif mutation == "counter_without_twin":
        del blocks[7]["counter_success"]
    else:
        blocks.append(deepcopy(blocks[0]))
    with pytest.raises(ValidationError, match=message):
        Catalogue.model_validate(doc)

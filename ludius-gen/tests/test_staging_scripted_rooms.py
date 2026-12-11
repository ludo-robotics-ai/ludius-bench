"""A handover recipient may step into the room by their own scripted move."""

from ludius_gen.week.staging import scripted_rooms


def test_a_recipient_who_steps_out_counts_as_in_the_handover_room():
    jonas = {
        "reactions": [
            {
                "id": "after-knock",
                "on": {"kind": "robot_knock_finished", "room_id": "bedroom-2"},
                "response": {
                    "mode": "fixed",
                    "actions": [
                        {"kind": "open_door", "room_id": "bedroom-2"},
                        {"kind": "move", "to": "living-room"},
                    ],
                },
            }
        ]
    }
    assert scripted_rooms({"jonas": jonas}, "jonas") == {"living-room"}
    assert scripted_rooms({"jonas": jonas}, "noemie") == set()

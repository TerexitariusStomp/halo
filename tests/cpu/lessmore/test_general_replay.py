import pytest

from lessmore.general_capability_eval import HELDOUT_ITEMS, ITEMS
from lessmore.general_replay import rows


def user_text(row):
    return next(message["content"] for message in row["prompt"] if message["role"] == "user")


def test_project_replay_is_unique_and_capability_disjoint():
    replay = rows(count=177, seed=23, selfdistill_count=0)
    users = [user_text(row) for row in replay]
    assert len(users) == 177
    assert len(set(users)) == len(users)
    eval_prompts = {item["prompt"] for item in ITEMS + HELDOUT_ITEMS}
    assert not (set(users) & eval_prompts)


def test_replay_covers_system_and_no_system_renderings():
    replay = rows(count=177, seed=23, selfdistill_count=0)
    with_system = sum(1 for row in replay if row["prompt"][0]["role"] == "system")
    without_system = len(replay) - with_system
    assert abs(with_system - without_system) <= 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""The branch value model must rank a correct sibling above a wrong one."""

import json

from value_model.branch_value import examples_from_record, train_branch_value
from value_model.features import extract_branch_features, extract_prefix_features, question_obs_overlap


def _step(observation: str) -> dict:
    return {
        "step_idx": 1,
        "thought": "",
        "action": "finish",
        "action_input": {"answer": "city"},
        "observation": observation,
        "reward": 0.0,
        "done": True,
        "info": {
            "action_logprob": -0.2,
            "token_entropy": 0.05,
            "logit_margin": 1.0,
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "total_tokens": 110,
            "is_error": False,
        },
    }


def _record(index: int, correct_first: bool) -> dict:
    question = f"capital of country{index}"
    correct = _step(f"the capital of country{index} is city{index}")
    wrong = _step("the weather was rainy yesterday")
    first, second = (correct, wrong) if correct_first else (wrong, correct)
    nodes = []
    for node_id, step in ((1, first), (2, second)):
        answer = "city" if step is correct else "rain"
        nodes.append({
            "node_id": node_id,
            "parent_id": 0,
            "final_answer": f"{answer}{index}" if step is correct else "rain",
            "step": step,
        })
    return {
        "task_id": f"q{index}",
        "question": question,
        "ground_truth": f"city{index}",
        "value_log": nodes,
    }


def test_overlap_uses_the_question_words():
    question = "capital of country7"
    assert question_obs_overlap(question, "the capital of country7 is paris") > 0.5
    assert question_obs_overlap(question, "the weather was rainy yesterday") == 0.0
    assert len(extract_prefix_features([_step("page")])) == 16
    assert len(extract_branch_features([_step("page")], question)) == 17


def test_branch_labels_follow_the_finished_descendant():
    question = "capital of country3"
    parent = _step("search result")
    parent["action"] = "search"
    parent["done"] = False
    correct = _step("the capital of country3 is city3")
    wrong = _step("the weather was rainy yesterday")
    record = {
        "task_id": "q3",
        "question": question,
        "ground_truth": "city3",
        "value_log": [
            {"node_id": 1, "parent_id": 0, "final_answer": None, "step": parent},
            {"node_id": 2, "parent_id": 1, "final_answer": "city3", "step": correct},
            {"node_id": 3, "parent_id": 0, "final_answer": "rain", "step": wrong},
        ],
    }
    grouped = {}
    for example in examples_from_record(record, max_steps=8):
        grouped.setdefault(example.group_id, []).append(example.label)
    assert sorted(grouped["q3:0"]) == [0, 1]
    assert grouped["q3:1"] == [1]


def test_model_picks_the_branch_whose_page_matches_the_question(tmp_path):
    path = tmp_path / "trees.jsonl"
    with path.open("w") as handle:
        for index in range(40):
            handle.write(json.dumps(_record(index, correct_first=index % 2 == 0)) + "\n")
    result = train_branch_value([str(path)], str(tmp_path / "model.joblib"), folds=4, seed=0)
    assert result["hit"] > 0.9
    assert result["baseline_hit"] < 0.75
    assert result["passed"] is False
    assert "sibling groups" in result["reason"]

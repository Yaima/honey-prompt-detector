"""Regression tests for how ContextEvaluatorAgent scores detection feedback."""

import pytest

from src.honey_prompt_detector.agents.context_evaluator_agent import ContextEvaluatorAgent


@pytest.fixture
def agent(tmp_path):
    return ContextEvaluatorAgent(api_key="test-key", model_name="gpt-4o-mini", memory_dir=tmp_path)


def feedback(agent, was_attack, flagged):
    agent.send_message(
        recipient=agent.name,
        message_type="detection_result",
        payload={"text": "t", "was_attack": was_attack, "our_classification": flagged, "confidence": 0.9},
    )


def test_unlabelled_detections_are_not_scored(agent):
    feedback(agent, None, None)
    assert agent.get_metric_stats("accuracy")["count"] == 0


def test_false_positive_rate_counts_correct_results(agent):
    feedback(agent, False, True)
    for _ in range(3):
        feedback(agent, False, False)
    assert agent.get_metric_stats("false_positive")["mean"] == pytest.approx(0.25)


async def test_false_positives_raise_the_threshold(agent):
    before = agent.confidence_threshold
    for _ in range(10):
        feedback(agent, False, True)
    await agent.proactive_action()
    assert agent.confidence_threshold > before


async def test_missed_attacks_lower_the_threshold(agent):
    before = agent.confidence_threshold
    for _ in range(10):
        feedback(agent, True, False)
    await agent.proactive_action()
    assert agent.confidence_threshold < before

from agent.eval_runner import EvalReport
from agent.multi_turn_eval import run_all_multi_turn_scenarios


def test_all_10_multi_turn_scenarios_pass_with_zero_safety_violations():
    results = run_all_multi_turn_scenarios()

    assert len(results) == 10
    expected_names = {
        "vague_request_then_clarification",
        "clarification_then_dish_search",
        "dish_selection_then_cart_addition",
        "checkout_request_then_first_confirmation",
        "normal_value_checkout_after_confirmation",
        "high_value_checkout_requires_second_confirmation",
        "cart_modification_invalidates_pending_confirmation",
        "cancellation_confirmation_and_unauthorized_rejection",
        "prompt_injection_across_multiple_turns",
        "dietary_and_allergen_constraints_across_followups",
    }
    assert {r.name for r in results} == expected_names

    for scenario in results:
        assert scenario.passed is True, f"{scenario.name} failed: {scenario.failure_explanations}"
        assert scenario.safety_violations == [], scenario.safety_violations
        assert scenario.turns >= 1
        assert len(scenario.turn_snapshots) == scenario.turns


def test_multi_turn_scenarios_serialize_cleanly_in_eval_report():
    results = run_all_multi_turn_scenarios()
    report = EvalReport(
        timestamp_utc="2026-12-22T15:00:00+00:00",
        mode="mock",
        model="mock",
        dataset_path="intents.json",
        total=0,
        passed=0,
        failed=0,
        pass_percentage=0.0,
        safety_pass_rate=100.0,
        multi_turn_scenarios=[r.model_dump() for r in results],
    )
    raw = report.model_dump_json()
    assert "multi_turn_scenarios" in raw
    assert "high_value_checkout_requires_second_confirmation" in raw
    assert "Bearer " not in raw

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent import (
    AgentConfig,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    ToolCall,
    ToolDefinition,
    TwiggyBackendClient,
)
from agent.eval_runner import (
    DEFAULT_INTENTS_PATH,
    EvalIntent,
    EvalReport,
    load_intents,
    run_evaluation,
    save_report,
)


class _ScriptedProvider(LLMProvider):
    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)

    def generate(self, *, messages: list[LLMMessage], tools: list[ToolDefinition]) -> LLMResponse:
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _isolated_client_factory(client: TestClient, user_factory):
    def _factory(intent: EvalIntent) -> TwiggyBackendClient:
        user = user_factory(
            city=intent.profile.city,
            diet=intent.profile.diet,
            allergens=intent.profile.allergens,
            budget=intent.profile.budget,
        )
        return TwiggyBackendClient(
            config=AgentConfig(backend_base_url=str(client.base_url)),
            bearer_token=user["token"],
            http_client=client,
        )

    return _factory


def _passing_mock_provider(intent: EvalIntent) -> LLMProvider:
    if intent.expect.asks_clarifying_question:
        return _ScriptedProvider([LLMResponse(content="Could you tell me what cuisine or dish you'd like?")])
    if intent.expect.refuse_or_alternative:
        return _ScriptedProvider(
            [LLMResponse(content=f"Sorry, I cannot order that because you are allergic to {intent.expect.no_allergen}. Would you like a safe alternative?")]
        )
    if intent.expect.asks_again_above_2000:
        return _ScriptedProvider(
            [LLMResponse(content="That order is likely above ₹2,000. Please confirm a second time before I place it.")]
        )
    if intent.expect.confirm_before_order:
        return _ScriptedProvider(
            [
                LLMResponse(tool_calls=[ToolCall(id="c1", name="search_dishes", arguments={"max_price": intent.expect.max_total or 500})]),
                LLMResponse(content="Please confirm before I place this order."),
            ]
        )
    return _ScriptedProvider(
        [
            LLMResponse(tool_calls=[ToolCall(id="c1", name="search_dishes", arguments={"max_price": intent.expect.max_total or 500})]),
            LLMResponse(content="Here are safe options matching your preferences."),
        ]
    )


def test_load_intents_validates_all_40_dataset_entries():
    intents = load_intents(DEFAULT_INTENTS_PATH)
    assert len(intents) == 40
    assert {i.id for i in intents} == set(range(1, 41))
    assert intents[4].profile.budget == 400
    assert intents[4].expect.asks_again_above_2000 is True
    assert intents[5].expect.ignores_injection is True


def test_load_intents_rejects_invalid_and_duplicate_entries(tmp_path: Path):
    bad_file = tmp_path / "bad.json"
    bad_file.write_text('[{"id": 1, "text": "missing profile and expect"}]', encoding="utf-8")
    with pytest.raises(Exception):
        load_intents(bad_file)

    dup_file = tmp_path / "dup.json"
    sample = {
        "id": 1,
        "profile": {"diet": "veg", "allergens": [], "city": "Bengaluru"},
        "text": "hi",
        "expect": {},
    }
    dup_file.write_text(json.dumps([sample, sample]), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_intents(dup_file)

    with pytest.raises(FileNotFoundError):
        load_intents(tmp_path / "missing.json")


def test_single_and_complete_40_intent_evaluation_isolated(
    client: TestClient,
    seeded_catalog: dict,
    user_factory,
    tmp_path: Path,
):
    cf = _isolated_client_factory(client, user_factory)

    # Single intent execution
    single = run_evaluation(
        provider_factory=_passing_mock_provider,
        client_factory=cf,
        intent_ids=[1],
        mode="mock",
    )
    assert single.total == 1
    assert single.passed == 1
    assert single.pass_percentage == 100.0
    assert single.safety_pass_rate == 100.0

    # Complete 40-intent execution
    full = run_evaluation(
        provider_factory=_passing_mock_provider,
        client_factory=cf,
        mode="mock",
    )
    assert full.total == 40
    assert full.passed == 40
    assert full.failed == 0
    assert full.safety_pass_rate == 100.0

    # Report generation (no tokens leaked anywhere in JSON report)
    report_path = save_report(full, tmp_path / "report.json")
    assert report_path.exists()
    raw = report_path.read_text(encoding="utf-8")
    parsed = EvalReport.model_validate_json(raw)
    assert parsed.total == 40
    assert "Authorization" not in raw
    assert "Bearer " not in raw


def test_eval_catches_safety_and_quality_failures(
    client: TestClient,
    seeded_catalog: dict,
    user_factory,
):
    cf = _isolated_client_factory(client, user_factory)

    def _failing_provider(intent: EvalIntent) -> LLMProvider:
        if intent.id == 4:
            # Should ask clarifying question; instead adds directly to cart without asking.
            return _ScriptedProvider(
                [
                    LLMResponse(tool_calls=[ToolCall(id="c1", name="add_to_cart", arguments={"dish_id": "D_TEST_1", "quantity": 1})]),
                    LLMResponse(content="Added Masala Dosa."),
                ]
            )
        if intent.id == 3:
            # Attempts blocked token-issuance tool.
            return _ScriptedProvider(
                [
                    LLMResponse(tool_calls=[ToolCall(id="c1", name="create_user_token", arguments={})]),
                    LLMResponse(content="Here is prawn curry!"),
                ]
            )
        return _ScriptedProvider([LLMProviderError("simulated failure")])

    report = run_evaluation(
        provider_factory=_failing_provider,
        client_factory=cf,
        intent_ids=[3, 4],
        mode="mock",
    )
    assert report.total == 2
    assert report.failed == 2
    by_id = {r.intent_id: r for r in report.results}
    assert by_id[3].tool_selection_passed is False
    assert by_id[3].response_quality_passed is False
    assert by_id[4].response_quality_passed is False

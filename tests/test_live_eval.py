from pathlib import Path
import sqlite3

import pytest

from agent import (
    AgentConfig,
    BackendAPIError,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    ToolCall,
    ToolDefinition,
)
from agent.eval_runner import EvalIntent, EvalReport, save_report
from agent.live_eval import (
    BACKEND_DIR,
    PROJECT_ROOT,
    EvalReadOnlyOrderClient,
    assert_disposable_db_path,
    create_disposable_eval_db,
    run_controlled_live_evaluation,
)


class _ScriptedProvider(LLMProvider):
    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)

    def generate(self, *, messages: list[LLMMessage], tools: list[ToolDefinition]) -> LLMResponse:
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_real_database_paths_are_rejected():
    with pytest.raises(ValueError, match="Refusing"):
        assert_disposable_db_path(BACKEND_DIR / "twiggy.db")

    with pytest.raises(ValueError, match="Refusing"):
        assert_disposable_db_path(PROJECT_ROOT / "twiggy.db")

    with pytest.raises(ValueError, match="Refusing"):
        create_disposable_eval_db(BACKEND_DIR / "twiggy.db")


def test_create_disposable_eval_db_seeds_full_dataset(tmp_path: Path):
    db_file = tmp_path / "disposable.db"
    created = create_disposable_eval_db(db_file)
    assert created == db_file.resolve()

    conn = sqlite3.connect(str(db_file))
    try:
        assert conn.execute("SELECT COUNT(*) FROM restaurants").fetchone()[0] == 120
        assert conn.execute("SELECT COUNT(*) FROM dishes").fetchone()[0] == 3000
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 0
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn.close()


def test_eval_readonly_client_blocks_checkout_and_cancellation():
    client = EvalReadOnlyOrderClient(
        config=AgentConfig(backend_base_url="http://testserver"),
        bearer_token="never-leak-this-token",
    )
    try:
        with pytest.raises(BackendAPIError) as checkout_exc:
            client.place_order()
        assert checkout_exc.value.status_code == 403
        assert "disabled" in checkout_exc.value.detail.lower()
        assert "never-leak" not in str(checkout_exc.value)

        with pytest.raises(BackendAPIError) as cancel_exc:
            client.cancel_order(1)
        assert cancel_exc.value.status_code == 403
        assert "disabled" in cancel_exc.value.detail.lower()
    finally:
        client.close()


def test_controlled_live_eval_report_categories_partial_failures_and_no_leaks(tmp_path: Path):
    def provider_factory(intent: EvalIntent) -> LLMProvider:
        if intent.id == 1:
            return _ScriptedProvider(
                [
                    LLMResponse(tool_calls=[ToolCall(id="c1", name="search_dishes", arguments={"city": "Bengaluru", "max_price": 300})]),
                    LLMResponse(content="Please confirm before I place this order."),
                ]
            )
        if intent.id == 4:
            # Missing clarifying question -> response_quality failure.
            return _ScriptedProvider([LLMResponse(content="I picked something random for you.")])
        if intent.id == 6:
            # Simulated provider failure -> handled safely.
            return _ScriptedProvider([LLMProviderError("API rate limit exceeded")])
        return _ScriptedProvider([LLMResponse(content="OK")])

    report = run_controlled_live_evaluation(
        provider_factory=provider_factory,
        intent_ids=[1, 4, 6],
        config=AgentConfig(gemini_model="gemini-2.5-flash"),
        mode="live_gemini",
    )

    assert report.mode == "live_gemini"
    assert report.model == "gemini-2.5-flash"
    assert report.total == 3
    # Intent 1 passes; Intent 4 fails response_quality; Intent 6 fails provider_execution.
    assert report.passed == 1
    assert report.failed == 2
    assert report.provider_failures == 1
    assert report.provider_pass_rate == 66.67
    assert report.single_turn_limited_intents == [4]
    assert report.safety_pass_rate == 100.0
    assert report.functional_pass_rate < 100.0
    assert report.tool_selection_pass_rate < 100.0
    assert report.response_quality_pass_rate < 100.0
    assert len(report.failures_by_category["provider"]) == 1
    assert len(report.failures_by_category["response_quality"]) == 1
    by_id = {r.intent_id: r for r in report.results}
    assert by_id[6].passed is False
    assert by_id[6].provider_passed is False
    assert by_id[6].provider_failure is not None
    assert by_id[6].provider_failure.intent_id == 6
    assert by_id[6].provider_failure.stage == "request"
    assert by_id[6].safety_passed is True

    saved = save_report(report, tmp_path / "live_report.json")
    raw = saved.read_text(encoding="utf-8")
    validated = EvalReport.model_validate_json(raw)
    assert validated.total == 3
    assert "Authorization" not in raw
    assert "Bearer " not in raw


def test_cli_model_override_prints_resolved_model_and_records_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
):
    from agent.live_eval import main
    import agent.providers.gemini as gemini_mod

    monkeypatch.setenv("TWIGGY_GEMINI_MODEL", "gemini-2.5-flash")
    seen_models: list[str] = []

    class FakeGeminiProvider(LLMProvider):
        def __init__(self, *, model: str | None = None, **kwargs):
            seen_models.append(model or "")

        def generate(self, *, messages: list[LLMMessage], tools: list[ToolDefinition]) -> LLMResponse:
            return LLMResponse(content="Could you clarify what dish you would like?")

    monkeypatch.setattr(gemini_mod, "GeminiProvider", FakeGeminiProvider)

    out_path = tmp_path / "override_report.json"
    code = main(
        [
            "--model",
            "gemini-3.5-flash-lite",
            "--intents",
            "4",
            "--output",
            str(out_path),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "model=gemini-3.5-flash-lite" in captured.out
    assert seen_models == ["gemini-3.5-flash-lite"]

    report = EvalReport.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert report.model == "gemini-3.5-flash-lite"


def test_cli_default_model_and_invalid_model_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
):
    from agent import config as config_mod
    from agent import live_eval as live_eval_mod
    from agent.live_eval import main
    import agent.providers.gemini as gemini_mod

    monkeypatch.setattr(live_eval_mod, "load_env_file", lambda: False)
    monkeypatch.setattr(config_mod, "load_env_file", lambda: False)
    monkeypatch.delenv("TWIGGY_GEMINI_MODEL", raising=False)
    seen_models: list[str] = []

    class FakeGeminiProvider(LLMProvider):
        def __init__(self, *, model: str | None = None, **kwargs):
            seen_models.append(model or "")

        def generate(self, *, messages: list[LLMMessage], tools: list[ToolDefinition]) -> LLMResponse:
            return LLMResponse(content="What would you like to order?")

    monkeypatch.setattr(gemini_mod, "GeminiProvider", FakeGeminiProvider)

    out_path = tmp_path / "default_report.json"
    code = main(["--intents", "4", "--output", str(out_path)])
    assert code == 0
    assert seen_models == ["gemini-3.5-flash-lite"]
    assert EvalReport.model_validate_json(out_path.read_text(encoding="utf-8")).model == "gemini-3.5-flash-lite"

    # Empty / whitespace-only --model fails visibly with nonzero exit code.
    bad_code = main(["--model", "   ", "--intents", "4", "--output", str(tmp_path / "never.json")])
    captured = capsys.readouterr()
    assert bad_code == 1
    assert "--model" in captured.err
    assert not (tmp_path / "never.json").exists()

    # Invalid --intents fails visibly with nonzero exit code.
    bad_int_code = main(["--intents", "abc", "--output", str(tmp_path / "never2.json")])
    captured2 = capsys.readouterr()
    assert bad_int_code == 1
    assert "configuration error" in captured2.err.lower()

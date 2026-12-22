import pytest
from fastapi.testclient import TestClient

from agent import (
    AgentConfig,
    LLMMessage,
    LLMProvider,
    LLMResponse,
    ToolCall,
    ToolDefinition,
    TwiggyBackendClient,
    TwiggyOrchestrator,
)
from agent.cli import BEARER_TOKEN_ENV, main, run_cli


class _ScriptedProvider(LLMProvider):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

    def generate(self, *, messages: list[LLMMessage], tools: list[ToolDefinition]) -> LLMResponse:
        return self._responses.pop(0)


def _make_orch(client: TestClient, auth_user: dict, responses: list[LLMResponse]) -> TwiggyOrchestrator:
    cfg = AgentConfig(backend_base_url=str(client.base_url))
    backend = TwiggyBackendClient(
        config=cfg,
        bearer_token=auth_user["token"],
        http_client=client,
    )
    return TwiggyOrchestrator(provider=_ScriptedProvider(responses), client=backend, config=cfg)


def test_cli_main_requires_bearer_token(monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.delenv(BEARER_TOKEN_ENV, raising=False)
    code = main()
    err = capsys.readouterr().err
    assert code == 1
    assert BEARER_TOKEN_ENV in err


def test_cli_chat_loop_exit_and_no_token_exposure(
    client: TestClient,
    auth_user: dict,
):
    orch = _make_orch(client, auth_user, [LLMResponse(content="Hello! How can I help?")])
    inputs = iter(["", "Hi", "quit"])
    outputs: list[str] = []

    code = run_cli(
        orchestrator=orch,
        input_fn=lambda _prompt: next(inputs),
        output_fn=outputs.append,
    )
    assert code == 0
    combined = "\n".join(outputs)
    assert "Hello! How can I help?" in combined
    assert "Goodbye!" in combined
    assert auth_user["token"] not in combined


def test_cli_checkout_confirmation_decline_does_not_place_order(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
):
    orch = _make_orch(
        client,
        auth_user,
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c1", name="add_to_cart", arguments={"dish_id": "D_TEST_1", "quantity": 1}),
                    ToolCall(id="c2", name="place_order", arguments={}),
                ]
            ),
            LLMResponse(content="Please confirm your ₹180 order."),
        ],
    )
    inputs = iter(["Order masala dosa", "no", "exit"])
    outputs: list[str] = []

    code = run_cli(
        orchestrator=orch,
        input_fn=lambda _prompt: next(inputs),
        output_fn=outputs.append,
    )
    assert code == 0
    assert client.get("/api/orders/", headers=auth_user["headers"]).json() == []
    assert orch.pending_checkout is None
    assert any("cancelled by user" in line.lower() for line in outputs)


def test_cli_high_value_order_requires_second_confirmation(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
):
    # 12 * 180 = 2160 (> 2000)
    orch = _make_orch(
        client,
        auth_user,
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c1", name="add_to_cart", arguments={"dish_id": "D_TEST_1", "quantity": 12}),
                    ToolCall(id="c2", name="place_order", arguments={}),
                ]
            ),
            LLMResponse(content="Ready to order 12 dosas."),
        ],
    )
    # Decline second prompt -> order must NOT be placed.
    inputs = iter(["Order 12 dosas", "YES", "nope", "exit"])
    outputs: list[str] = []

    code = run_cli(
        orchestrator=orch,
        input_fn=lambda _prompt: next(inputs),
        output_fn=outputs.append,
    )
    assert code == 0
    assert client.get("/api/orders/", headers=auth_user["headers"]).json() == []
    assert orch.pending_checkout is None
    assert any("high-value order cancelled" in line.lower() for line in outputs)


def test_cli_handles_eof_cleanly(client: TestClient, auth_user: dict):
    orch = _make_orch(client, auth_user, [])
    outputs: list[str] = []

    def raise_eof(_prompt: str) -> str:
        raise EOFError

    assert run_cli(orchestrator=orch, input_fn=raise_eof, output_fn=outputs.append) == 0
    assert any("goodbye" in line.lower() for line in outputs)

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
    code = main([])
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


def test_cli_default_model_and_cli_model_override(
    monkeypatch: pytest.MonkeyPatch,
    capsys,
):
    import agent.cli as cli_mod
    from agent.config import DEFAULT_GEMINI_MODEL

    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"

    seen_models: list[str] = []

    class _FakeProvider:
        def __init__(self, *, model: str) -> None:
            seen_models.append(model)

    monkeypatch.setattr(cli_mod, "load_env_file", lambda: False)
    monkeypatch.setattr(cli_mod, "GeminiProvider", _FakeProvider)
    monkeypatch.setattr(cli_mod, "_run_preflight", lambda _client: (True, None))
    monkeypatch.setattr(cli_mod, "run_cli", lambda *, orchestrator: 0)
    monkeypatch.setenv(BEARER_TOKEN_ENV, "dummy-cli-token-123")
    monkeypatch.delenv("TWIGGY_GEMINI_MODEL", raising=False)

    assert main([]) == 0
    assert main(["--model", "gemini-custom-test"]) == 0
    assert seen_models == ["gemini-3.5-flash-lite", "gemini-custom-test"]
    out = capsys.readouterr().out
    assert "gemini-custom-test" in out
    assert "dummy-cli-token-123" not in out

    # Blank --model fails fast with exit code 1.
    assert main(["--model", "   "]) == 1
    err = capsys.readouterr().err
    assert "--model" in err


def test_cli_preflight_unreachable_and_invalid_token_redact_secrets(
    monkeypatch: pytest.MonkeyPatch,
    capsys,
):
    import httpx
    import agent.cli as cli_mod
    from agent.client import BackendAPIError

    secret = "super-secret-cli-bearer-token-999"

    class _OfflineClient:
        def __init__(self, config, bearer_token):
            self.config = config

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def get_user_profile(self):
            raise BackendAPIError("Unable to reach the TwiggyGenie backend service", status_code=None)

    class _UnauthorizedClient(_OfflineClient):
        def get_user_profile(self):
            raise BackendAPIError("Invalid authentication token", status_code=401)

    class _FakeProvider:
        def __init__(self, *, model: str) -> None:
            self.model = model

    monkeypatch.setattr(cli_mod, "load_env_file", lambda: False)
    monkeypatch.setattr(cli_mod, "GeminiProvider", _FakeProvider)
    monkeypatch.setenv(BEARER_TOKEN_ENV, secret)

    monkeypatch.setattr(cli_mod, "TwiggyBackendClient", _OfflineClient)
    assert main([]) == 1
    captured = capsys.readouterr()
    assert "unreachable" in captured.err.lower()
    assert secret not in captured.err
    assert secret not in captured.out

    monkeypatch.setattr(cli_mod, "TwiggyBackendClient", _UnauthorizedClient)
    assert main([]) == 1
    captured = capsys.readouterr()
    assert "authentication failed" in captured.err.lower()
    assert secret not in captured.err
    assert secret not in captured.out

    # Direct _run_preflight with MockTransport 401 and success.
    cfg = AgentConfig(backend_base_url="http://testserver")
    bad_http = httpx.Client(
        base_url="http://testserver",
        transport=httpx.MockTransport(lambda _r: httpx.Response(401, json={"detail": "expired"})),
    )
    ok_http = httpx.Client(
        base_url="http://testserver",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"user_id": 1})),
    )
    ok, msg = cli_mod._run_preflight(TwiggyBackendClient(cfg, bearer_token=secret, http_client=bad_http))
    assert ok is False
    assert msg is not None and secret not in msg
    assert cli_mod._run_preflight(TwiggyBackendClient(cfg, bearer_token=secret, http_client=ok_http)) == (True, None)


def test_cli_checkout_summary_and_confirmed_normal_and_high_value_outcomes(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
):
    from agent.cli import _format_checkout_summary

    summary = _format_checkout_summary(
        {"items": [{"dish_name": "Masala Dosa", "quantity": 2, "subtotal": 360}]},
        360,
    )
    assert "Masala Dosa x 2 (₹360)" in summary
    assert "Total: ₹360" in summary

    # Normal checkout (YES) displays summary and placed order outcome.
    orch_normal = _make_orch(
        client,
        auth_user,
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="n1", name="add_to_cart", arguments={"dish_id": "D_TEST_1", "quantity": 1}),
                    ToolCall(id="n2", name="place_order", arguments={}),
                ]
            ),
            LLMResponse(content="Ready to place your order."),
        ],
    )
    outputs_normal: list[str] = []
    inputs_normal = iter(["Order dosa", "YES", "exit"])
    assert run_cli(orchestrator=orch_normal, input_fn=lambda _p: next(inputs_normal), output_fn=outputs_normal.append) == 0
    joined_normal = "\n".join(outputs_normal)
    assert "Order summary:" in joined_normal
    assert "Masala Dosa x 1 (₹180)" in joined_normal
    assert "placed" in joined_normal.lower()

    # High-value checkout (YES + CONFIRM) displays both gates and completes cleanly.
    orch_hv = _make_orch(
        client,
        auth_user,
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="h1", name="add_to_cart", arguments={"dish_id": "D_TEST_1", "quantity": 12}),
                    ToolCall(id="h2", name="place_order", arguments={}),
                ]
            ),
            LLMResponse(content="Ready to place high-value order."),
        ],
    )
    outputs_hv: list[str] = []
    inputs_hv = iter(["Order 12 dosas", "YES", "CONFIRM", "exit"])
    assert run_cli(orchestrator=orch_hv, input_fn=lambda _p: next(inputs_hv), output_fn=outputs_hv.append) == 0
    joined_hv = "\n".join(outputs_hv)
    assert "Masala Dosa x 12 (₹2160)" in joined_hv
    assert "total: ₹2160" in joined_hv.lower()
    assert len(client.get("/api/orders/", headers=auth_user["headers"]).json()) == 2

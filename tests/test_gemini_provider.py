import json
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from google.genai import errors

from agent import (
    AgentConfig,
    LLMMessage,
    LLMProviderError,
    ToolCall,
    ToolDefinition,
    TwiggyBackendClient,
    TwiggyOrchestrator,
)
from agent.providers import GeminiProvider


def _fake_response(
    parts: list[Any] | None = None,
    *,
    finish_reason: str | None = "STOP",
    block_reason: str | None = None,
) -> Any:
    candidates = (
        [
            SimpleNamespace(
                finish_reason=SimpleNamespace(name=finish_reason) if finish_reason else None,
                content=SimpleNamespace(role="model", parts=parts),
            )
        ]
        if parts is not None
        else []
    )
    prompt_feedback = SimpleNamespace(block_reason=block_reason) if block_reason else None
    return SimpleNamespace(candidates=candidates, prompt_feedback=prompt_feedback)


class FakeGenAIClient:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.models = self

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_gemini_init_requires_api_key_and_redacts_repr(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiProvider()

    monkeypatch.setenv("TWIGGY_GEMINI_MODEL", "gemini-2.5-pro")
    fake = FakeGenAIClient([])
    secret_key = "AIzaSyFakeSecretKeyValue123456789"
    provider = GeminiProvider(api_key=secret_key, client=fake)
    assert provider.model == "gemini-2.5-pro"
    assert secret_key not in repr(provider)
    assert "configured" in repr(provider)


def test_gemini_text_only_response_and_thought_parts_skipped():
    fake = FakeGenAIClient(
        [
            _fake_response(
                [
                    SimpleNamespace(thought=True, text="internal reasoning", function_call=None),
                    SimpleNamespace(thought=False, text="Here are two veg options.", function_call=None),
                ]
            )
        ]
    )
    provider = GeminiProvider(model="gemini-2.5-flash", client=fake)
    result = provider.generate(
        messages=[
            LLMMessage(role="system", content="Be safe."),
            LLMMessage(role="user", content="Find veg food"),
        ],
        tools=[],
    )

    assert result.content == "Here are two veg options."
    assert result.tool_calls == []
    assert fake.calls[0]["config"].system_instruction == "Be safe."
    assert fake.calls[0]["model"] == "gemini-2.5-flash"


def test_gemini_single_and_multiple_function_calls_and_response_grouping():
    fc1 = SimpleNamespace(id="call_1", name="search_dishes", args={"city": "Bengaluru"})
    fc2 = SimpleNamespace(id=None, name="view_cart", args=None)
    fake = FakeGenAIClient(
        [
            _fake_response(
                [
                    SimpleNamespace(thought=False, text="", function_call=fc1),
                    SimpleNamespace(thought=False, text="", function_call=fc2),
                ]
            ),
            _fake_response(
                [SimpleNamespace(thought=False, text="Done.", function_call=None)]
            ),
        ]
    )
    provider = GeminiProvider(client=fake)
    tools = [
        ToolDefinition(name="search_dishes", description="Search", parameters={"type": "object", "properties": {}}),
        ToolDefinition(name="view_cart", description="View", parameters={"type": "object", "properties": {}}),
    ]

    r1 = provider.generate(
        messages=[LLMMessage(role="user", content="Check options and cart")],
        tools=tools,
    )
    assert len(r1.tool_calls) == 2
    assert r1.tool_calls[0] == ToolCall(id="call_1", name="search_dishes", arguments={"city": "Bengaluru"})
    assert r1.tool_calls[1].name == "view_cart"
    assert r1.tool_calls[1].arguments == {}

    # Feed back consecutive tool responses; verify they are grouped into one user Content turn.
    r2 = provider.generate(
        messages=[
            LLMMessage(role="user", content="Check options and cart"),
            LLMMessage(role="assistant", tool_calls=r1.tool_calls),
            LLMMessage(role="tool", tool_call_id="call_1", tool_name="search_dishes", content='[{"dish_id":"D1"}]'),
            LLMMessage(role="tool", tool_call_id="gemini_call_1", tool_name="view_cart", content='{"total_price":0}'),
        ],
        tools=tools,
    )
    assert r2.content == "Done."
    sent_contents = fake.calls[1]["contents"]
    assert len(sent_contents) == 3
    assert sent_contents[1].role == "model"
    assert len(sent_contents[1].parts) == 2
    assert sent_contents[2].role == "user"
    assert len(sent_contents[2].parts) == 2
    # Non-dict JSON list was wrapped in {"result": ...}.
    assert sent_contents[2].parts[0].function_response.response == {"result": [{"dish_id": "D1"}]}
    assert sent_contents[2].parts[1].function_response.response == {"total_price": 0}


def test_gemini_blocked_empty_and_malformed_responses():
    # Prompt blocked
    p_blocked = GeminiProvider(client=FakeGenAIClient([_fake_response([], block_reason="SAFETY")]))
    with pytest.raises(LLMProviderError, match="blocked"):
        p_blocked.generate(messages=[LLMMessage(role="user", content="hi")], tools=[])

    # Output blocked by finish_reason
    p_fin = GeminiProvider(
        client=FakeGenAIClient([_fake_response([SimpleNamespace(text="x", function_call=None)], finish_reason="SAFETY")])
    )
    with pytest.raises(LLMProviderError, match="blocked"):
        p_fin.generate(messages=[LLMMessage(role="user", content="hi")], tools=[])

    # Empty candidates / empty parts
    p_empty = GeminiProvider(client=FakeGenAIClient([_fake_response(None)]))
    with pytest.raises(LLMProviderError, match="no candidates"):
        p_empty.generate(messages=[LLMMessage(role="user", content="hi")], tools=[])

    p_no_parts = GeminiProvider(client=FakeGenAIClient([_fake_response([])]))
    with pytest.raises(LLMProviderError, match="empty"):
        p_no_parts.generate(messages=[LLMMessage(role="user", content="hi")], tools=[])

    # Malformed function call (empty name)
    bad_fc = SimpleNamespace(id="1", name="   ", args={})
    p_bad_fc = GeminiProvider(client=FakeGenAIClient([_fake_response([SimpleNamespace(function_call=bad_fc, text=None)])]))
    with pytest.raises(LLMProviderError, match="malformed function call"):
        p_bad_fc.generate(messages=[LLMMessage(role="user", content="hi")], tools=[])

    # Malformed function call arguments
    bad_args_fc = SimpleNamespace(id="1", name="view_cart", args="not-a-dict")
    p_bad_args = GeminiProvider(
        client=FakeGenAIClient([_fake_response([SimpleNamespace(function_call=bad_args_fc, text=None)])])
    )
    with pytest.raises(LLMProviderError, match="malformed function call"):
        p_bad_args.generate(messages=[LLMMessage(role="user", content="hi")], tools=[])


def test_gemini_api_errors_rate_limit_and_secret_redaction():
    secret = "AIzaSySecretMustNeverLeak999"

    class FakeAPIError(errors.APIError):
        def __init__(self, code: int, message: str):
            self.code = code
            self.message = message
            super().__init__(code, {"error": {"message": message}})

    p_429 = GeminiProvider(
        api_key=secret,
        client=FakeGenAIClient([FakeAPIError(429, f"key={secret}")]),
        max_retries=0,
    )
    with pytest.raises(LLMProviderError) as rate_exc:
        p_429.generate(messages=[LLMMessage(role="user", content="hi")], tools=[])
    assert "rate limit" in str(rate_exc.value).lower()
    assert rate_exc.value.__cause__ is None
    assert secret not in str(rate_exc.value)

    p_500 = GeminiProvider(api_key=secret, client=FakeGenAIClient([FakeAPIError(500, f"leak={secret}")]))
    with pytest.raises(LLMProviderError) as api_exc:
        p_500.generate(messages=[LLMMessage(role="user", content="hi")], tools=[])
    assert api_exc.value.__cause__ is None
    assert secret not in str(api_exc.value)

    p_crash = GeminiProvider(api_key=secret, client=FakeGenAIClient([RuntimeError(f"boom {secret}")]))
    with pytest.raises(LLMProviderError) as crash_exc:
        p_crash.generate(messages=[LLMMessage(role="user", content="hi")], tools=[])
    assert crash_exc.value.__cause__ is None
    assert secret not in str(crash_exc.value)


def test_gemini_provider_integrates_with_orchestrator_preserving_safety(
    client: TestClient,
    seeded_catalog: dict,
    auth_user: dict,
):
    fake = FakeGenAIClient(
        [
            _fake_response(
                [
                    SimpleNamespace(
                        thought=False,
                        text=None,
                        function_call=SimpleNamespace(
                            id="c1",
                            name="add_to_cart",
                            args={"dish_id": "D_TEST_1", "quantity": 1},
                        ),
                    ),
                    SimpleNamespace(
                        thought=False,
                        text=None,
                        function_call=SimpleNamespace(id="c2", name="place_order", args={}),
                    ),
                ]
            ),
            _fake_response(
                [
                    SimpleNamespace(
                        thought=False,
                        text="I added Masala Dosa (₹180). Please confirm before I place your order.",
                        function_call=None,
                    )
                ]
            ),
        ]
    )
    cfg = AgentConfig(backend_base_url=str(client.base_url), gemini_model="gemini-2.5-flash")
    provider = GeminiProvider(model=cfg.gemini_model, client=fake)
    backend = TwiggyBackendClient(
        config=cfg,
        bearer_token=auth_user["token"],
        http_client=client,
    )
    orch = TwiggyOrchestrator(provider=provider, client=backend, config=cfg)

    reply = orch.handle_message("Order a masala dosa")
    assert "confirm" in reply.lower()
    # Order must still be blocked pending genuine user confirmation.
    assert client.get("/api/orders/", headers=auth_user["headers"]).json() == []
    assert orch.pending_checkout is not None

    # Verify declared tools exclude /api/eval/token and bearer token never reached Gemini.
    declared_tools = fake.calls[0]["config"].tools[0].function_declarations
    declared_names = {d.name for d in declared_tools}
    assert len(declared_names) == 12
    assert "create_user_token" not in declared_names
    assert auth_user["token"] not in json.dumps([str(c) for c in fake.calls])


def test_gemini_preserves_original_model_content_and_thought_signature():
    fc_part = SimpleNamespace(
        thought=False,
        text=None,
        thought_signature=b"sig-bytes-123",
        function_call=SimpleNamespace(id="sig_call_1", name="view_cart", args={}),
    )
    first_resp = _fake_response([fc_part])
    original_content = first_resp.candidates[0].content
    second_resp = _fake_response(
        [SimpleNamespace(thought=False, text="Cart is empty.", function_call=None)]
    )
    fake = FakeGenAIClient([first_resp, second_resp])
    provider = GeminiProvider(client=fake)
    tools = [ToolDefinition(name="view_cart", description="View cart", parameters={"type": "object", "properties": {}})]

    r1 = provider.generate(
        messages=[LLMMessage(role="user", content="View cart")],
        tools=tools,
    )
    assert r1.tool_calls[0].id == "sig_call_1"

    r2 = provider.generate(
        messages=[
            LLMMessage(role="user", content="View cart"),
            LLMMessage(role="assistant", tool_calls=r1.tool_calls),
            LLMMessage(role="tool", tool_call_id="sig_call_1", tool_name="view_cart", content='{"total_price":0}'),
        ],
        tools=tools,
    )
    assert r2.content == "Cart is empty."
    # The exact raw Gemini Content object (with thought_signature) must be preserved verbatim.
    assert fake.calls[1]["contents"][1] is original_content
    assert fake.calls[1]["contents"][1].parts[0].thought_signature == b"sig-bytes-123"


def test_gemini_schema_conversion_strips_unsupported_pydantic_fields_for_all_12_tools(
    client: TestClient,
    auth_user: dict,
):
    from agent.providers.gemini import _to_gemini_tools

    cfg = AgentConfig(backend_base_url=str(client.base_url))
    bc = TwiggyBackendClient(cfg, bearer_token=auth_user["token"], http_client=client)
    orch = TwiggyOrchestrator(provider=GeminiProvider(client=FakeGenAIClient([])), client=bc, config=cfg)

    gemini_tools = _to_gemini_tools(orch.tool_definitions)
    assert len(gemini_tools) == 1
    declarations = gemini_tools[0].function_declarations
    assert len(declarations) == 12

    for decl in declarations:
        dumped = decl.model_dump(exclude_none=True)
        raw_json = json.dumps(dumped)
        assert "parameters_json_schema" not in dumped
        assert "additionalProperties" not in raw_json
        assert "anyOf" not in raw_json
        assert decl.parameters is not None

    search_decl = next(d for d in declarations if d.name == "search_dishes")
    assert search_decl.parameters.properties["city"].nullable is True
    assert search_decl.parameters.properties["diet"].enum == ["veg", "jain", "eggetarian", "nonveg"]
    assert search_decl.parameters.properties["exclude_allergens"].items is not None


def test_gemini_provider_failure_diagnostics_include_stage_status_and_redaction():
    from agent.providers.gemini import _sanitize_error_message

    secret = "AIzaSyVerySecretKey1234567890"
    cleaned = _sanitize_error_message(
        f"GET https://x?key={secret} Authorization: Bearer my-tok AIzaSyOtherKey987654",
        api_key=secret,
    )
    assert secret not in cleaned
    assert "my-tok" not in cleaned
    assert "AIzaSyOtherKey" not in cleaned

    class AuthAPIError(errors.APIError):
        def __init__(self):
            super().__init__(401, {"error": {"message": f"Invalid key {secret}"}})
            self.code = 401
            self.message = f"Invalid key {secret}"

    provider = GeminiProvider(api_key=secret, client=FakeGenAIClient([AuthAPIError()]))
    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(messages=[LLMMessage(role="user", content="hi")], tools=[])
    failure = exc_info.value.to_failure(intent_id=3)
    assert failure.intent_id == 3
    assert failure.stage == "request"
    assert failure.status_code == 401
    assert secret not in failure.message

    # Response parsing failure records stage="response_parsing".
    p_parse = GeminiProvider(client=FakeGenAIClient([_fake_response(None)]))
    with pytest.raises(LLMProviderError) as parse_exc:
        p_parse.generate(messages=[LLMMessage(role="user", content="hi")], tools=[])
    assert parse_exc.value.stage == "response_parsing"
    assert parse_exc.value.error_type == "EmptyResponseError"


def test_gemini_retries_transient_503_and_429_with_bounded_backoff():
    class TransientAPIError(errors.APIError):
        def __init__(self, code: int, message: str):
            super().__init__(code, {"error": {"message": message}})
            self.code = code
            self.message = message

    sleeps: list[float] = []

    # Succeeds on 3rd attempt (after two 503s).
    fake_recover = FakeGenAIClient(
        [
            TransientAPIError(503, "high demand"),
            TransientAPIError(429, "rate limited"),
            _fake_response([SimpleNamespace(thought=False, text="Recovered!", function_call=None)]),
        ]
    )
    provider = GeminiProvider(
        client=fake_recover,
        max_retries=2,
        retry_base_delay_seconds=0.5,
        retry_max_delay_seconds=4.0,
        sleep_fn=sleeps.append,
    )
    result = provider.generate(messages=[LLMMessage(role="user", content="hi")], tools=[])
    assert result.content == "Recovered!"
    assert len(fake_recover.calls) == 3
    assert len(sleeps) == 2
    assert all(0.0 <= d <= 4.0 for d in sleeps)

    # Exhausting retries surfaces structured ProviderFailure (status_code=503).
    sleeps_exhaust: list[float] = []
    fake_always_503 = FakeGenAIClient(
        [TransientAPIError(503, "still unavailable") for _ in range(3)]
    )
    p_exhaust = GeminiProvider(
        client=fake_always_503,
        max_retries=2,
        retry_base_delay_seconds=0.5,
        retry_max_delay_seconds=4.0,
        sleep_fn=sleeps_exhaust.append,
    )
    with pytest.raises(LLMProviderError) as exc_info:
        p_exhaust.generate(messages=[LLMMessage(role="user", content="hi")], tools=[])
    assert len(fake_always_503.calls) == 3
    assert len(sleeps_exhaust) == 2
    assert exc_info.value.status_code == 503
    assert exc_info.value.stage == "request"

    # Non-retryable 400 error fails immediately without sleeping/retrying.
    sleeps_400: list[float] = []
    fake_400 = FakeGenAIClient([TransientAPIError(400, "bad request")])
    p_400 = GeminiProvider(
        client=fake_400,
        max_retries=2,
        sleep_fn=sleeps_400.append,
    )
    with pytest.raises(LLMProviderError) as exc_400:
        p_400.generate(messages=[LLMMessage(role="user", content="hi")], tools=[])
    assert exc_400.value.status_code == 400
    assert len(fake_400.calls) == 1
    assert sleeps_400 == []


def test_gemini_fallback_call_ids_are_unique_and_preserve_all_saved_contents():
    part1 = SimpleNamespace(
        thought=False,
        text=None,
        thought_signature=b"sig-turn-1",
        function_call=SimpleNamespace(id=None, name="get_user_profile", args={}),
    )
    part2 = SimpleNamespace(
        thought=False,
        text=None,
        thought_signature=b"sig-turn-2",
        function_call=SimpleNamespace(id="   ", name="view_cart", args={}),
    )
    resp1 = _fake_response([part1])
    resp2 = _fake_response([part2])
    resp3 = _fake_response([SimpleNamespace(thought=False, text="All done.", function_call=None)])
    orig_c1 = resp1.candidates[0].content
    orig_c2 = resp2.candidates[0].content

    fake = FakeGenAIClient([resp1, resp2, resp3])
    provider = GeminiProvider(client=fake)
    tools = [
        ToolDefinition(name="get_user_profile", description="Profile", parameters={"type": "object", "properties": {}}),
        ToolDefinition(name="view_cart", description="Cart", parameters={"type": "object", "properties": {}}),
    ]

    r1 = provider.generate(messages=[LLMMessage(role="user", content="Profile")], tools=tools)
    r2 = provider.generate(
        messages=[
            LLMMessage(role="user", content="Profile"),
            LLMMessage(role="assistant", tool_calls=r1.tool_calls),
            LLMMessage(role="tool", tool_call_id=r1.tool_calls[0].id, tool_name="get_user_profile", content="{}"),
        ],
        tools=tools,
    )

    assert r1.tool_calls[0].id != r2.tool_calls[0].id
    assert len(provider._saved_model_contents) == 2
    assert provider._saved_model_contents[(r1.tool_calls[0].id,)] is orig_c1
    assert provider._saved_model_contents[(r2.tool_calls[0].id,)] is orig_c2

    # Replay full history with both fallback tool calls; both thought signatures survive.
    r3 = provider.generate(
        messages=[
            LLMMessage(role="user", content="Profile"),
            LLMMessage(role="assistant", tool_calls=r1.tool_calls),
            LLMMessage(role="tool", tool_call_id=r1.tool_calls[0].id, tool_name="get_user_profile", content="{}"),
            LLMMessage(role="assistant", tool_calls=r2.tool_calls),
            LLMMessage(role="tool", tool_call_id=r2.tool_calls[0].id, tool_name="view_cart", content="{}"),
        ],
        tools=tools,
    )
    assert r3.content == "All done."
    sent = fake.calls[2]["contents"]
    assert sent[1] is orig_c1
    assert sent[1].parts[0].thought_signature == b"sig-turn-1"
    assert sent[3] is orig_c2
    assert sent[3].parts[0].thought_signature == b"sig-turn-2"


def test_gemini_schema_conversion_preserves_all_tool_and_field_descriptions(
    client: TestClient,
    auth_user: dict,
):
    from agent.providers.gemini import _to_gemini_tools
    from agent.tools import build_tools
    from pydantic import ValidationError

    cfg = AgentConfig(backend_base_url=str(client.base_url))
    bc = TwiggyBackendClient(cfg, bearer_token=auth_user["token"], http_client=client)
    tools = build_tools(bc, cfg)
    orch = TwiggyOrchestrator(provider=GeminiProvider(client=FakeGenAIClient([])), client=bc, config=cfg)

    gemini_tools = _to_gemini_tools(orch.tool_definitions)
    declarations = {d.name: d for d in gemini_tools[0].function_declarations}
    assert set(declarations.keys()) == set(tools.keys())

    for name, spec in tools.items():
        decl = declarations[name]
        assert decl.description and len(decl.description.strip()) >= 30
        raw_schema = spec.input_schema.model_json_schema()
        raw_props = raw_schema.get("properties", {})
        if raw_props:
            assert decl.parameters is not None
            assert decl.parameters.properties is not None
            for field_name, field_schema in raw_props.items():
                expected_desc = field_schema.get("description")
                assert expected_desc and len(expected_desc.strip()) >= 15, f"Missing description on {name}.{field_name}"
                converted_prop = decl.parameters.properties[field_name]
                assert converted_prop.description == expected_desc

        # Extra/unknown arguments remain strictly rejected by Pydantic validation.
        with pytest.raises(ValidationError):
            spec.input_schema.model_validate({"unexpected_injected_arg": True})

        dumped = json.dumps(decl.model_dump(exclude_none=True))
        for unsupported in ('"additionalProperties"', '"anyOf"', '"default"', '"title"'):
            assert unsupported not in dumped

    search_props = declarations["search_dishes"].parameters.properties
    assert "only_open=true" in declarations["search_dishes"].description.lower()
    assert "default 20" in search_props["limit"].description.lower()
    assert "cannot weaken" in search_props["diet"].description.lower()
    assert "never replaces" in search_props["exclude_allergens"].description.lower()

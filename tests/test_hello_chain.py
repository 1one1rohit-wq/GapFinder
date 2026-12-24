"""Offline proof that the hello_chain wiring (LLM/Fences/Safety/Sandbox)
prints the expected result, using a stub chat in place of the real API."""

from agent import code_utils, sandbox

from scripts import hello_chain


class StubChat:
    def __init__(self, script):
        self.script = script
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        # wrap in fences so we also exercise strip_fences
        return f"```python\n{self.script}\n```"


def test_hello_chain_with_stub_llm():
    stub = StubChat("import numpy as np\nprint(np.mean([1, 2, 3]))\n")
    assert code_utils.is_safe(stub.script) is True

    out = hello_chain.run_hello(chat=stub, sandbox_run=lambda s, **kw: sandbox.run(s, mode="local", **kw))

    assert stub.calls, "chat must have been called"
    assert out == "2.0"


def test_hello_chain_fails_on_unsafe_script():
    stub = StubChat("import subprocess\nsubprocess.run(['rm', '-rf', '/'])\n")
    try:
        hello_chain.run_hello(chat=stub, sandbox_run=lambda s, **kw: sandbox.run(s, mode="local", **kw))
    except sandbox.SandboxError as exc:
        assert "safety" in str(exc)
    else:
        raise AssertionError("unsafe generated code should be rejected before the sandbox")


def test_strip_fences_roundtrip_with_stub():
    stub = StubChat("print(1)\n")
    out = hello_chain.run_hello(chat=stub, sandbox_run=lambda s, **kw: sandbox.run(s, mode="local", **kw))
    assert out == "1"
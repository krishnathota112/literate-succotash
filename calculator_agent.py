"""Minimal zero-dependency tool-calling loop with Ollama (qwen3:0.6b).

Flow:
  User question -> qwen3:0.6b -> requests calculate(expression)
                -> Python executes safely -> result sent back
                -> qwen3:0.6b gives final verified answer
"""

import ast
import json
import operator
import sys
import urllib.error
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:0.6b"

ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def safe_calculate(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression using AST."""
    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_OPS:
            return ALLOWED_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_OPS:
            return ALLOWED_OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported expression: {expression}")

    tree = ast.parse(expression, mode="eval")
    result = _eval(tree.body)
    return str(result)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate an exact arithmetic expression like '3847 * 9263'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression using digits and + - * / ** ( )., AALWAYS use this tool for ANY math calculation, even simple word problems.",
                    }
                },
                "required": ["expression"],
            },
        },
    }
]


def call_ollama(messages: list[dict], use_tools: bool = True) -> dict:

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
    }
    if use_tools:
        payload["tools"] = TOOLS

    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        print(f"ERROR: Could not reach Ollama at {OLLAMA_URL}: {exc}")
        sys.exit(1)


def main():
    question = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "What is 3847 * 9263? Use the calculate tool and give the exact final answer."
    )

    messages = [{"role": "user", "content": question}]
    print(f"[1] Question -> {MODEL}: {question}\n")

    response = call_ollama(messages)
    msg = response["message"]
    messages.append(msg)

    tool_calls = msg.get("tool_calls") or []
    if not tool_calls:
        print("[!] Model did NOT call any tool. Direct reply:")
        print(msg.get("content", ""))
        return

    for tc in tool_calls:
        fn_name = tc["function"]["name"]
        args = tc["function"]["arguments"]
        if isinstance(args, str):
            args = json.loads(args)

        expr = args.get("expression", "")
        print(f"[2] Model requested tool: {fn_name}(expression={expr!r})")

        if fn_name == "calculate":
            try:
                tool_result = safe_calculate(expr)
            except Exception as exc:
                tool_result = f"Error: {exc}"
        else:
            tool_result = f"Unknown tool: {fn_name}"

        print(f"[3] Python executed -> {tool_result}\n")
        messages.append({"role": "tool", "content": tool_result})

    print(f"[4] Sending tool result back to {MODEL}...\n")
    final_response = call_ollama(messages, use_tools=False)
    print(f"[5] Final answer from {MODEL}:")
    print(final_response["message"].get("content", ""))


if __name__ == "__main__":
    main()

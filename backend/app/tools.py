import ast
import operator

# ponytail: Pow deliberately excluded — 9**9**9 is a CPU bomb; add with a magnitude guard if ever needed.
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.USub: operator.neg,
}


def calculator(expression: str) -> str:
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only arithmetic (+ - * / % and unary minus) allowed")

    try:
        return str(ev(ast.parse(expression, mode="eval").body))
    except Exception as e:  # tool errors go back to the model as text, never raise
        return f"error: {e}. If the expression cannot be fixed, answer in plain text without the tool."


TOOL_SPECS = [{
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression, e.g. '40075 / 24901'.",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string",
                                          "description": "Arithmetic expression"}},
            "required": ["expression"],
        },
    },
}]


def execute_tool(name: str, arguments: dict) -> str:
    if name == "calculator":
        return calculator(arguments.get("expression", ""))
    return f"error: unknown tool {name}"

"""Safe arithmetic evaluation for the agent's calculator tool.

Kept free of third-party imports so it can be tested without the agent's
dependencies (LangChain and LangGraph live in the agents/ project).
"""

import ast
import operator as _operator

_SAFE_OPERATORS: dict = {
    ast.Add: _operator.add,
    ast.Sub: _operator.sub,
    ast.Mult: _operator.mul,
    ast.Div: _operator.truediv,
    ast.Pow: _operator.pow,
    ast.FloorDiv: _operator.floordiv,
    ast.Mod: _operator.mod,
}

_SAFE_UNARY_OPERATORS: dict = {
    ast.UAdd: _operator.pos,
    ast.USub: _operator.neg,
}


def safe_eval_arithmetic(expression: str) -> int | float:
    """Safely evaluate an arithmetic expression using AST node whitelisting.

    Only numeric literals and basic arithmetic operators are permitted.
    Function calls, attribute access, names, and all other non-arithmetic
    constructs raise ValueError immediately.

    Args:
        expression: A pre-validated arithmetic expression string.

    Returns:
        The numeric result of the expression.

    Raises:
        ValueError: If the expression contains unsupported operations.
        ZeroDivisionError: If the expression divides by zero.
    """

    def _eval_node(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return node.value
        if isinstance(node, ast.BinOp):
            op_func = _SAFE_OPERATORS.get(type(node.op))
            if op_func is None:
                raise ValueError(f"Unsupported operator: {type(node.op).__name__}")

            # Special handling for exponentiation to prevent DoS
            if isinstance(node.op, ast.Pow):
                left_val = _eval_node(node.left)
                right_val = _eval_node(node.right)
                if abs(right_val) > 100:
                    raise ValueError("Exponent too large (max 100)")
                return op_func(left_val, right_val)

            return op_func(_eval_node(node.left), _eval_node(node.right))
        if isinstance(node, ast.UnaryOp):
            op_func = _SAFE_UNARY_OPERATORS.get(type(node.op))
            if op_func is None:
                raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
            return op_func(_eval_node(node.operand))
        raise ValueError(f"Unsupported expression type: {type(node).__name__}")

    tree = ast.parse(expression, mode="eval")
    return _eval_node(tree)

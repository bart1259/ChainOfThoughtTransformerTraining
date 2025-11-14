# Please write me a python function which creates training data for an LLM to solve math problems like this: 
# "((((4 + 5) * (3 - 2)) + (1 * 7)) + ((3 + 8) * (2 - 1)))" step by step. For example:

# Expression Evaluation Process
# ==================================================

# Step 1:
# Expression: (13 - 76)
# Evaluating: (13 - 76) = -63
# ------------------------------

# Step 2:
# Expression: -63
# Final Result: -63
# ------------------------------

# or

# Expression Evaluation Process
# ==================================================

# Step 1:
# Expression: (((((41 * 71) + 86) + (84 * 13)) + 87) - ((((90 - 87) + (81 + 97)) + 76) + (((22 * 97) * (59 - 51)) * ((10 * 77) + 1))))
# Evaluating: (41 * 71) = 2911
# ------------------------------

# Step 2:
# Expression: ((((2911 + 86) + (84 * 13)) + 87) - ((((90 - 87) + (81 + 97)) + 76) + (((22 * 97) * (59 - 51)) * ((10 * 77) + 1))))
# Evaluating: (90 - 87) = 3
# ------------------------------

# [...]

# Step 17:
# Expression: (4176 - 13162769)
# Evaluating: (4176 - 13162769) = -13158593
# ------------------------------

# Step 18:
# Expression: -13158593
# Final Result: -13158593
# ------------------------------

# Please use an "expression tree" and have your function accept a complexity term which dictates how many numbers are used.

import random
from dataclasses import dataclass
from typing import Optional, List

@dataclass
class Node:
    op: Optional[str] = None
    left: Optional["Node"] = None
    right: Optional["Node"] = None
    value: Optional[int] = None

    def is_leaf(self) -> bool:
        return self.op is None

def apply_op(op: str, a: int, b: int) -> int:
    if op == '+':
        return a + b
    elif op == '-':
        return a - b
    elif op == '*':
        return a * b
    else:
        raise ValueError(f"Unsupported operator: {op}")

def expr_to_str(node: Node) -> str:
    if node.is_leaf():
        return str(node.value)
    return f"({expr_to_str(node.left)} {node.op} {expr_to_str(node.right)})"

def build_random_tree(num_leaves: int, min_val: int, max_val: int, ops: List[str]) -> Node:
    if num_leaves == 1:
        return Node(value=random.randint(min_val, max_val))

    # Randomly split leaves between left and right subtrees
    left_leaves = random.randint(1, num_leaves - 1)
    right_leaves = num_leaves - left_leaves

    return Node(
        op=random.choice(ops),
        left=build_random_tree(left_leaves, min_val, max_val, ops),
        right=build_random_tree(right_leaves, min_val, max_val, ops),
    )

def find_reducible_path(root: Node) -> Optional[List[str]]:
    # Returns a list of directions ('left'/'right') from root to the first
    # reducible internal node (whose children are both leaves), using left-to-right DFS.
    def dfs(node: Node, path: List[str]) -> Optional[List[str]]:
        if node.is_leaf():
            return None
        if node.left.is_leaf() and node.right.is_leaf():
            return path
        left_try = dfs(node.left, path + ['left'])
        if left_try is not None:
            return left_try
        return dfs(node.right, path + ['right'])

    return dfs(root, [])

def replace_with_value(root: Node, path: List[str], value: int) -> Node:
    # Replaces the node at the given path with a new leaf node containing value.
    if not path:
        return Node(value=value)
    parent = root
    for d in path[:-1]:
        parent = parent.left if d == 'left' else parent.right
    if path[-1] == 'left':
        parent.left = Node(value=value)
    else:
        parent.right = Node(value=value)
    return root

def get_node_by_path(root: Node, path: List[str]) -> Node:
    node = root
    for d in path:
        node = node.left if d == 'left' else node.right
    return node

def generate_math_training_example(
    complexity: int,
    min_val: int = 1,
    max_val: int = 100,
    operators: Optional[List[str]] = None,
    seed: Optional[int] = None
) -> str:
    """
    Generate a single step-by-step evaluation transcript for a randomly
    generated arithmetic expression using an expression tree.

    Args:
        complexity: Number of numbers (leaf nodes) in the expression (>= 2).
        min_val: Minimum integer value for leaves.
        max_val: Maximum integer value for leaves.
        operators: List of allowed operators (default: ['+','-','*']).
        seed: Optional random seed for reproducibility.

    Returns:
        A string containing the full evaluation process, suitable as training data.
    """
    if complexity < 2:
        raise ValueError("complexity must be >= 2 (number of numbers in the expression).")
    if operators is None:
        operators = ['+', '-', '*']
    if seed is not None:
        random.seed(seed)

    # 1) Build the expression tree
    root = build_random_tree(complexity, min_val, max_val, operators)

    # 2) Produce the step-by-step evaluation log
    lines = []
    lines.append(f"Input: {expr_to_str(root)}")

    step = 1
    while not root.is_leaf():
        expr_str = expr_to_str(root)
        path = find_reducible_path(root)
        if path is None:
            break  # Shouldn't happen if tree is valid

        target = get_node_by_path(root, path)
        a, b, op = target.left.value, target.right.value, target.op
        result = apply_op(op, a, b)

        lines.append("")
        lines.append(f"Step {step}:")
        lines.append(f"{expr_str}")
        lines.append(f"({a} {op} {b}) = {result}")

        root = replace_with_value(root, path, result)
        step += 1

    # Final step (root is a single number)
    lines.append("")
    lines.append(f"Step {step}:")
    lines.append(f"{root.value}")
    lines.append(f"Final Result: {root.value}")
    lines.append(f"<end>")

    return "\n".join(lines)

# Example usage:
# for i in range(2, 6):
#     for s in range(12):
#         print(generate_math_training_example(complexity=i, seed=s*12 + i))
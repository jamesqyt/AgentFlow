"""从 Python 语法树定位符号。只解析文本，不导入或执行目标代码。"""

import ast
from collections.abc import Iterator


def definitions(tree: ast.Module, symbol: str) -> Iterator[tuple[int, str, int]]:
    """保留所有同名定义，返回定义行、类型和定义结束行。"""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == symbol:
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                yield node.lineno, kind, node.end_lineno or node.lineno


def references(tree: ast.Module, symbol: str) -> Iterator[tuple[int, str, int]]:
    """识别导入、调用和普通读取。名称相同不代表运行时一定指向同一对象。"""
    # 例如 from example import run as start，后面的 start() 也是候选调用。
    names = {symbol}
    for node in ast.walk(tree):
        if isinstance(node, ast.alias) and node.name.split(".")[-1] == symbol:
            yield node.lineno, "import", node.lineno
            if node.asname:
                names.add(node.asname)

    # 调用节点的 func 也是一个名称或属性，预先记住它，避免重复标为普通读取。
    calls = {node.func for node in ast.walk(tree) if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in names:
            line = node.lineno
        elif isinstance(node, ast.Attribute) and node.attr == symbol:
            line = node.end_lineno or node.lineno
        else:
            continue
        if isinstance(node.ctx, ast.Load):
            yield line, "call" if node in calls else "reference", line

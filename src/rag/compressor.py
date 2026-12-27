"""从已校验的 Markdown 中抽取完整证据。所有区间在输出前转换成 Git 行号。"""

import re
from collections import Counter

from src.rag.chunker import count_tokens
from src.rag.keyword import _terms, literal_query, tokenize

SHORT_TOKENS = 96
BROAD = re.compile(
    r"全部|所有|整体|完整|架构|概述|流程|步骤|比较|对比|区别|分别|以及|同时|或者|为什么|和|与"
    r"|\b(all|overview|architecture|workflow|steps|compare|comparison|versus|vs|and|or|why)\b",
    re.I,
)
GUARD = re.compile(
    r"必须|禁止|仅当|否则|除非|注意|警告|前提|不要|不能|需要|如果|之前|之后|依赖|不支持|例外|先决|首先|然后|接着|第.+步"
    r"|\b(must|requires?|required|unless|only|if|except|not|never|warning|otherwise|before|after|step|"
    r"prerequisites?|important|caution|then|first|finally|without|cannot|don't)\b",
    re.I,
)


def _ranges(selected, offset):
    """合并原文中连续的区间，保留代码块内部的空行。"""
    result = []
    for i in sorted(selected):
        line = offset + i
        if result and result[-1][1] == line - 1:
            result[-1] = (result[-1][0], line)
        else:
            result.append((line, line))
    return result


def _units(lines, layout):
    """构造互相独立的候选单元（可保留或者移除）。碰到不完整或依赖关系不明的结构就停止抽取。"""
    units = []
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        if i not in layout:
            return []
        end, kind = layout[i]
        if end > len(lines):
            return []
        if kind == "paragraph_open":
            units.append((i, end))
        elif kind == "fence":
            # 仅抽取有独立说明的完整示例。流程图、无说明代码、未闭合代码均原样保留。
            if not units or layout[units[-1][0]][0] != units[-1][1]:
                return []
            fence = re.match(r"\s*(`{3,}|~{3,})", lines[i])
            if not fence or "mermaid" in lines[i].lower() or end <= i + 1:
                return []
            marker = fence[1]
            closing = lines[end - 1].strip()
            if not closing.startswith(marker) or closing.strip(marker[0]):
                return []
            first, _ = units.pop()
            units.append((first, end))
        else:
            # 有序步骤、嵌套列表和混合结构不能按行截断。
            return []
        i = end
    return units


def _choose(query, lines, units):
    """判断哪些结构单元与用户问题相关。"""
    if len(units) < 2:
        return set()
    texts = ["\n".join(lines[a:b]) for a, b in units]
    exact = literal_query(query)
    terms = {exact} if exact else {t.lower() for t in _terms(query) if len(t) >= 2}
    hits = [terms.intersection(tokenize(text)) for text in texts]
    freq = Counter(term for hit in hits for term in hit)
    # 不丢弃含有互补信息的段落。只在一个单元覆盖所有局部有效词时才精简。
    unique = {t for t in freq if freq[t] == 1}
    if not unique:
        return set()
    winners = [i for i, hit in enumerate(hits) if freq.keys() <= hit]
    if not winners:
        return set()
    best = winners[0]
    if not exact:
        # 中文提问只匹配了 Docker 等通用产品名时，不借此裁剪英文段落。
        mixed = re.search("[一-鿿]", query) and not any(re.search("[一-鿿]", t) for t in unique)
        if mixed and not any(literal_query(t) for t in unique):
            # 明确点名的示例标题可以跨语言定位，代码参数内偶然出现的单词不算。
            caption = lines[units[best][0]].strip().strip("*")
            if not caption.endswith((":", "：")) or not unique.intersection(tokenize(caption)):
                return set()
        if not mixed and len(hits[best]) * 2 < len(terms):
            return set()
    keep = {best}
    for i, text in enumerate(texts):
        if GUARD.search(text):
            # 保留条件、警告及其所指向的操作。无法确定指代时宁可多保留。
            keep.update(range(max(0, i - 1), min(len(units), i + 2)))
    return keep


def excerpts(query, chunk, original, *, tight=False):
    """直接使用建库时的清洗行和结构边界，生成上下文和原文引用区间。"""
    lines = chunk.body.split("\n")
    blocks = {start: (end, kind) for start, end, kind in chunk.layout}
    visible = [i for i, line in enumerate(lines) if line.strip()]
    raw = chunk.content.split("\n")
    # 清洗掉的标题、导航或分割线不能算作引用；保留代码和正文内的原始空行。
    shown = [i for i in range(visible[0], visible[-1] + 1) if lines[i] or not raw[i].strip()]
    full = (original, _ranges(shown, chunk.start_line))
    if BROAD.search(query) or (not tight and count_tokens(original) <= SHORT_TOKENS):
        yield full
        return

    # 单独的表格保留表头和分隔行。简单列表只在每项均为单行时允许筛选。
    body = [(a, b, k) for a, (b, k) in blocks.items() if k != "heading_open" and a < len(lines)]
    header = set()
    if len(body) == 1 and body[0][2] in ("table_open", "bullet_list_open"):
        a, b, kind = body[0]
        if b > len(lines) or visible[0] < a or visible[-1] >= b:
            yield full
            return
        if kind == "table_open":
            header.update((a, a + 1))
            a += 2
        elif not all(re.match(r"^[-*+] +", line) for line in lines[a:b]):
            yield full
            return
        units = [(i, i + 1) for i in range(a, b)]
    else:
        units = _units(lines, blocks)
    keep = _choose(query, lines, units)
    if not keep or len(keep) == len(units):
        yield full
        return

    # 共享引导语优先保留。只允许在预算不足时移除不含前置条件的简短引导语。
    intro = set()
    if 0 not in keep and len(units) > 2 and not header:
        a, b = units[0]
        if b == a + 1 and lines[a].rstrip().endswith((":", "：")):
            intro.add(0)

    prefix = chunk.prefix.removeprefix(chunk.path + "\n")
    emitted = False
    for chosen in [keep | intro, keep] if intro else [keep]:
        selected = header.copy()
        for i in chosen:
            selected.update(range(*units[i]))
        # 保持原文先后顺序与代码内部的空行，表格和列表按行拼接。
        sep = "\n" if header or (len(body) == 1 and body[0][2] == "bullet_list_open") else "\n\n"
        parts = ["\n".join(lines[a:b]) for i, (a, b) in enumerate(units) if i in chosen]
        text = prefix + "\n".join([*(lines[i] for i in sorted(header)), sep.join(parts)])
        if count_tokens(text) < count_tokens(original):
            yield text, _ranges(selected.intersection(shown), chunk.start_line)
            emitted = True
    if not emitted:
        yield full


def decisive(query, batch, scores, excerpt):
    """只对单一、可定位的技术问题提前停止（判断已有证据是否足够）。分数差距本身不足以证明答案完整。"""
    if len(batch) < 2 or not scores or BROAD.search(query) or GUARD.search(query):
        return False
    first, second = (scores[c.chunk_id] for c, _ in batch[:2])
    if first - second < 0.4:
        return False
    # 只有本次实际展示的文本可以证明候选包含接口或配置，不能用抽取前的正文判断。
    names = {term.lower() for term in _terms(query) if term.startswith("/") or "_" in term}
    if len(names) != 1:
        return False
    name = next(iter(names))
    if any(name in tokenize(other) or GUARD.search(other) for _, other in batch[1:]):
        return False
    escaped = re.escape(name)
    if name.startswith("/"):
        pattern = rf"\b(?:GET|POST|PUT|PATCH|DELETE)\s+(?:https?://[^/\s]+)?{escaped}(?![\w/.-])"
    else:
        pattern = rf"(?<!\w){escaped}\s*[=:]\s*\S"
    return bool(re.search(pattern, excerpt, re.I))

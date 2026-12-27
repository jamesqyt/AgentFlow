"""按 Markdown 结构分块。内部区间左闭右开，输出行号与 read_file 一致。"""

from hashlib import sha256
from uuid import UUID

import tiktoken
from markdown_it import MarkdownIt

from src.rag.cleaner import clean_lines
from src.rag.schemas import DocumentChunk
from src.repository.code_tools import MAX_CHARS, MAX_LINES, source_lines

MIN_TOKENS = 128
TARGET_TOKENS = 384      # 期望的分块大小
MAX_TOKENS = 512    # 单个文档片段允许的最大 Token 数
OVERLAP_TOKENS = 48     # 最多允许重叠的token 数
INDEX_VERSION = "markdown-v3-cl100k_base"
PARSER = MarkdownIt().enable("table")   # 解析 Markdown 语法结构，并启用表格解析能力。


def count_tokens(text: str) -> int:
    """ 计算文本 Token 数量"""
    # tiktoken 会缓存编码器。仓库中出现的特殊标记一律按普通文字计算。
    return len(tiktoken.get_encoding("cl100k_base").encode_ordinary(text))


def _sections(text: str, size: int):
    """	解析 Markdown，划分章节:只取顶层块，避免把列表内部的段落、代码中的 # 注释误判为章节。"""
    stack = []
    start = 0
    blocks = {}
    # Git 只按 LF 计行。单独的 CR 不能让解析器多算一行。
    tokens = PARSER.parse(text.replace("\r", " "))
    for i, token in enumerate(tokens):
        # 过滤掉嵌套结构和没有原始行号信息的 Token
        if token.level or not token.map:
            continue
        # .map是表示始末行号
        first, end = token.map
        if token.type == "heading_open":
            if first > start:
                yield start, first, [title for _, title in stack], blocks
            # 获取当前嵌套层级
            level = int(token.tag[1:])
            while stack and stack[-1][0] >= level:
                stack.pop()     # 大于等于的出栈
            stack.append((level, tokens[i + 1].content))
            start, blocks = first, {}
        # 同一行的 inline 不覆盖外层结构。保留块边界和拆分后需要补充的上下文。
        blocks.setdefault(first, (end, token.type, token.info.strip()))
    yield start, size, [title for _, title in stack], blocks


def _ranges(lines, clean, first, stop, blocks, context):
    """根据 Token 预算确定分块范围，超长合并、局部重叠。
    Args:
        lines	全部原始文档行
        clean	清洗后的文档行
        first, stop  章节的始末行
        blocks	Markdown 结构边界
        context	已构建的章节上下文前缀
    """
    start = first
    continuation = ""
    while start < stop:
        if not lines[start].strip():
            start += 1
            continue
        prefix = context + continuation
        end = start

        while end < stop:
            # 1.优先合并完整的 Markdown 块
            limit, kind, info = blocks.get(end, (end + 1, "", ""))
            limit = min(limit, stop)

            # 检查三个限制
            if limit - start > MAX_LINES:
                break

            candidate = "\n".join(lines[start:limit])
            if len(candidate) > MAX_CHARS:
                break

            size = count_tokens(prefix + "\n".join(clean[start:limit]).strip("\n"))
            if size > MAX_TOKENS:
                break

            end = limit
            # 2.判断是不是继续合并
            if size >= TARGET_TOKENS and end < stop:
                # 能容纳很短的尾段时继续合并，避免生成只有几句话的尾块。
                if stop - end <= MAX_LINES:
                    tail = "\n".join(lines[end:stop])
                    if len(tail) <= MAX_CHARS and count_tokens(tail) < MIN_TOKENS:
                        continue
                break

        if end > start:
            yield start, end, prefix
            start, continuation = end, ""
            continue

        # 超长表格保留表头，代码续块保留语言。补充内容不写入原文。
        if kind == "table_open" and not continuation:
            continuation = lines[start][:40] + "\n"
        elif kind == "fence":
            continuation = info[:32] + "\n"

        # 3.超长结构块的特殊处理
        while end < min(limit, start + MAX_LINES):
            candidate = "\n".join(lines[start : end + 1])
            if (
                len(candidate) > MAX_CHARS
                or count_tokens(prefix + "\n".join(clean[start : end + 1]).strip("\n")) > MAX_TOKENS
            ):
                break
            end += 1
        yield start, end, prefix

        # 局部重叠与上下文补充
        next_start = max(start + 1, end)
        if next_start < limit:
            # 仅在长块内部重叠，并保证每次至少前进一行。
            while kind != "table_open" and next_start > start + 1:
                overlap = "\n".join(lines[next_start - 1 : end])
                if count_tokens(overlap) > OVERLAP_TOKENS:
                    break
                next_start -= 1
            blocks[next_start] = (limit, kind, info)
        else:
            continuation = ""
        start = next_start


def chunk_markdown(repository_id: UUID, commit_sha: str, path: str, text: str):
    """ 负责将一整份 Markdown 文档拆分为多个能够独立检索的片段。"""
    lines = source_lines(text)
    clean = lines.copy()    # 准备原始文本和清洗副本。
    chunks, skipped = [], []

    for first, stop, headings, blocks in _sections("\n".join(lines), len(lines)):   # 逐个处理 Markdown 章节。
        # 清洗当前章节。
        clean_lines(lines, clean, blocks, headings)
        # 根据条件去除通用的根标题。
        titles = headings[1:] if len(headings) > 1 and lines[0].startswith("# ") else headings
        # 保留最近两级标题作为检索上下文。
        context = " > ".join(titles[-2:]) + "\n" if titles else ""
        # 非根 README 文档补充文件路径
        if path != "README.md":
            context = path + "\n" + context
        # 前缀过长时，保留最后的40个字符
        if len(context) > 512 or count_tokens(context) > 128:
            context = context[-40:]

        # _ranges 会添加续块的临时边界。入库只保留原始边界，避免把半段代码当作独立段落。
        for start, end, prefix in _ranges(lines, clean, first, stop, blocks.copy(), context):
            if end == start:
                skipped.append({"path": path, "line": start + 1, "reason": "LINE_TOO_LONG"})
                continue
            while not lines[end - 1].strip():
                end -= 1
            content = "\n".join(lines[start:end])   # 原始正文
            body = "\n".join(clean[start:end])
            # 纯标题在后续片段的 heading_path 中已有记录，不单独向量化。
            if not body.strip():
                continue

            # 保留超出片段的结束位置，压缩器据此识别未闭合的代码、表格等结构。
            layout = [
                (i - start, blocks[i][0] - start, blocks[i][1])
                for i in range(start, end) if i in blocks
            ]
            chunks.append(
                DocumentChunk(
                    repository_id=repository_id,
                    commit_sha=commit_sha,
                    path=path,
                    heading_path=headings,
                    start_line=start + 1,
                    end_line=end,
                    content=content,
                    content_hash=sha256(content.encode()).hexdigest(),
                    prefix=prefix,
                    body=body,
                    layout=layout,
                    token_count=count_tokens(prefix + body.strip("\n")),
                    index_version=INDEX_VERSION,
                )
            )
    return chunks, skipped

"""只清洗检索副本,把装饰性噪音抹掉（或置空），让后续建索引/关键词检索不被干扰，同时保留原始行的下标。"""

import re
from urllib.parse import unquote

IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\n]+)\)")
NAV = re.compile(r"\s*(?:[-*+] |\d+\. )?\[(?:back to top|返回顶部)\]\(#[^)]*\)\s*", re.I)
TOC = {"目录", "contents", "table of contents"}


def image_label(match):
    """ 把图片/徽章转成可读文本"""
    label, url = match.groups()
    if "shields.io/badge/" in url:
        # 静态徽章可能是版本信息的唯一来源，去掉颜色与样式。
        badge = unquote(url.split("/badge/", 1)[1].split("?")[0]).rsplit("-", 1)[0]
        # 解码后的换行会破坏行号映射，NUL 也不能写入 PostgreSQL 的文本列。
        return re.sub(r"[-\r\n\x00]", " ", badge)
    return label


def clean_lines(lines, clean, blocks, headings):
    """ 按块类型做有选择的清洗"""
    for start, (end, kind, _) in blocks.items():
        if kind in {"heading_open", "hr"}:
            clean[start:end] = [""] * (end - start)
        elif kind in {"paragraph_open", "html_block", "bullet_list_open", "ordered_list_open"}:
            for i in range(start, end):
                line = lines[i]
                if NAV.fullmatch(line) or (
                    headings
                    and headings[-1].lower() in TOC
                    and re.fullmatch(r"\s*[-*+] \[[^]]+\]\(#[^)]+\)\s*", line)
                ):
                    clean[i] = ""
                elif kind == "html_block":
                    clean[i] = re.sub(r"</?(?:p|div|span|center|br)\b[^>]*>", "", line, flags=re.I)
                elif "`" not in line and line.lstrip().startswith("!["):
                    clean[i] = IMAGE.sub(image_label, line)

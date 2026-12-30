"""对现场材料和公开报告做基础脱敏。提交前仍应由用户移除敏感内容。"""

import re

# 保留任务标识、进程号等排障信息，遮蔽常见请求头、配置项和连接串中的凭证。
_CREDENTIALS = re.compile(
    r"""(?ix)
    (?<![a-z0-9_])(?:authorization|proxy-authorization|cookie|set-cookie)\s*["']?\s*[:=][^\r\n]+
    | (?<![a-z0-9_])(?:[a-z0-9_-]*[_-])?(?:api[ _-]?key|password|passwd|pwd|secret|token|access[ _-]?key)
      ["']?[ \t]*[:=][ \t]*(?:"[^"\n]*"|'[^'\n]*'|\S+)
    | \b(?:bearer|basic)\s+[a-z0-9._~+/=-]+
    | \b[a-z][a-z0-9+.-]*://[^/\s@]+@[^\s]+
    | \b(?:sk-|gh[pousr]_|github_pat_)[a-z0-9_-]{12,}
    | -----BEGIN[ A-Z]*PRIVATE\ KEY-----[\s\S]*?(?:-----END[ A-Z]*PRIVATE\ KEY-----|\Z)
    """
)


def redact(text: str) -> str:
    return _CREDENTIALS.sub("[已脱敏]", text)

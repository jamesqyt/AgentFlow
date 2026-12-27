"""本地 Compose 初始化任务。只在专用卷中保存随机凭证，不打印密钥。"""

import os
import secrets
from pathlib import Path

import psycopg2


def secret(name: str) -> str:
    path = Path("/run/agentflow") / name
    if not path.exists():
        path.write_text(secrets.token_hex(32))
    return path.read_text().strip()


def main():
    os.umask(0o077)
    secret("token")
    password = secret("password")
    # 只用初始化容器的数据库连接创建读者账号。服务端不接触管理员密码。
    with psycopg2.connect(os.environ["DATABASE_URL"]) as db, db.cursor() as cursor:
        cursor.execute("SELECT 1 FROM pg_roles WHERE rolname = 'agentflow_mcp_reader'")
        if not cursor.fetchone():
            cursor.execute("CREATE ROLE agentflow_mcp_reader LOGIN PASSWORD %s", (password,))
        else:
            # 重新生成凭证卷后，已存在的专用账号也要同步新密码。
            cursor.execute("ALTER ROLE agentflow_mcp_reader PASSWORD %s", (password,))
        cursor.execute("GRANT USAGE ON SCHEMA public TO agentflow_mcp_reader")
        cursor.execute("GRANT SELECT (id, url) ON repositories TO agentflow_mcp_reader")
        cursor.execute("GRANT SELECT (repository_id, commit_sha) ON repository_snapshots "
                       "TO agentflow_mcp_reader")
        # 文档检索只读取已发布的索引和片段，索引构建仍由 Worker 负责。
        cursor.execute("GRANT SELECT ON document_indexes, document_chunks TO agentflow_mcp_reader")


if __name__ == "__main__":
    main()

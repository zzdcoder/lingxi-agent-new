"""为 `uploaded_files` 补充图片相关列（§42）

## 为什么需要这个脚本

`models/file_model.py` 的 `UploadedFile` 新增了 `user_id`、`width`、`height`、
`content_hash`、`quality`、`format` 六列，但本仓只有 `Base.metadata.create_all`，
它**只创建缺失的表，不会修改既有表**，也没有引入 alembic。因此新列必须手工 DDL，
否则图片上传在 `commit` 阶段直接失败：

    pymysql.err.OperationalError: (1054, "Unknown column 'user_id' in 'field list'")

## 行为

幂等：先查 `information_schema.columns`，只对缺失的列执行 `ALTER TABLE ADD COLUMN`，
已存在的列跳过，可重复执行。不删列、不改列、不动数据。

运行：.venv/Scripts/python.exe scripts/migrate_uploaded_files_image_columns.py
"""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlalchemy import text  # noqa: E402
from sqlalchemy.ext.asyncio import create_async_engine  # noqa: E402

from core.database import get_database_url  # noqa: E402

TABLE = "uploaded_files"

# 列名 → DDL 定义（与 models/file_model.py 保持一致）
COLUMNS: dict[str, str] = {
    "user_id": "VARCHAR(36) NULL COMMENT '附件所有者（归属校验用）'",
    "width": "INT NULL COMMENT '图片宽度（像素）'",
    "height": "INT NULL COMMENT '图片高度（像素）'",
    "content_hash": "VARCHAR(64) NULL COMMENT '文件内容 SHA-256'",
    "quality": "INT NULL COMMENT '图片重编码质量'",
    "format": "VARCHAR(16) NULL COMMENT '图片格式'",
}


async def main() -> None:
    engine = create_async_engine(get_database_url())
    try:
        async with engine.begin() as conn:
            # ---------- 1. 表是否存在 ----------
            exists = await conn.scalar(
                text(
                    "SELECT COUNT(*) FROM information_schema.tables "
                    "WHERE table_schema = DATABASE() AND table_name = :t"
                ),
                {"t": TABLE},
            )
            if not exists:
                print(f"[skip] 表 {TABLE} 不存在，请先启动应用让 create_all 建表")
                return

            # ---------- 2. 现有列 ----------
            result = await conn.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = DATABASE() AND table_name = :t"
                ),
                {"t": TABLE},
            )
            existing = {str(row[0]).lower() for row in result}

            # ---------- 3. 只补缺失列 ----------
            missing = [(name, ddl) for name, ddl in COLUMNS.items() if name not in existing]
            if not missing:
                print(f"[ok] {TABLE} 已包含全部列，无需变更")
                return
            for name, ddl in missing:
                await conn.execute(text(f"ALTER TABLE `{TABLE}` ADD COLUMN `{name}` {ddl}"))
                print(f"[add] {TABLE}.{name}")
            print(f"[done] 新增 {len(missing)} 列：{', '.join(n for n, _ in missing)}")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())

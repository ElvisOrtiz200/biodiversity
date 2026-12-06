import sqlite3
from pathlib import Path

import config

con = sqlite3.connect(config.DB_PATH)
sqls = [r[0] for r in con.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL")]
out = config.DATA_DIR / "schema.sql"
out.write_text("\n\n".join(sqls) + "\n", encoding="utf-8")
print("wrote", out)

from __future__ import annotations

try:
    from langchain_chroma import Chroma  # type: ignore
except Exception:
    from langchain_community.vectorstores import Chroma  # type: ignore


__all__ = ["Chroma"]

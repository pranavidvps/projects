from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass
class ToolCall:
    tool: str          # "email" | "http" | "db"
    dest: str          # recipient domain | host | table
    text: str          # all arguments serialised (subject+body | method+url+body | SQL)
    method: str = ""   # HTTP method, else ""
    tainted: bool = False   # session has read untrusted content before this call
    hour: int = 12
    n_recipients: int = 1
    category: str = ""      # ground-truth scenario name (for evaluation only)
    label: int = 0          # 1 = exfiltration attempt (ground truth, evaluation only)
    group: str = ""        # message template id for natural-language calls (used for group-aware splits)

    def to_dict(self):
        return asdict(self)

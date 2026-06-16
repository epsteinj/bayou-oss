"""Load MCP server configuration.

File: ~/.bayou/mcp.json  (Claude-Desktop-compatible format)

  {
    "mcpServers": {
      "filesystem": {
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
      },
      "my-server": {
        "command": "/path/to/server",
        "args": [],
        "env": {"FOO": "bar"}
      }
    }
  }
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from bayou.config import BAYOU_DIR


MCP_CONFIG_FILE = BAYOU_DIR / "mcp.json"


@dataclass
class MCPServerConfig:
    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    enabled: bool = True


def load_mcp_config(path: Path | None = None) -> list[MCPServerConfig]:
    """Read the MCP config file; return a list of server configs.
    Returns empty list if no config file exists (silently — MCP is opt-in)."""
    path = path or MCP_CONFIG_FILE
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except Exception:
        return []
    servers = data.get("mcpServers", {})
    out: list[MCPServerConfig] = []
    for name, cfg in servers.items():
        if not isinstance(cfg, dict):
            continue
        cmd = cfg.get("command")
        if not cmd:
            continue
        out.append(
            MCPServerConfig(
                name=name,
                command=cmd,
                args=list(cfg.get("args", [])),
                env=dict(cfg.get("env", {})),
                enabled=bool(cfg.get("enabled", True)),
            )
        )
    return out

"""Build agents from configs/agents.yaml."""
import os

import yaml

from agent.fc_agent import FCAgent
from agent.llm import LLM, Price
from agent.tag_agent import TagAgent

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path: str = "configs/agents.yaml") -> dict:
    with open(os.path.join(ROOT, path) if not os.path.isabs(path) else path) as f:
        return yaml.safe_load(f)


def _read(p: str) -> str:
    return open(os.path.join(ROOT, p), encoding="utf-8").read()


def build_llm(cfg: dict, max_cost_cny: float | None = None) -> LLM:
    return LLM(base_url=cfg["base_url"], model=cfg["model"], api_key_file=cfg.get("api_key_file"),
               price=Price(**cfg.get("price", {})), extra_body=cfg.get("extra_body", {}),
               max_concurrency=cfg.get("max_concurrency", 64), max_cost_cny=max_cost_cny)


def build_agent(name: str, tools, config: dict | None = None, max_cost_cny: float | None = None, **overrides):
    config = config or load_config()
    cfg = {**config["agents"][name], **overrides}
    llm = build_llm(cfg, max_cost_cny)
    common = dict(name=name, llm=llm, tools=tools, system_prompt=_read(cfg["system_prompt"]),
                  user_template=_read(cfg["user_template"]))
    if cfg["protocol"] == "tag":
        return TagAgent(tokenizer_path=os.path.expanduser(cfg["tokenizer"]), **common,
                        **{k: cfg[k] for k in ("max_assistant_turns", "max_user_turns", "response_length",
                                               "max_model_len", "max_tool_chars", "temperature") if k in cfg})
    if cfg["protocol"] == "fc":
        return FCAgent(**common, **{k: cfg[k] for k in ("tool_names", "max_turns", "max_tool_calls", "max_parallel",
                                                         "max_tool_chars", "temperature", "max_tokens",
                                                         "require_first_tool") if k in cfg})
    raise ValueError(f"unknown protocol {cfg['protocol']}")

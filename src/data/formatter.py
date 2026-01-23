# 统一messages schema


from typing import Any, Dict, List, Optional


def _safe_format(tpl: str, record: Dict[str, Any]) -> Optional[str]:
    try:
        return tpl.format(**record)
    except KeyError:
        return None


def format_to_messages(
    record: Dict[str, Any],
    task: str,
    templates_cfg: Dict[str, Any],
    add_system_prompt: bool,
    system_prompt: str,
) -> Optional[List[Dict[str, str]]]:
    tcfg = templates_cfg.get(task)
    if not tcfg:
        return None

    instruction = tcfg.get("instruction", "")
    user_format = tcfg.get("user_format", "")
    assistant_format = tcfg.get("assistant_format", "")

    # 把instruction作为user内容的前缀更稳
    user_body = _safe_format(user_format, record)
    assistant_body = _safe_format(assistant_format, record)
    if user_body is None or assistant_body is None:
        return None

    user_content = ""
    if instruction:
        user_content += instruction.strip() + "\n"
    user_content += user_body.strip()

    msgs: List[Dict[str, str]] = []
    if add_system_prompt and system_prompt:
        msgs.append({"role": "system", "content": system_prompt.strip()})
    msgs.append({"role": "user", "content": user_content})
    msgs.append({"role": "assistant", "content": assistant_body.strip()})
    return msgs

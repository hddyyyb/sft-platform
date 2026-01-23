import hashlib
from typing import Any, Dict, List


def _messages_to_text(item: Dict[str, Any]) -> str:
    parts = []
    for m in item.get("messages") or []:
        parts.append(f"{m.get('role','')}:{m.get('content','')}")
    return "\n".join(parts)


def _tokenize(s: str) -> List[str]:
    # 极简：按空白切 + 单字级补充
    s = s.lower()
    toks = s.split()
    # 加一点字符级token提升稳健性
    toks += [ch for ch in s if ch.strip()]
    return toks


def _simhash(tokens: List[str], bits: int = 64) -> int:
    v = [0] * bits
    for t in tokens:
        h = hashlib.md5(t.encode("utf-8")).hexdigest()
        x = int(h, 16)
        for i in range(bits):
            v[i] += 1 if ((x >> i) & 1) else -1
    fp = 0
    for i in range(bits):
        if v[i] >= 0:
            fp |= (1 << i)
    return fp


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class SimhashDeduper:
    def __init__(self, bits: int = 64, hamming_threshold: int = 3):
        self.bits = bits
        self.hamming_threshold = hamming_threshold

    def dedup(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        kept: List[Dict[str, Any]] = []
        fps: List[int] = []
        for it in items:
            text = _messages_to_text(it)
            fp = _simhash(_tokenize(text), bits=self.bits)
            dup = any(_hamming(fp, old) <= self.hamming_threshold for old in fps)
            if not dup:
                kept.append(it)
                fps.append(fp)
        return kept

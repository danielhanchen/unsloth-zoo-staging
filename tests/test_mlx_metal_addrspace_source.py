# SPDX-License-Identifier: AGPL-3.0-only
import re
from pathlib import Path

_MLX = Path(__file__).resolve().parents[1] / "unsloth_zoo" / "mlx"
_CALL_RE = re.compile(r"get_destination_cooperative_tensor\s*<")
_DECLTYPE_RE = re.compile(r"\bdecltype\s*\(")
_WRAPPED_RE = re.compile(r"\bremove_addrspace_t\s*<\s*$")
_ALIAS_RE = re.compile(r"\busing\s+(\w+)\s*=\s*([^;]+);")
_ALIAS_WRAPPED_RE = re.compile(r"^(?:metal::)?remove_addrspace_t\s*<")


def _split_template_args(arguments: str) -> list[str]:
    parts, start, angle, paren = [], 0, 0, 0
    for i, ch in enumerate(arguments):
        if ch == "<":
            angle += 1
        elif ch == ">" and arguments[i - 1:i] != "-":
            angle -= 1
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
        elif ch == "," and angle == 0 and paren == 0:
            parts.append(arguments[start:i].strip())
            start = i + 1
    parts.append(arguments[start:].strip())
    return parts


def _bare_addrspace_sites(text: str, label: str) -> list[str]:
    bare = []
    aliases: dict[str, list[tuple[int, str, bool]]] = {}
    for match in _ALIAS_RE.finditer(text):
        line_start = text.rfind("\n", 0, match.start()) + 1
        if "//" in text[line_start:match.start()]:
            continue
        alias, rhs = match.group(1), match.group(2).strip()
        is_bare = bool(_DECLTYPE_RE.search(rhs)) and not _ALIAS_WRAPPED_RE.match(rhs)
        aliases.setdefault(alias, []).append((match.start(), rhs, is_bare))
    for match in _CALL_RE.finditer(text):
        depth, end = 1, match.end()
        while depth and end < len(text):
            ch = text[end]
            if ch == "<":
                depth += 1
            elif ch == ">" and text[end - 1] != "-":
                depth -= 1
            end += 1
        arguments = text[match.end():end - (depth == 0)]
        line = text.count("\n", 0, match.start()) + 1
        for use in _DECLTYPE_RE.finditer(arguments):
            if not _WRAPPED_RE.search(arguments[:use.start()]):
                bare.append(f"{label}:{line}: {arguments.strip()}")
        for arg in _split_template_args(arguments):
            if arg in aliases:
                prior = [entry for entry in aliases[arg] if entry[0] < match.start()]
                if prior and prior[-1][2]:
                    bare.append(f"{label}:{line}: alias {arg} = {prior[-1][1]}")
    return bare


def test_cooperative_tensor_operand_types_drop_the_thread_address_space():
    assert _bare_addrspace_sites("op.get_destination_cooperative_tensor<decltype(a), b, float>()", "s")
    assert _bare_addrspace_sites("using a_t = decltype(a);\nop.get_destination_cooperative_tensor<a_t, b, float>()", "s")
    assert not _bare_addrspace_sites(
        "using a_t = metal::remove_addrspace_t<decltype(a)>;\n"
        "op.get_destination_cooperative_tensor<a_t, metal::remove_addrspace_t<decltype(b)>, float>()",
        "s",
    )
    bare = []
    for path in sorted(_MLX.rglob("*.py")):
        label = path.relative_to(_MLX).as_posix()
        bare.extend(_bare_addrspace_sites(path.read_text(encoding = "utf-8"), label))
    assert not bare, "wrap in metal::remove_addrspace_t<...>:\n" + "\n".join(bare)

#!/usr/bin/env python3
"""Check current-plan links, task references, states, and legacy evidence boundary.

This validates planning artifacts, not citations, model correctness or results.
Optional --snapshot PATH checks migration preservation against a local snapshot.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote


PLAN = Path(__file__).resolve().parents[1]
ROOT = PLAN.parents[1]
LEGACY_HASH = "cdaa4a2db12af0baf58d5173cf1572e61bd1e598669d8dac0d80f2e7273bf53c"
FEEDBACK = [
    "段落内容重复", "图片信息量太少",
    "对于轻量级分析，后续要补在真实场景中的测试，实际部署情况",
    "缺少轻量化指标", "题目太长、创新点太多",
    "侧重于轻量级还是超分性能？", "文献逻辑关系", "效率与性能该怎么权衡",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    docs = sorted(PLAN.rglob("*.md"))
    checklist = (PLAN / "毕业论文计划清单.md").read_text()
    rows = re.findall(r"^- \[([ x])\] ([A-H]\d{2}) P[01] (.+)$", checklist, re.M)
    ids = [identifier for _, identifier, _ in rows]
    assert len(ids) == len(set(ids)), "Duplicate task IDs"
    assert set(re.findall(r"^## ([A-H])\.", checklist, re.M)) == set("ABCDEFGH")
    for prefix in "ABCDEFGH":
        numbers = [int(i[1:]) for i in ids if i.startswith(prefix)]
        assert numbers == list(range(1, len(numbers) + 1)), prefix
    for number, original in enumerate(FEEDBACK, 1):
        match = [r for r in rows if r[1] == f"H{number:02}"]
        assert len(match) == 1 and match[0][0] == " "
        assert f"「{original}」" in match[0][2]

    links = 0
    # Training counts alone do not identify a legacy method task. The author
    # authorized proposal/CATANet configuration references on 2026-12-10;
    # preserve the checks for old modules/routes, not a blacklist of numbers.
    legacy_task = re.compile(
        r"\b(?:DPR|PFSA|LMR)\b|HF\s*→|LF\s*→|"
        r"No TAB|Dense CAPA|routing_mode|focus_mode|level_head_split|"
        r"全局原型分支|三级\s*PFSA|三个研究问题|三条研究主线|"
        r"旧模块任务保留|旧倍率微调路线作为历史核验保留"
    )
    for path in docs:
        content = path.read_text()
        assert not legacy_task.search(content), f"Legacy plan text: {path}"
        assert content.count("```") % 2 == 0, path
        assert content.count(r"\[") == content.count(r"\]"), path
        assert content.count(r"\(") == content.count(r"\)"), path
        if path.name != "毕业论文计划清单.md":
            assert not re.search(r"^- \[[ x]\] [A-H]\d{2}\b", content, re.M), path
        for identifier in re.findall(r"(?<![A-Za-z0-9/])([A-H]\d{2})(?![\d/])", content):
            assert identifier in ids, (path, identifier)
        for dest in re.findall(r"\]\(([^)]+)\)", content):
            if "://" in dest or dest.startswith("mailto:"):
                continue
            file_part, _, fragment = dest.partition("#")
            target = path.parent / unquote(file_part) if file_part else path
            assert target.exists(), (path, dest)
            if fragment and target.suffix == ".md":
                body = target.read_text()
                explicit = f'id="{fragment}"' in body
                headings = re.findall(r"^#+\s+(.+)$", body, re.M)
                slugs = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}
                assert explicit or unquote(fragment) in slugs, (path, dest)
            links += 1
    for filename in ("experiment-protocol.md", "task-packets/training-validation-protocol.md"):
        text = (PLAN / filename).read_text()
        assert all(term in text[:300] for term in ("未接受", "未执行", "搁置")), filename
    next_task = PLAN / "task-packets/literature-contribution-evidence.md"
    assert any(state in next_task.read_text()[:200] for state in ("下一项待执行", "状态：执行中", "状态：已完成"))
    assert "literature-contribution-evidence.md" in (PLAN / "下一步执行清单.md").read_text()
    for title in ("阶段式内容路由与渐进交互选择", "粗尺度空间上下文引导的细粒度交互", "综合比较与端侧验证"):
        assert title in checklist and title in (PLAN / "outline.md").read_text(), title
    raw = ROOT / "thesis/archive/legacy-evidence/onnx_probe_20261126.json"
    assert sha(raw) == LEGACY_HASH, "Legacy evidence bytes changed"
    json.loads(raw.read_text())
    assert not list(PLAN.rglob("onnx_probe_*.json")), "Legacy raw evidence remains in active plan"
    print(f"PASS plan: {len(docs)} Markdown files, {links} local links, task references and fences")
    print(f"PASS tasks: {len(rows)} unique tasks, {sum(s == 'x' for s, _, _ in rows)} checked; H01-H08 original text and pending state")
    print("PASS boundaries: R1/R2 chapters, pending protocol, evidence task status, unchanged archived raw evidence")
    if args.snapshot:
        prior = args.snapshot
        saved = json.loads((prior / "protected-hashes.json").read_text())
        for rel, expected in saved.items():
            assert sha(ROOT / rel) == expected, rel
        original = (prior / "plan/方法方案V1.md").read_text().split("## 1.", 1)[1]
        current = (PLAN / "方法方案V1.md").read_text().split("## 1.", 1)[1]
        assert original == current, "V1 technical body changed"
        assert sha(prior / "plan/checks/verify_method_v1.py") == sha(PLAN / "checks/verify_method_v1.py")
        accounted = 0
        for old in (prior / "plan").rglob("*"):
            if not old.is_file():
                continue
            rel = old.relative_to(prior / "plan")
            assert (PLAN / rel).exists() or rel.as_posix() == "evidence/onnx_probe_20261126.json", rel
            accounted += 1
        print(f"PASS migration: {accounted} original plan files accounted for; {len(saved)} protected files unchanged; V1 technical body and rule script unchanged")
    print("PASS planning checks only; no external references, models, training or results verified.")


if __name__ == "__main__":
    main()

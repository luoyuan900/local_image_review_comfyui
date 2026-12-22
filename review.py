import argparse
import glob
import hashlib
import json
import re
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
REVIEW_DIR = Path(__file__).resolve().parent
IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
CLIENT_ID = str(uuid.uuid4())

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_clip(clip_name):
    if not clip_name:
        return None
    te_dir = ROOT / "models" / "text_encoders"
    rel = clip_name.replace("/", "\\")
    if (te_dir / rel).is_file():
        return rel
    base = Path(rel).name
    for p in sorted(te_dir.rglob(base)):
        if p.is_file():
            return str(p.relative_to(te_dir)).replace("/", "\\")
    return None


def extract_source_prompt(path):
    try:
        with Image.open(path) as im:
            raw = im.info.get("prompt")
    except Exception:
        return ""
    if not raw:
        return ""
    try:
        pr = json.loads(raw)
    except Exception:
        return ""
    if not isinstance(pr, dict):
        return ""
    cands = []
    for node in pr.values():
        if not isinstance(node, dict):
            continue
        ct = str(node.get("class_type", ""))
        ins = node.get("inputs") or {}
        for k, v in ins.items():
            if not isinstance(v, str):
                continue
            s = v.strip()
            low = s.lower()
            if len(s) < 6 or "negative" in k.lower():
                continue
            if low.startswith(("you are", "you're", "act as")) or "prompt engineer" in low or "your task is" in low:
                continue
            if ct.startswith("TextEncode") and "negative" not in ct.lower() and k in ("text", "prompt", "positive_prompt"):
                cands.append((3, len(s), s))
            elif ct in ("TextGenerate", "TextGenerateV2") and k == "prompt":
                cands.append((2, len(s), s))
            elif ct.startswith("PrimitiveString") and k in ("value", "string", "text"):
                cands.append((1, len(s), s))
    if not cands:
        return ""
    # 去掉明显像负面提示词的短候选
    filtered = [c for c in cands if not (c[2].lower().startswith(("ugly", "bad ", "worst quality", "low quality", "blurry", "deformed")) and len(c[2]) < 400)]
    if filtered:
        cands = filtered
    cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return cands[0][2]


def to_rgb(im):
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        return bg
    return im.convert("RGB")


def prepare_review_image(src, sha, stage, max_size):
    out_dir = ROOT / "input" / "_review"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{sha[:16]}_{stage}_{int(max_size)}.png"
    dest = out_dir / name
    if not dest.exists():
        with Image.open(src) as im:
            im = to_rgb(im)
            if max(im.size) > max_size:
                im.thumbnail((max_size, max_size), Image.LANCZOS)
            tmp = dest.with_suffix(".tmp.png")
            im.save(tmp, format="PNG")
            tmp.replace(dest)
    return "_review/" + name


def build_graph(stage_cfg, clip_name, image_rel, source_prompt, extra=""):
    prompt = stage_cfg["prompt"].replace("{source_prompt}", source_prompt.strip() or "（无）")
    if extra:
        prompt += extra
    inputs = {
        "clip": ["1", 0],
        "prompt": prompt,
        "images.image1": ["2", 0],
        "max_length": int(stage_cfg["max_length"]),
        "sampling_mode": stage_cfg.get("sampling", "off"),
        "thinking": bool(stage_cfg.get("thinking", False)),
        "use_default_template": True,
        "mtp": stage_cfg.get("mtp", "auto"),
    }
    if stage_cfg.get("system_prompt"):
        inputs["system_prompt"] = stage_cfg["system_prompt"]
    if inputs["sampling_mode"] == "on":
        sp = stage_cfg.get("sampling_params") or {}
        defaults = {"temperature": 0.7, "top_k": 64, "top_p": 0.95, "min_p": 0.05,
                    "repetition_penalty": 1.05, "presence_penalty": 0.0, "seed": 0}
        for k, d in defaults.items():
            inputs[f"sampling_mode.{k}"] = sp.get(k, d)
    return {
        "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "stable_diffusion", "device": "default"}},
        "2": {"class_type": "LoadImage", "inputs": {"image": image_rel}},
        "3": {"class_type": "TextGenerateV2", "inputs": inputs},
        "4": {"class_type": "PreviewAny", "inputs": {"source": ["3", 0]}},
        "5": {"class_type": "PreviewAny", "inputs": {"source": ["3", 1]}},
    }


def output_text(out):
    if not out:
        return ""
    v = out.get("text")
    if isinstance(v, list):
        return str(v[0]) if v else ""
    return "" if v is None else str(v)


def run_generation(server, graph, timeout):
    server = server.rstrip("/")
    r = requests.post(server + "/prompt", json={"prompt": graph, "client_id": CLIENT_ID}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:800]}")
    data = r.json()
    if data.get("node_errors"):
        raise RuntimeError("node_errors: " + json.dumps(data["node_errors"], ensure_ascii=False)[:1200])
    prompt_id = data.get("prompt_id")
    if not prompt_id:
        raise RuntimeError("no prompt_id: " + json.dumps(data, ensure_ascii=False)[:800])
    t0 = time.time()
    while True:
        h = requests.get(f"{server}/history/{prompt_id}", timeout=30).json()
        if prompt_id in h:
            item = h[prompt_id]
            status = item.get("status") or {}
            if status.get("status_str") == "error":
                raise RuntimeError("execution error: " + json.dumps(status.get("messages", []), ensure_ascii=False)[:1200])
            outs = item.get("outputs") or {}
            return output_text(outs.get("4")), output_text(outs.get("5"))
        if time.time() - t0 > timeout:
            raise TimeoutError(f"timeout after {timeout}s (prompt_id={prompt_id})")
        time.sleep(1.0)


def parse_json_object(text):
    if not text:
        return None
    t = text.strip()
    candidates = [m.group(1).strip() for m in re.finditer(r"```(?:json)?\s*(.*?)```", t, re.S)]
    candidates.append(t)
    dec = json.JSONDecoder()
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        for i, ch in enumerate(c):
            if ch == "{":
                try:
                    obj, _ = dec.raw_decode(c[i:])
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    continue
    return None


def looks_like_result(parsed, stage_name):
    if not isinstance(parsed, dict):
        return False
    if stage_name == "精审":
        return any(k in parsed for k in ("overall", "verdict", "scores"))
    return any(k in parsed for k in ("verdict", "hard_fail", "score"))


def stage_key(sha, model, stage_cfg):
    blob = json.dumps({k: stage_cfg.get(k) for k in
                       ("prompt", "system_prompt", "max_length", "thinking", "image_max_size", "sampling")},
                      sort_keys=True, ensure_ascii=False)
    return f"{sha[:16]}|{model}|{hashlib.md5(blob.encode('utf-8')).hexdigest()[:8]}"


def read_jsonl(path):
    records = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except Exception:
                        pass
    return records


def append_jsonl(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_stage(stage_name, cfg, items, cache, jsonl_path, server, timeout, force=False):
    results = {}
    total = len(items)
    for idx, it in enumerate(items, 1):
        key = stage_key(it["sha"], it["model"], cfg)
        if not force and key in cache:
            results[it["sha"]] = cache[key]
            print(f"[{stage_name} {idx}/{total}] {it['name']} -> 缓存命中")
            continue
        t0 = time.time()
        rec = {"key": key, "stage": stage_name, "sha": it["sha"], "name": it["name"],
               "path": str(it["path"]), "source_prompt": it["source_prompt"], "model": it["model"]}
        try:
            graph = build_graph(cfg, it["model"], it["image_rel"], it["source_prompt"])
            text, thinking = run_generation(server, graph, timeout)
            parsed = parse_json_object(text)
            if parsed is not None and not looks_like_result(parsed, stage_name):
                parsed = None
            attempts = 1
            if parsed is None:
                retry_cfg = cfg
                if stage_name == "精审":
                    retry_cfg = {**cfg, "max_length": int(cfg["max_length"]) + 1024}
                graph2 = build_graph(retry_cfg, it["model"], it["image_rel"], it["source_prompt"],
                                     extra="\n\n注意：只输出一个完整、合法的 JSON 对象，不要任何其他文字或代码块。")
                text2, thinking2 = run_generation(server, graph2, timeout)
                parsed = parse_json_object(text2)
                if parsed is not None and not looks_like_result(parsed, stage_name):
                    parsed = None
                attempts = 2
                if text2:
                    text = text2
                if thinking2:
                    thinking = thinking2
            if parsed is not None:
                if stage_name == "精审":
                    parsed = normalize_deep(parsed)
                elif not parsed.get("verdict"):
                    parsed["verdict"] = "pass"
            rec.update({"raw_text": text, "thinking": thinking[:4000], "parsed": parsed,
                        "parse_error": parsed is None, "attempts": attempts})
        except Exception as e:
            rec.update({"error": f"{type(e).__name__}: {e}"})
        rec["elapsed"] = round(time.time() - t0, 1)
        cache[key] = rec
        append_jsonl(jsonl_path, rec)
        results[it["sha"]] = rec
        if rec.get("error"):
            status = "ERROR " + rec["error"][:120]
        elif rec.get("parse_error"):
            status = "parse_error"
        else:
            p = rec["parsed"]
            status = f"verdict={p.get('verdict')} score={p.get('score', p.get('overall'))}"
        print(f"[{stage_name} {idx}/{total}] {it['name']} -> {status} ({rec['elapsed']}s)")
    return results


def as_float(v, default=None):
    try:
        return float(v)
    except Exception:
        return default


SCORE_KEYS = ("prompt_adherence", "face_east_asian", "anatomy_structure", "detail_quality",
              "lighting_atmosphere", "realism", "composition_aesthetics")
SCORE_LABELS = {
    "prompt_adherence": "提示词一致性",
    "face_east_asian": "东亚/中国面孔",
    "anatomy_structure": "人体结构/畸形",
    "detail_quality": "图片质量",
    "lighting_atmosphere": "光影效果",
    "realism": "真实感/反AI味",
    "composition_aesthetics": "构图审美",
}


def normalize_deep(parsed):
    if not isinstance(parsed, dict):
        return parsed
    scores = parsed.get("scores") if isinstance(parsed.get("scores"), dict) else {}
    flat = {k: (scores.get(k) if k in scores else parsed.get(k)) for k in SCORE_KEYS}
    flat = {k: v for k, v in flat.items() if v is not None}
    if flat:
        parsed["scores"] = {**scores, **flat}
    if parsed.get("overall") is None:
        vals = [as_float(v) for v in flat.values()]
        vals = [v for v in vals if v is not None]
        if vals:
            parsed["overall"] = round(sum(vals) / len(vals), 2)
    if not parsed.get("verdict"):
        parsed["verdict"] = "keep"
    # 硬性规则兜底：面孔不符 / 严重躯体畸形（画面无面孔时不适用）
    fc = parsed.get("face_check")
    if isinstance(fc, dict) and fc.get("has_face") is False:
        if isinstance(parsed.get("scores"), dict):
            parsed["scores"].pop("face_east_asian", None)
    elif isinstance(fc, dict) and fc.get("is_east_asian") is False:
        parsed["verdict"] = "drop"
        ov = as_float(parsed.get("overall"))
        if ov is not None:
            parsed["overall"] = round(min(ov, 5.5), 2)
        if isinstance(parsed.get("scores"), dict) and "face_east_asian" in parsed["scores"]:
            parsed["scores"]["face_east_asian"] = min(as_float(parsed["scores"]["face_east_asian"], 4) or 4, 4)
    dc = parsed.get("deformity_check")
    if isinstance(dc, dict) and dc.get("has_major_deformity") is True:
        parsed["verdict"] = "drop"
        ov = as_float(parsed.get("overall"))
        if ov is not None:
            parsed["overall"] = round(min(ov, 4.0), 2)
    return parsed


def md_cell(v):
    return str(v if v is not None else "").replace("|", "\\|").replace("\n", " ").strip()


def make_thumb(src, dest, max_side=360):
    try:
        with Image.open(src) as im:
            im = to_rgb(im)
            im.thumbnail((max_side, max_side), Image.LANCZOS)
            im.save(dest, format="JPEG", quality=82)
        return True
    except Exception:
        return False


def file_uri(path):
    try:
        return Path(path).resolve().as_uri()
    except Exception:
        return ""


def md_image(rel):
    return f"![缩略图]({rel})" if rel else ""


def md_file_link(name, path):
    label = "`" + md_cell(name) + "`"
    uri = file_uri(path)
    return f"[{label}]({uri})" if uri else label


def write_report(run_dir, run_name, items, pre_results, deep_results, models_info, input_desc, prescreen_only=False):
    thumbs_dir = run_dir / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    thumb_rel = {}
    for it in items:
        dest = thumbs_dir / f"{it['sha'][:12]}.jpg"
        if not dest.exists():
            make_thumb(it["path"], dest)
        thumb_rel[it["sha"]] = f"thumbs/{dest.name}" if dest.exists() else ""

    rows = []
    for it in items:
        pre = pre_results.get(it["sha"], {})
        pp = pre.get("parsed") or {}
        hard = pp.get("hard_fail") or []
        rejected = (str(pp.get("verdict", "")).lower() == "reject") or (isinstance(hard, list) and len(hard) > 0)
        deep = deep_results.get(it["sha"])
        if deep and deep.get("parsed"):
            deep = {**deep, "parsed": normalize_deep(deep["parsed"])}
        rows.append({"it": it, "pre": pre, "pp": pp, "rejected": rejected, "deep": deep})

    rejected_rows = [r for r in rows if r["rejected"]]
    survivors = [r for r in rows if not r["rejected"]]
    deep_done = [r for r in survivors if r["deep"] and (r["deep"].get("parsed") is not None)]
    keep_rows = [r for r in deep_done if str(r["deep"]["parsed"].get("verdict", "")).lower() == "keep"]
    drop_rows = [r for r in deep_done if str(r["deep"]["parsed"].get("verdict", "")).lower() != "keep"]
    keep_rows.sort(key=lambda r: as_float(r["deep"]["parsed"].get("overall"), 0) or 0, reverse=True)
    drop_rows.sort(key=lambda r: as_float(r["deep"]["parsed"].get("overall"), 0) or 0, reverse=True)

    overalls = [as_float(r["deep"]["parsed"].get("overall")) for r in deep_done]
    overalls = [x for x in overalls if x is not None]
    avg_overall = f"{sum(overalls) / len(overalls):.2f}" if overalls else "-"

    L = []
    L.append(f"# 图像评审报告 — {run_name}")
    L.append("")
    L.append(f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"- 输入：{input_desc}（共 {len(items)} 张）")
    L.append(f"- 初筛模型：`{models_info['prescreen']}`")
    L.append(f"- 精审模型：`{models_info['deep']}`")
    if models_info.get("deep_note"):
        L.append(f"- 精审模型说明：{models_info['deep_note']}")
    if models_info.get("nsfw_model"):
        L.append(f"- 成人内容精审模型：`{models_info['nsfw_model']}`（按初筛 nsfw 标记分流）")
    L.append("")
    L.append("> 说明：点击文件名或明细里的“原图”可打开原始图片；表格缩略图引用同目录 `thumbs/` 下的 JPG。")
    L.append("")
    L.append("## 总览")
    L.append("")
    L.append("| 指标 | 数值 |")
    L.append("|---|---|")
    L.append(f"| 图片总数 | {len(items)} |")
    L.append(f"| 初筛通过 | {len(survivors)} |")
    L.append(f"| 初筛拦截（硬伤） | {len(rejected_rows)} |")
    L.append(f"| 精审完成 | {len(deep_done)} |")
    L.append(f"| 精审 keep | {len(keep_rows)} |")
    L.append(f"| 精审 drop | {len(drop_rows)} |")
    L.append(f"| 精审平均综合分 | {avg_overall} |")
    L.append("")

    if not prescreen_only:
        L.append("## 精审结果 · 保留（keep）")
        L.append("")
        if keep_rows:
            L.append("| 缩略图 | 文件（点击看原图） | 综合分 | 结论 | 摘要 |")
            L.append("|---|---|---|---|---|")
            for r in keep_rows:
                p = r["deep"]["parsed"]
                th = thumb_rel.get(r["it"]["sha"], "")
                L.append(f"| {md_image(th)} | {md_file_link(r['it']['name'], r['it']['path'])} | {md_cell(p.get('overall'))} | keep | {md_cell(p.get('summary'))} |")
        else:
            L.append("无")
        L.append("")

        L.append("## 精审结果 · 建议淘汰（drop）")
        L.append("")
        if drop_rows:
            L.append("| 缩略图 | 文件（点击看原图） | 综合分 | 结论 | 摘要 |")
            L.append("|---|---|---|---|---|")
            for r in drop_rows:
                p = r["deep"]["parsed"]
                th = thumb_rel.get(r["it"]["sha"], "")
                L.append(f"| {md_image(th)} | {md_file_link(r['it']['name'], r['it']['path'])} | {md_cell(p.get('overall'))} | drop | {md_cell(p.get('summary'))} |")
        else:
            L.append("无")
        L.append("")

    L.append("## 初筛拦截（硬伤）")
    L.append("")
    if rejected_rows:
        L.append("| 缩略图 | 文件（点击看原图） | 初筛分 | 硬伤 | 理由 |")
        L.append("|---|---|---|---|---|")
        for r in rejected_rows:
            th = thumb_rel.get(r["it"]["sha"], "")
            hard = r["pp"].get("hard_fail") or []
            hard_s = "；".join(str(x) for x in hard) if isinstance(hard, list) else str(hard)
            L.append(f"| {md_image(th)} | {md_file_link(r['it']['name'], r['it']['path'])} | {md_cell(r['pp'].get('score'))} | {md_cell(hard_s)} | {md_cell(r['pp'].get('reason'))} |")
    else:
        L.append("无")
    L.append("")

    L.append("## 明细")
    L.append("")
    for r in survivors:
        d = r["deep"]
        name = r["it"]["name"]
        if not d:
            continue
        p = d.get("parsed")
        if p is None:
            L.append(f"### {name}")
            L.append("")
            L.append(f"- 精审解析失败：`{md_cell((d.get('error') or '模型输出不是合法 JSON')[:300])}`")
            L.append("")
            continue
        L.append(f"### {name} — 综合 {p.get('overall')}（{p.get('verdict')}）")
        L.append("")
        uri = file_uri(r["it"]["path"])
        if uri:
            L.append(f"- 原图：[打开原图]({uri})")
        scores = p.get("scores") if isinstance(p.get("scores"), dict) else {}
        if scores:
            parts = []
            for k in SCORE_KEYS:
                if k in scores:
                    v = scores[k]
                    parts.append(f"{SCORE_LABELS.get(k, k)} {'—' if v is None else v}")
            for k, v in scores.items():
                if k not in SCORE_KEYS:
                    parts.append(f"{k} {'—' if v is None else v}")
            L.append("- 分项：" + "；".join(parts))
        fc = p.get("face_check")
        if isinstance(fc, dict):
            if fc.get("has_face") is False:
                state = "无人物面孔（不适用）"
            elif fc.get("is_east_asian") is True:
                state = "是"
            elif fc.get("is_east_asian") is False:
                state = "否"
            else:
                state = "未知"
            L.append(f"- 面孔检查：东亚/中国女性面孔={state}；{md_cell(fc.get('note'))}")
        dc = p.get("deformity_check")
        if isinstance(dc, dict):
            state = "发现严重畸形" if dc.get("has_major_deformity") is True else ("未见严重畸形" if dc.get("has_major_deformity") is False else "未知")
            L.append(f"- 畸形检查：{state}；{md_cell(dc.get('note'))}")
        af = p.get("ai_flavor")
        if isinstance(af, dict):
            L.append(f"- AI 味：{md_cell(af.get('level'))}；{md_cell(af.get('note'))}")
        pp = r["pp"]
        L.append(f"- 初筛：score {pp.get('score')}，nsfw={pp.get('nsfw')}，{md_cell(pp.get('reason'))}")
        strengths = p.get("strengths") or []
        if strengths:
            L.append("- 优点：")
            for s in strengths:
                L.append(f"  - {md_cell(s)}")
        issues = p.get("issues") or []
        if issues:
            L.append("- 问题：")
            for it_issue in issues:
                if isinstance(it_issue, dict):
                    L.append(f"  - [{md_cell(it_issue.get('type'))}] {md_cell(it_issue.get('where'))}：{md_cell(it_issue.get('detail'))}")
                else:
                    L.append(f"  - {md_cell(it_issue)}")
        suggestions = p.get("suggestions") or []
        if suggestions:
            L.append("- 建议：")
            for s in suggestions:
                L.append(f"  - {md_cell(s)}")
        if p.get("summary"):
            L.append(f"- 总评：{md_cell(p.get('summary'))}")
        sp = r["it"]["source_prompt"]
        if sp:
            L.append(f"- 生成提示词：{md_cell(sp[:500])}{'…' if len(sp) > 500 else ''}")
        L.append(f"- 精审模型：`{d.get('model')}`，耗时 {d.get('elapsed')}s")
        L.append("")

    problem_rows = []
    for r in rows:
        pre = r["pre"]
        d = r["deep"]
        if pre.get("error"):
            problem_rows.append((r["it"]["name"], "初筛异常", pre["error"]))
        elif pre.get("parse_error"):
            problem_rows.append((r["it"]["name"], "初筛解析失败", (pre.get("raw_text") or "")[:200]))
        if d and d.get("error"):
            problem_rows.append((r["it"]["name"], "精审异常", d["error"]))
        elif d and d.get("parse_error"):
            problem_rows.append((r["it"]["name"], "精审解析失败", (d.get("raw_text") or "")[:200]))
    if problem_rows:
        L.append("## 异常与解析失败")
        L.append("")
        L.append("| 文件 | 阶段 | 信息 |")
        L.append("|---|---|---|")
        for n, kind, msg in problem_rows:
            L.append(f"| `{md_cell(n)}` | {kind} | {md_cell(msg)} |")
        L.append("")

    report_path = run_dir / "report.md"
    report_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return report_path


def collect_inputs(input_arg):
    p = Path(input_arg)
    if p.is_dir():
        files = sorted([f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS])
        desc = str(p)
    elif p.is_file():
        files = [p]
        desc = str(p)
    else:
        files = sorted([Path(f) for f in glob.glob(input_arg, recursive=True) if Path(f).is_file()])
        desc = input_arg
    return files, desc


def main():
    ap = argparse.ArgumentParser(description="ComfyUI 图像评审最小闭环：初筛 -> 精审 -> MD 报告")
    ap.add_argument("input", help="图片文件、目录或 glob")
    ap.add_argument("--config", default=str(REVIEW_DIR / "config.json"))
    ap.add_argument("--run-name", default="", help="指定运行目录名（同名可断点续跑）")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张，便于试跑")
    ap.add_argument("--server", default="", help="覆盖配置里的 ComfyUI 地址")
    ap.add_argument("--prescreen-only", action="store_true", help="只跑初筛，不跑精审")
    ap.add_argument("--force", action="store_true", help="忽略已有缓存重新评审")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    server = args.server or cfg.get("server", "http://127.0.0.1:8188")
    timeout = int(cfg.get("timeout_sec", 1800))

    try:
        requests.get(server.rstrip("/") + "/system_stats", timeout=5)
    except Exception as e:
        raise SystemExit(f"连不上 ComfyUI（{server}）：{e}")

    pre_cfg = cfg["prescreen"]
    deep_cfg = cfg["deep"]

    pre_model = resolve_clip(pre_cfg["clip_name"])
    if pre_model is None:
        raise SystemExit(f"找不到初筛模型：{pre_cfg['clip_name']}（请确认在 models/text_encoders 下）")
    deep_model = resolve_clip(deep_cfg["clip_name"])
    deep_note = ""
    if deep_model is None:
        fallback = resolve_clip(deep_cfg.get("fallback_clip_name", ""))
        if fallback is None:
            raise SystemExit(f"找不到精审模型 {deep_cfg['clip_name']}，也没有可用的 fallback_clip_name")
        deep_note = f"配置目标 `{deep_cfg['clip_name']}` 未找到，已回退到 `{fallback}`"
        print("[警告] " + deep_note)
        deep_model = fallback
    nsfw_model = resolve_clip(deep_cfg.get("nsfw_clip_name", "")) if deep_cfg.get("nsfw_clip_name") else None

    files, input_desc = collect_inputs(args.input)
    if args.limit > 0:
        files = files[:args.limit]
    if not files:
        raise SystemExit(f"没有找到图片：{args.input}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"{stamp}_{Path(input_desc).stem or 'review'}"
    run_dir = REVIEW_DIR / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    items = []
    for f in files:
        sha = sha256_file(f)
        items.append({"path": f, "name": f.name, "sha": sha, "source_prompt": extract_source_prompt(f)})
    print(f"共 {len(items)} 张图片，运行目录：{run_dir}")
    print(f"初筛模型：{pre_model}")
    print(f"精审模型：{deep_model}")

    pre_jsonl = run_dir / "prescreen.jsonl"
    pre_cache = {r["key"]: r for r in read_jsonl(pre_jsonl)}
    for it in items:
        it["image_rel"] = prepare_review_image(it["path"], it["sha"], "pre", pre_cfg["image_max_size"])
        it["model"] = pre_model
    pre_results = run_stage("初筛", pre_cfg, items, pre_cache, pre_jsonl, server, timeout, args.force)

    deep_results = {}
    if not args.prescreen_only:
        deep_jsonl = run_dir / "deep.jsonl"
        deep_cache = {r["key"]: r for r in read_jsonl(deep_jsonl)}
        survivors = []
        for it in items:
            pre = pre_results.get(it["sha"], {})
            pp = pre.get("parsed") or {}
            hard = pp.get("hard_fail") or []
            rejected = (str(pp.get("verdict", "")).lower() == "reject") or (isinstance(hard, list) and len(hard) > 0)
            if rejected:
                continue
            use_nsfw = bool(pp.get("nsfw")) and nsfw_model is not None
            survivors.append({"it": it, "model": nsfw_model if use_nsfw else deep_model})
        groups = {}
        for s in survivors:
            groups.setdefault(s["model"], []).append(s["it"])
        for model, group_items in groups.items():
            for it in group_items:
                it["model"] = model
                it["image_rel"] = prepare_review_image(it["path"], it["sha"], "deep", deep_cfg["image_max_size"])
            deep_results.update(run_stage("精审", deep_cfg, group_items, deep_cache, deep_jsonl, server, timeout, args.force))

    report_path = write_report(run_dir, run_name, items, pre_results, deep_results,
                               {"prescreen": pre_model, "deep": deep_model, "deep_note": deep_note,
                                "nsfw_model": nsfw_model or ""},
                               input_desc, prescreen_only=args.prescreen_only)
    print(f"报告已生成：{report_path}")


if __name__ == "__main__":
    main()

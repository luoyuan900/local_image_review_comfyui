# ComfyUI 图像评审脚本（review）

用本地 ComfyUI 的视觉大模型对一批图片做两阶段评审：

1. **初筛**：快速判断硬伤（多手多脚/畸形、明显非东亚/中国女性面孔、跑题、画面事故），标记 `nsfw`。
2. **精审**：按收紧后的规则逐项打分（提示词一致性、东亚/中国面孔、人体结构/畸形、图片质量、光影、真实感/反 AI 味、构图），给出 keep/drop、问题与修改建议。
3. **报告**：生成带缩略图和原图链接的 Markdown 报告，保留每张图的 JSONL 原始记录。

脚本通过 ComfyUI 的 HTTP API 驱动原生节点，**不需要安装额外自定义节点**；评审工作流由脚本自动构建（`CLIPLoader → LoadImage → TextGenerateV2 → PreviewAny`）。

---

## 目录结构

```
ComfyUI/
├── models/
│   └── text_encoders/            # 模型放这里（见下文）
├── input/_review/                # 脚本自动生成：缩放后的评审用 PNG 缓存
├── review/
│   ├── review.py                 # 主脚本
│   ├── config.json               # 模型、提示词、参数配置
│   ├── requirements.txt          # 额外 Python 依赖（requests / pillow）
│   ├── README.md
│   └── runs/                     # 每次运行的输出（报告、JSONL、缩略图）
│       └── <run-name>/
│           ├── report.md
│           ├── thumbs/
│           ├── prescreen.jsonl
│           └── deep.jsonl
└── main.py
```

> `review/` 文件夹必须放在 ComfyUI 根目录下（与 `main.py` 同级），脚本用 `review.py` 的上级目录作为 ComfyUI 根目录来定位 `models/`、`input/`、`review/runs/`。

---

## 环境要求

- **ComfyUI**：需支持原生 `TextGenerateV2`、`Gemma 4`、`Qwen3.5` 视觉编码器（本脚本在 ComfyUI **0.49.0** 上测试通过）。不需要额外 custom_nodes。
- **Python**：3.10+。**推荐直接使用 ComfyUI 自带的 venv 环境运行**（例如 Windows 的 `.venv\Scripts\python.exe`、Linux/macOS 的 `.venv/bin/python`）：ComfyUI 的 venv 里通常已经装好了 `requests` 和 `pillow`，可以直接复用，减少冗余安装，也避免和系统 Python 环境不一致。
  - 只有在使用系统 Python 或 ComfyUI venv 缺包时，才需要安装依赖：
    ```bash
    pip install -r review/requirements.txt
    ```
  - 脚本只走 HTTP API，不需要 torch。
- **ComfyUI 服务**：需保持运行并开放 API。配置里的 `server` 默认是 `http://127.0.0.1:8818`；**请改成你自己的 ComfyUI 实际端口**（官方默认是 `8188`，Desktop/启动器可能自定义端口）。
- **硬件**：建议 12GB 显存以上（RTX 3060 12GB 实测可跑），32GB 内存更稳妥。12GB 下 ComfyUI 会在初筛/精审模型之间自动切换；显存更小会频繁 offload 变慢。

---

## 需要下载的模型与放置位置

脚本按**文件名**在 `models/text_encoders/` 下递归查找，因此放在根目录或子目录都可以（下面给的是本机验证过的位置）。

| 用途 | 文件名 | 大小 | 放置位置 | 来源 |
|---|---|---|---|---|
| 初筛（必需） | `gemma4_e4b_it_int8_convrot.safetensors` | 约 8.1GB（7.5GiB） | `ComfyUI/models/text_encoders/gemma4_e4b_it_int8_convrot.safetensors` | Hugging Face: [Comfy-Org/gemma-4](https://huggingface.co/Comfy-Org/gemma-4/tree/main/text_encoders) 的 `text_encoders/` 下 |
| 精审（必需） | `qwen3.5_9b_int8_convrot.safetensors` | 约 9.8GB（9.1GiB） | `ComfyUI/models/text_encoders/qwen/qwen3.5_9b_int8_convrot.safetensors` | Hugging Face: [Comfy-Org/Qwen3.5](https://huggingface.co/Comfy-Org/Qwen3.5/tree/main/text_encoders) 的 `text_encoders/` 下 |
| 精审回退（可选） | `qwen3vl_8b_int8_convrot_heretic.safetensors` | 约 9.4GB（8.7GiB） | `ComfyUI/models/text_encoders/qwen/qwen3vl_8b_int8_convrot_heretic.safetensors` | 社区破限版，用于精审模型缺失时的自动回退；找不到时可不用（见配置说明） |

可选替代（改 `config.json` 的 `deep.clip_name` 即可）：

- `gemma4_e2b_it_int8_convrot.safetensors`（约 4.8GiB，来自 Comfy-Org/gemma-4）：更快、评分更严格，适合低显存或追求速度。
- `qwen3vl_8b_int8_convrot_heretic.safetensors`：破限版，适合成人向/敏感内容精审。

注意事项：

- 必须是 **ComfyUI 单文件 `.safetensors` 文本编码器格式**（含视觉塔/词表），不要放 GGUF 或原始 HuggingFace 多文件目录。
- RTX 30 系（Ampere）优先选 **int8_convrot**；避免 `fp8_scaled` / `nvfp4` 文件（没有原生硬件加速，会变慢甚至无法运行）。
- 下载后无需刷新模型列表，脚本每次直接按文件路径提交；但请确认文件名与 `config.json` 中的 `clip_name` 对应（脚本会按 basename 递归查找，子目录不影响）。
- 如果不用回退模型，把 `config.json` 中 `deep.fallback_clip_name` 留空或保留原样即可——只要精审主模型存在，就不会用到它。

---

## 快速开始

1. 把 `review/` 文件夹放到 ComfyUI 根目录，下载模型放到上面的位置。
2. 启动 ComfyUI（记下端口），例如：
   ```bash
   python main.py --port 8188
   ```
   然后修改 `review/config.json` 里的 `"server": "http://127.0.0.1:8188"`。
3. 依赖：优先直接用 ComfyUI 自带的 venv 运行（一般已包含 `requests`/`pillow`，无需重复安装）；只有缺包时才执行：
   ```bash
   pip install -r review/requirements.txt
   ```
4. 先试跑 2 张（Windows 示例，使用 ComfyUI 自带 venv）：
   ```powershell
   .venv\Scripts\python.exe review\review.py "output/your_folder" --limit 2 --run-name try1
   ```
   Linux/macOS：
   ```bash
   .venv/bin/python review/review.py "output/your_folder" --limit 2 --run-name try1
   ```
5. 打开 `review/runs/try1/report.md` 查看结果。

---

## 命令行用法

```bash
python review/review.py <input> [选项]
```

> 推荐用 ComfyUI 自带 venv 的 Python 执行：Windows 用 `.venv\Scripts\python.exe review\review.py ...`，Linux/macOS 用 `.venv/bin/python review/review.py ...`；如果已激活 venv，直接写 `python` 即可。下面的示例为简洁起见均写成 `python`。

| 参数 | 说明 |
|---|---|
| `input` | 图片文件、目录（递归扫描 png/jpg/jpeg/webp/bmp）或 glob 通配符 |
| `--config PATH` | 配置文件路径，默认 `review/config.json`；可准备多份配置（如 Qwen 精审版、Gemma 精审版） |
| `--run-name NAME` | 指定运行目录名；同名重跑会命中缓存、断点续跑 |
| `--limit N` | 只处理前 N 张，便于试跑 |
| `--server URL` | 临时覆盖配置里的 ComfyUI 地址 |
| `--prescreen-only` | 只跑初筛，不跑精审 |
| `--force` | 忽略已有缓存重新评审 |

示例：

```bash
# 评审整个目录
python review/review.py "output/dragonball" --run-name dragonball_1222

# 只跑初筛（快速筛硬伤 + 打 nsfw 标记）
python review/review.py "output/dragonball" --prescreen-only --run-name quick1

# 强制重评（提示词或规则改动后也可换新 --run-name，不必 --force）
python review/review.py "output/dragonball" --run-name dragonball_1222 --force
```

缓存说明：结果按 `(图片 sha256, 模型, 提示词/参数哈希)` 存入 `runs/<run-name>/*.jsonl`。同一 `--run-name` 重跑会跳过已完成的图；修改 `config.json` 里的提示词或参数会自动失效并重评，不会误用旧结果。

---

## 配置说明（`config.json`）

```jsonc
{
  "server": "http://127.0.0.1:8818",   // ComfyUI 地址，按实际端口修改
  "timeout_sec": 1800,                  // 单张图生成超时（秒）
  "prescreen": {
    "clip_name": "gemma4_e4b_it_int8_convrot.safetensors",
    "image_max_size": 768,              // 送入模型前把长边缩到这个尺寸
    "max_length": 256,                  // 初筛输出很短，256 足够
    "thinking": false,                  // 初筛关闭思考，速度约 2 秒/张
    "mtp": "auto",
    "sampling": "off",                  // 贪心解码，结果更稳定
    "system_prompt": "...",             // 质检员角色与成人向允许声明
    "prompt": "...{source_prompt}..."    // 初筛 rubric，{source_prompt} 会被替换成 PNG 里的生图提示词
  },
  "deep": {
    "clip_name": "qwen\\qwen3.5_9b_int8_convrot.safetensors",
    "fallback_clip_name": "qwen\\qwen3vl_8b_int8_convrot_heretic.safetensors",
    "nsfw_clip_name": "",               // 可选：初筛标 nsfw=true 时改用的精审模型；空=不分流
    "image_max_size": 1280,
    "max_length": 3072,                 // 精审含 thinking，需要留足 token
    "thinking": true,
    "mtp": "auto",
    "sampling": "off",
    "system_prompt": "...",
    "prompt": "...{source_prompt}..."
  }
}
```

要点：

- 提示词里的 JSON 输出协议和硬性扣分规则（非东亚面孔 drop/≤5.5、严重畸形 drop/≤4、无面孔不扣分、AI 味/油腻/死板扣分等）都在 `prompt` 中，可以按自己的标准直接改。
- 脚本还会在代码层兜底：`face_check.is_east_asian=false` 强制 drop 且 overall≤5.5；`deformity_check.has_major_deformity=true` 强制 drop 且 overall≤4；无人物面孔时不参与面孔评分。
- `sampling` 设为 `"on"` 时可在 `sampling_params` 里配 `temperature/top_k/top_p/min_p/repetition_penalty/presence_penalty/seed`。
- 脚本会自动从 PNG 元数据（ComfyUI `SaveImage` 写入的 `prompt` 字段）提取生图提示词，喂给评审做提示词一致性判断；没有元数据时按“（无）”处理。

---

## 输出说明

每次运行生成 `review/runs/<run-name>/`：

- `report.md`：总览统计、keep/drop 表格（缩略图 + 文件名原图链接 + 摘要）、初筛拦截表、每张图明细（分项分、面孔/畸形/AI 味检查、问题与建议、生成提示词）。
- `thumbs/`：360px 缩略图，`report.md` 用相对路径 `thumbs/xxx.jpg` 引用——**分享报告时请连同整个 run 目录一起移动**。
- `prescreen.jsonl` / `deep.jsonl`：每张图的原始模型输出、解析后的 JSON、耗时、错误信息，便于追溯或二次统计。

报告里的“原图”链接是 `file:///...` 绝对路径，指向运行脚本这台机器上的原始图片；如果发给别人看，需要把原图目录也一并提供，或让对方在本地重新运行生成报告。

---

## 常见问题

- **连不上 ComfyUI**：检查 ComfyUI 是否启动、端口是否与 `config.json` 的 `server` 一致（官方默认 8188，Desktop/启动器可能自定义为 8818 等）。
- **提示找不到模型**：确认文件放在 `ComfyUI/models/text_encoders/` 下且文件名与配置一致；脚本按 basename 递归查找，放子目录也行。
- **精审解析失败/输出被截断**：`deep.jsonl` 里看 `raw_text`，把 `deep.max_length` 调大（如 4096），或改用 Gemma 4 系列（输出更短更稳）。
- **显存不足/太慢**：把 `deep.clip_name` 换成 `gemma4_e2b_it_int8_convrot.safetensors`，或降低 `image_max_size`、`max_length`；跑评审时尽量不要同时加载生图模型。
- **报告图片显示不出来**：确认 `report.md` 与 `thumbs/` 在同一目录且未被单独移动；建议用 Typora / VS Code / Obsidian 等支持相对路径图片的 Markdown 查看器打开。
- **初筛漏掉欧美面孔**：当前初筛模型对族裔判断不可靠（只做硬伤/NSFW 快速闸门），面孔不符由精审阶段判定并 drop；如需更严可在初筛后加一步专门的面孔检查。

---

## 分享给别人时

只需要共享：

```
review/review.py
review/config.json
review/requirements.txt
review/README.md
```

对方还需要：

1. 优先使用自己 ComfyUI 自带的 venv 环境运行（一般已包含 `requests`/`pillow`，无需重复安装）；若缺包，再执行 `pip install -r review/requirements.txt`；
2. 启动自己的 ComfyUI，并把 `config.json` 里的 `server` 改成自己的端口；
3. 按上表下载两个必需模型放到自己的 `models/text_encoders/`；
4. 如不需要回退模型，可忽略 `fallback_clip_name`；如不使用成人向内容，可自行调整 `system_prompt`/`prompt` 里的规则。

`review/runs/` 和 `input/_review/` 是运行产物/缓存，不必共享。

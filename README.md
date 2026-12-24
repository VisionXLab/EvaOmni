<div align="center">

[English](README.md) | [简体中文](README_zh.md)

# EvaOmni : An Evidence-Grounded Benchmark for Audio-Visual Reasoning

<a href="https://scholar.google.com/citations?user=zBM8_XkAAAAJ&amp;hl=zh-CN">Xiaoxing Hu</a><sup>†</sup>, <a href="https://openreview.net/profile?id=~Wenxi_Yao1">Wenxi Yao</a><sup>&#42;</sup>, <a href="https://openreview.net/profile?id=~Chaoyuan_Shi1">Chaoyuan Shi</a><sup>&#42;</sup>, <a href="https://scholar.google.com/citations?user=GA0gV5cAAAAJ&amp;hl=zh-CN">Ziqi Ye</a><sup>&#42;</sup>, <a href="https://openreview.net/profile?id=~Xiaorong_Guo1">Xiaorong Guo</a>, <a href="https://openreview.net/profile?id=~Peixuan_Li3">Peixuan Li</a>, <a href="https://openreview.net/profile?id=~Zhuoran_Sun2">Zhuoran Sun</a>, <a href="https://cuzyoung.github.io/ZiyangGong.github.io/">Ziyang Gong</a>, <a href="https://zzppppy.github.io/">Peiyuan Zhang</a>, <a href="https://openreview.net/profile?id=~Mingxin_Liu3">Mingxin Liu</a>, <a href="https://openreview.net/profile?id=~Shuran_Ma1">Shuran Ma</a>, <a href="https://scholar.google.com/citations?user=GcgqbCUAAAAJ&amp;hl=zh-CN">Hongbo Liu</a>, <a href="https://openreview.net/profile?id=~Xiaomin_Yu1">Xiaomin Yu</a>, <a href="https://t1ans1r.github.io/">Yu Tian</a>, <a href="https://scholar.google.com.hk/citations?user=CX-o0V4AAAAJ&amp;hl=zh-CN">Wentao Wang</a>, <a href="https://github.com/jayyoung0802">Zhenjie Yang</a>, <a href="https://lwpyh.github.io/">Jian Hu</a>, <a href="https://shenyunhang.github.io/">Yunhang Shen</a>, <a href="https://scholar.google.com/citations?user=LV8ejn8AAAAJ&amp;hl=zh-CN">Haoyu Cao</a>, and <a href="https://yangxue.site/">Xue Yang</a><sup>✉</sup>

<sup>†</sup> Project Lead · <sup>&#42;</sup> Core Contributions · <sup>✉</sup> Corresponding Author

<p>
  <a href="https://modelscope.cn/datasets/VisionXLab/EvaOmni-Dataset"><img src="https://img.shields.io/badge/ModelScope-Dataset-624AFF?style=flat" alt="ModelScope Dataset"></a>
  <a href="https://huggingface.co/datasets/VisionXLab/EvaOmni-Dataset"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=flat&logo=huggingface" alt="Hugging Face Dataset"></a>
  <a href="https://arxiv.org/pdf/2610.28444"><img src="https://img.shields.io/badge/arXiv-2610.28444-B31B1B?style=flat&logo=arxiv&logoColor=white" alt="arXiv: 2610.28444"></a>
  <a href="https://xiaoxing2001.github.io/EvaOmni.github.io/"><img src="https://img.shields.io/badge/Project-Homepage-007EC6?style=flat" alt="Project Homepage"></a>
</p>

**If EvaOmni is useful for your research, please consider starring this repository and citing our work! ⭐⭐⭐**

</div>

## 📖 Motivation & Overview

EvaOmni is an evidence-grounded benchmark for evaluating audio-visual reasoning in omni-modal large language models. Existing multiple-choice benchmarks often score only whether a model selects the correct option. A model can therefore obtain credit from textual, logical, or single-modality shortcuts without identifying the evidence that supports its answer. EvaOmni requires a model to return both an answer and timestamped audio and visual evidence. The benchmark reports answer accuracy together with evidence coverage and temporal grounding, making it possible to measure whether a correct answer is supported by the relevant moments in both modalities.

<p align="center">
  <img src="assets/shortcut.png" width="100%" alt="Shortcut evaluation across benchmarks and examples of text, audio, and visual shortcuts">
</p>

*Shortcut evaluation across benchmarks, with examples of text-only, audio-only, and visual-only shortcuts.*

## ✨ Highlights

- **Evidence-grounded evaluation:** models predict an answer together with audio and visual evidence intervals.
- **Audio-visual reasoning:** questions are designed to require complementary information from the two modalities.
- **Shortcut screening:** construction includes text-only, audio-only, and visual-only checks.
- **Fine-grained taxonomy:** 1,027 questions from 392 videos cover 15 capabilities across 3 reasoning levels.
- **Grounded metrics:** Coverage Grounded Score (C.G.) measures evidence coverage, while Bottleneck Grounded Score (B.G.) measures the weaker of the two modality-localization scores.
- **Transparent evaluation:** this release includes a runnable metric evaluator, Gemini, MiMo, Qwen3-Omni and Nemotron adapters, a prediction schema, and a worked example.

<p align="center">
  <img src="assets/example.png" width="100%" alt="EvaOmni annotation pipeline and an example with timestamped audio and visual evidence">
</p>

*Annotation pipeline and a grounded question example with timestamped audio and visual evidence.*

## 📊 Benchmark Statistics

| Item | Value |
|---|---:|
| Videos | 392 |
| Question-answer pairs | 1,027 |
| Fine-grained capabilities | 15 |
| Reasoning levels | 3 |
| Video duration | 1–12 minutes |
| Evaluation frame rate | 1.0 FPS |
| Evaluation resolution | 480 pixels on the longer side |

<p align="center">
  <img src="assets/distribution.png" width="100%" alt="Capability taxonomy and distributions of video duration, token length, evidence, and video categories">
</p>

*Capability taxonomy and dataset statistics, including video duration, token length, evidence, and video categories.*

### Capability levels

- **Level 1 — Retrieval and Grounding:** temporal alignment, event binding, and entity binding.
- **Level 2 — Basic Understanding:** causal reasoning, emotional intelligence, intent understanding, atmosphere understanding, implicit event reasoning, semantic disambiguation, temporal understanding, spatial understanding, and conditional counting.
- **Level 3 — Complex Reasoning:** multi-hop reasoning, long-range reasoning, and multi-evidence chains.

## 🔥 Benchmark Performance

The benchmark includes **7 open-weight and 17 proprietary Omni LLMs**. The table below reports Acc., C.G., and B.G. for all three capability levels and overall, including Gemini 4 Neon at the xhigh and medium thinking levels. All values are percentages and higher is better. Within each model group, **bold** indicates the best results and <ins>underlining</ins> indicates the second-best results.

<table>
  <thead>
    <tr>
      <th rowspan="2">Model</th>
      <th colspan="3">Level 1 R.&amp;G.</th>
      <th colspan="3">Level 2 B.U.</th>
      <th colspan="3">Level 3 C.R.</th>
      <th colspan="3">Overall</th>
    </tr>
    <tr><th>Acc.</th><th>C.G.</th><th>B.G.</th><th>Acc.</th><th>C.G.</th><th>B.G.</th><th>Acc.</th><th>C.G.</th><th>B.G.</th><th>Acc.</th><th>C.G.</th><th>B.G.</th></tr>
  </thead>
  <tbody>
    <tr><th colspan="13">Open-Weight Omni LLMs</th></tr>
    <tr><td>Qwen2.5-Omni-7B</td><td align="right">16.6</td><td align="right">1.2</td><td align="right">0.6</td><td align="right">17.4</td><td align="right">0.5</td><td align="right">0.0</td><td align="right">13.7</td><td align="right">0.3</td><td align="right">0.0</td><td align="right">16.4</td><td align="right">0.8</td><td align="right">0.3</td></tr>
    <tr><td>Qwen3-Omni-Instruct-30B-A3B</td><td align="right">28.6</td><td align="right">5.1</td><td align="right">0.6</td><td align="right">22.4</td><td align="right">3.4</td><td align="right">0.4</td><td align="right">22.2</td><td align="right">2.4</td><td align="right">0.1</td><td align="right">25.2</td><td align="right">4.0</td><td align="right">0.4</td></tr>
    <tr><td>Qwen3-Omni-Thinking-30B-A3B</td><td align="right">26.3</td><td align="right">11.4</td><td align="right">4.8</td><td align="right">24.4</td><td align="right">6.2</td><td align="right">1.2</td><td align="right">21.6</td><td align="right">4.1</td><td align="right">0.6</td><td align="right">24.8</td><td align="right">8.3</td><td align="right">2.8</td></tr>
    <tr><td>Nemotron3-Nano-Omni-30B-A3B</td><td align="right">30.7</td><td align="right">15.0</td><td align="right">5.3</td><td align="right">22.1</td><td align="right">13.1</td><td align="right">3.9</td><td align="right">10.5</td><td align="right">4.7</td><td align="right">0.7</td><td align="right">24.2</td><td align="right">12.6</td><td align="right">4.0</td></tr>
    <tr><td>MiMo-V2.5-310B-A15B</td><td align="right"><strong>65.4</strong></td><td align="right"><strong>61.3</strong></td><td align="right"><strong>30.8</strong></td><td align="right"><strong>52.3</strong></td><td align="right"><strong>42.3</strong></td><td align="right"><strong>15.1</strong></td><td align="right">45.1</td><td align="right"><strong>29.6</strong></td><td align="right"><strong>6.7</strong></td><td align="right"><strong>56.8</strong></td><td align="right"><strong>48.4</strong></td><td align="right"><strong>20.5</strong></td></tr>
    <tr><td>MiMo-V2.6-Flash-310B-A15B</td><td align="right"><ins>61.3</ins></td><td align="right"><ins>55.3</ins></td><td align="right"><ins>29.0</ins></td><td align="right"><ins>48.6</ins></td><td align="right"><ins>41.4</ins></td><td align="right"><ins>14.5</ins></td><td align="right"><ins>45.8</ins></td><td align="right"><ins>28.6</ins></td><td align="right"><ins>5.9</ins></td><td align="right"><ins>53.6</ins></td><td align="right"><ins>45.3</ins></td><td align="right"><ins>19.3</ins></td></tr>
    <tr><td>MiMo-V2.6-Pro-1T-A42B</td><td align="right">60.1</td><td align="right">51.3</td><td align="right">28.8</td><td align="right">44.3</td><td align="right">35.2</td><td align="right">12.0</td><td align="right"><strong>49.7</strong></td><td align="right">26.6</td><td align="right">5.0</td><td align="right">51.8</td><td align="right">40.7</td><td align="right">18.1</td></tr>
    <tr><th colspan="13">Proprietary Omni LLMs</th></tr>
    <tr><td>Doubao-Seed-2.0-Lite</td><td align="right">54.1</td><td align="right">36.4</td><td align="right">10.8</td><td align="right">54.1</td><td align="right">36.1</td><td align="right">11.7</td><td align="right">62.7</td><td align="right">32.2</td><td align="right">5.9</td><td align="right">55.4</td><td align="right">35.6</td><td align="right">10.4</td></tr>
    <tr><td>Doubao-Seed-2.1-Lite</td><td align="right">78.8</td><td align="right">74.8</td><td align="right">38.0</td><td align="right">67.0</td><td align="right">61.5</td><td align="right">22.6</td><td align="right">59.5</td><td align="right">42.7</td><td align="right">9.4</td><td align="right">70.9</td><td align="right">64.3</td><td align="right">27.2</td></tr>
    <tr><td>Qwen3.5-Omni-Flash</td><td align="right">47.5</td><td align="right">41.9</td><td align="right">15.5</td><td align="right">30.9</td><td align="right">24.0</td><td align="right">7.2</td><td align="right">29.4</td><td align="right">15.7</td><td align="right">2.7</td><td align="right">37.7</td><td align="right">30.4</td><td align="right">10.0</td></tr>
    <tr><td>Qwen3.5-Omni-Plus</td><td align="right">58.1</td><td align="right">52.0</td><td align="right">22.1</td><td align="right">42.3</td><td align="right">26.0</td><td align="right">8.6</td><td align="right">42.5</td><td align="right">19.8</td><td align="right">3.3</td><td align="right">49.0</td><td align="right">36.0</td><td align="right">13.5</td></tr>
    <tr><td>Qwen3.8-Omni-Flash</td><td align="right">65.0</td><td align="right">53.6</td><td align="right">19.3</td><td align="right">52.3</td><td align="right">41.4</td><td align="right">11.8</td><td align="right">56.2</td><td align="right">35.9</td><td align="right">7.8</td><td align="right">58.2</td><td align="right">45.7</td><td align="right">14.4</td></tr>
    <tr><td>Gemini2.5-Flash</td><td align="right">59.2</td><td align="right">55.2</td><td align="right">26.7</td><td align="right">39.3</td><td align="right">31.4</td><td align="right">11.8</td><td align="right">41.8</td><td align="right">24.6</td><td align="right">4.0</td><td align="right">48.1</td><td align="right">40.4</td><td align="right">16.9</td></tr>
    <tr><td>Gemini2.5-Flash-Lite</td><td align="right">53.0</td><td align="right">47.2</td><td align="right">22.1</td><td align="right">30.9</td><td align="right">22.4</td><td align="right">8.0</td><td align="right">27.5</td><td align="right">14.8</td><td align="right">2.2</td><td align="right">39.7</td><td align="right">31.8</td><td align="right">13.1</td></tr>
    <tr><td>Gemini2.5-Pro</td><td align="right">76.5</td><td align="right">73.8</td><td align="right">42.3</td><td align="right">65.0</td><td align="right">55.0</td><td align="right">22.5</td><td align="right">72.5</td><td align="right">45.8</td><td align="right">9.4</td><td align="right">71.0</td><td align="right">61.6</td><td align="right">28.9</td></tr>
    <tr><td>Gemini3.1-Flash-Lite</td><td align="right">59.4</td><td align="right">52.8</td><td align="right">24.2</td><td align="right">36.6</td><td align="right">30.7</td><td align="right">10.5</td><td align="right">32.0</td><td align="right">19.0</td><td align="right">3.0</td><td align="right">45.6</td><td align="right">38.3</td><td align="right">15.2</td></tr>
    <tr><td>Gemini3.1-Flash-Lite-Preview</td><td align="right">59.7</td><td align="right">53.6</td><td align="right">25.2</td><td align="right">39.3</td><td align="right">31.1</td><td align="right">10.3</td><td align="right">38.6</td><td align="right">23.2</td><td align="right">3.3</td><td align="right">47.8</td><td align="right">39.4</td><td align="right">15.6</td></tr>
    <tr><td>Gemini3.1-Pro-Preview</td><td align="right">74.7</td><td align="right">72.8</td><td align="right">41.5</td><td align="right">68.6</td><td align="right">59.8</td><td align="right">24.8</td><td align="right">76.5</td><td align="right">48.7</td><td align="right">11.2</td><td align="right">72.3</td><td align="right">63.7</td><td align="right">29.8</td></tr>
    <tr><td>Gemini3.5-Flash</td><td align="right">64.1</td><td align="right">59.4</td><td align="right">28.8</td><td align="right">69.5</td><td align="right">61.4</td><td align="right">27.4</td><td align="right">77.8</td><td align="right">47.8</td><td align="right">11.3</td><td align="right">68.5</td><td align="right">58.6</td><td align="right">25.6</td></tr>
    <tr><td>Gemini3.5-Flash-Lite</td><td align="right">60.6</td><td align="right">55.6</td><td align="right">26.5</td><td align="right">38.2</td><td align="right">27.9</td><td align="right">10.7</td><td align="right">42.5</td><td align="right">24.2</td><td align="right">3.5</td><td align="right">48.3</td><td align="right">39.1</td><td align="right">16.3</td></tr>
    <tr><td>Gemini3.6-Flash</td><td align="right">80.9</td><td align="right">78.0</td><td align="right">44.7</td><td align="right">68.4</td><td align="right">61.3</td><td align="right">26.1</td><td align="right">73.2</td><td align="right">44.2</td><td align="right">10.6</td><td align="right">74.4</td><td align="right">65.8</td><td align="right">31.7</td></tr>
    <tr><td>Gemini3.7-Flash</td><td align="right">85.3</td><td align="right">84.0</td><td align="right">49.1</td><td align="right">73.6</td><td align="right">65.3</td><td align="right">29.2</td><td align="right">79.1</td><td align="right">49.1</td><td align="right">12.3</td><td align="right">79.4</td><td align="right">70.8</td><td align="right">35.1</td></tr>
    <tr><td>Gemini3.8-Flash</td><td align="right">83.4</td><td align="right">81.9</td><td align="right">48.4</td><td align="right">73.9</td><td align="right">63.3</td><td align="right">27.4</td><td align="right">74.5</td><td align="right">43.1</td><td align="right">9.5</td><td align="right">78.0</td><td align="right">68.2</td><td align="right">33.6</td></tr>
    <tr><td>Gemini 4 Neon (xhigh)</td><td align="right"><ins>88.02</ins></td><td align="right"><ins>86.52</ins></td><td align="right"><strong>50.07</strong></td><td align="right"><strong>80.00</strong></td><td align="right"><strong>75.62</strong></td><td align="right"><ins>31.71</ins></td><td align="right"><strong>84.97</strong></td><td align="right"><strong>65.66</strong></td><td align="right"><strong>18.22</strong></td><td align="right"><strong>84.13</strong></td><td align="right"><strong>78.74</strong></td><td align="right"><ins>37.46</ins></td></tr>
    <tr><td>Gemini 4 Neon (medium)</td><td align="right"><strong>88.71</strong></td><td align="right"><strong>86.64</strong></td><td align="right"><ins>50.04</ins></td><td align="right"><ins>79.55</ins></td><td align="right"><ins>75.23</ins></td><td align="right"><strong>32.42</strong></td><td align="right"><ins>83.01</ins></td><td align="right"><ins>61.79</ins></td><td align="right"><ins>17.56</ins></td><td align="right"><ins>83.93</ins></td><td align="right"><ins>78.05</ins></td><td align="right"><strong>37.65</strong></td></tr>
  </tbody>
</table>

In our Gemini 4 Neon tests, the thinking level had little impact on the overall results: xhigh versus medium differs by just 0.20 percentage points in Acc., 0.69 points in C.G., and 0.19 points in B.G. Unless explicitly stated otherwise, all other models were evaluated with their default thinking/reasoning settings, following each provider’s official API documentation. Gemini3.7-Flash achieves 79.4% accuracy but 35.1% B.G. overall, illustrating why answer correctness and evidence localization should be assessed together.

## 📦 Dataset

Our dataset is hosted on Hugging Face and ModelScope respectively. Use either [ModelScope](https://modelscope.cn/datasets/VisionXLab/EvaOmni-Dataset) or [Hugging Face](https://huggingface.co/datasets/VisionXLab/EvaOmni-Dataset):

- [ModelScope: VisionXLab/EvaOmni-Dataset](https://modelscope.cn/datasets/VisionXLab/EvaOmni-Dataset)
- [Hugging Face: VisionXLab/EvaOmni-Dataset](https://huggingface.co/datasets/VisionXLab/EvaOmni-Dataset)

Download command:
```bash
pip install modelscope
modelscope download --dataset VisionXLab/EvaOmni-Dataset --local_dir ./data
```
or

```bash
pip install huggingface_hub
huggingface-cli download --repo-type dataset --resume-download VisionXLab/EvaOmni-Dataset --local-dir ./data

```

> [!NOTE]
> Use **`resized_video`** to reproduce the paper's results, or **`rawvideo`** (original videos) for custom preprocessing.

## 🚀 Quick Start

Clone the repository.

```bash
git clone https://github.com/VisionXLab/EvaOmni.git
cd EvaOmni
```


### 1. Download the dataset

Download the dataset using either command above. The resulting directory structure is:

```text
data/
├── test_file.json
├── rawvideo/
│   ├── 001.mp4
│   ├── 002.mp4
│   └── ...
└── resized_video/
    ├── 001.mp4
    ├── 002.mp4
    └── ...
```

### 2. Choose an adapter and run the evaluation

Each provider has its own adapter under [`scripts/`](scripts/). The API adapters read the same three variables from the environment; nothing is hardcoded and `API_KEY` is never written to the output files. Copy [`.env.example`](.env.example) to `.env` (gitignored) and fill it in, or export the variables in your shell. The local Qwen3-Omni adapter takes a model path instead and needs no credentials.

| Adapter | Protocol | Supported models |
|---|---|---|
| [`scripts/eval_gemini.py`](scripts/eval_gemini.py) | Gemini `generateContent` REST | Gemini family, e.g. `gemini-3.8-flash` |
| [`scripts/eval_mimo.py`](scripts/eval_mimo.py) | OpenAI-compatible chat completions | MiMo family, e.g. `mimo-v2.6-pro`, `mimo-v2.6-flash` |
| [`scripts/eval_qwen3_omni_api.py`](scripts/eval_qwen3_omni_api.py) | DashScope OpenAI-compatible endpoint | `qwen3.8-omni-flash`, `qwen3.5-omni-flash`, `qwen3.5-omni-plus` (media pre-uploaded with [`scripts/upload_qwen_series.py`](scripts/upload_qwen_series.py)) |
| [`scripts/eval_seed.py`](scripts/eval_seed.py) | Ark `responses.create` API | `doubao-seed-2-1-lite-260915`, `doubao-seed-2-0-lite-260428` (media pre-uploaded with [`scripts/upload_seed_series.py`](scripts/upload_seed_series.py)) |
| [`scripts/eval_qwen3omni.py`](scripts/eval_qwen3omni.py) | Local vLLM, offline inference | `Qwen3-Omni-30B-A3B-Instruct`, `Qwen3-Omni-30B-A3B-Thinking` |
| [`scripts/eval_qwen25omni.py`](scripts/eval_qwen25omni.py) | Local transformers, one worker per GPU | `Qwen2.5-Omni-7B` |
| [`scripts/eval_nemotron3omni.py`](scripts/eval_nemotron3omni.py) | Local vLLM, offline inference | `Nemotron-3-Nano-Omni-30B-A3B-Reasoning` |

Common variables for the API adapters:

| Variable | Meaning |
|---|---|
| `BASE_URL` | Endpoint URL. See the per-adapter notes below for the accepted forms. |
| `API_KEY` | Provider API key. Gemini sends it as `Authorization: Bearer`, MiMo via the OpenAI SDK. |
| `MODEL_NAME` | Model identifier passed to the provider. |

> [!NOTE]
> MiMo-v2.5 is no longer served by the API. Use `mimo-v2.6-pro` or `mimo-v2.6-flash`.

#### Gemini family

`BASE_URL` accepts either a prefix, to which the script appends `/${MODEL_NAME}:generateContent`, or a full template containing the `{model}` placeholder, which is used verbatim:

```bash
# 1. Prefix form — the script appends /<model>:generateContent
export BASE_URL="https://<your-host>/v1beta/models"

# 2. Template form — used as-is, for relays whose path differs
export BASE_URL="https://<your-host>/v1beta/models/{model}:generateContent"
```

```bash
export BASE_URL="https://<your-host>/v1beta/models"
export API_KEY="<your-api-key>"
export MODEL_NAME="gemini-3.8-flash"

python scripts/eval_gemini.py \
  --annotation data/test_file.json \
  --video-root data/resized_video \
  --results-dir outputs/gemini \
  --workers 4 \
  --retries 3
```

The script prints the resolved request URL at startup, so a misconfigured relay path is visible before any video is uploaded. The wrapper [`scripts/eval.sh`](scripts/eval.sh) runs the same command and accepts `ANNOTATION_FILE`, `VIDEO_ROOT`, `RESULTS_DIR`, `WORKERS`, `RETRIES`, and `LIMIT` overrides:

```bash
MODEL_NAME="gemini-3.8-flash" bash scripts/eval.sh
```

#### MiMo family

`BASE_URL` is the OpenAI-compatible base, typically ending in `/v1`. Videos are sent inline as base64 data URLs, so no upload step is required.

```bash
export BASE_URL="https://<your-host>/v1"
export API_KEY="<your-api-key>"
export MODEL_NAME="mimo-v2.6-flash"

python scripts/eval_mimo.py \
  --annotation data/test_file.json \
  --video-root data/resized_video \
  --results-dir outputs/mimo \
  --workers 4 \
  --retries 3
```

Swap `MODEL_NAME` for `mimo-v2.6-pro` to evaluate the Pro variant. Use a separate `--results-dir` per model so checkpoints do not mix, or pass `--tag mimo_pro` to keep both runs in one directory. `--fps` controls the sampling rate sent to the provider (default `1.0`, matching the benchmark protocol).

#### Qwen3-Omni API family (DashScope)

Alibaba Cloud's DashScope (Bailian) serves `qwen3.8-omni-flash`, `qwen3.5-omni-flash`, and `qwen3.5-omni-plus` over an OpenAI-compatible endpoint, but it takes video only as a remote URL. So the evaluation runs in two steps: upload the videos once with [`scripts/upload_qwen_series.py`](scripts/upload_qwen_series.py), then point the adapter at the manifest it writes.

The upload script uses DashScope's temporary object storage: each file gets a short-lived policy, is POSTed to the documented endpoint, and receives an `oss://` URL. Three constraints matter. The URL lives **48 hours**, so a stale manifest means uploading again. The upload is **bound to the model** it named, so `--model` must match the model you evaluate. And the adapter must send `X-DashScope-OssResourceResolve: enable` with each request, which it does automatically for `oss://` URLs.

```bash
export DASHSCOPE_API_KEY="<your-api-key>"

# 1. Upload the videos; the manifest is written per file, so an interrupted
#    run loses nothing and --resume skips what already went up.
python scripts/upload_qwen_series.py \
  --model qwen3.5-omni-plus \
  --src data/resized_video \
  --out-dir outputs/uploads \
  --tag videos

# 2. Evaluate against that manifest.
python scripts/eval_qwen3_omni_api.py \
  --model qwen3.5-omni-plus \
  --annotation data/test_file.json \
  --urls outputs/uploads/videos_urls.txt \
  --results-dir outputs/qwen3omni_api \
  --workers 4 \
  --retries 3
```

Swap `--model` for `qwen3.5-omni-flash` or `qwen3.8-omni-flash` — and re-upload with the same `--model`, because objects are bound to it. `--tag` defaults to the model id, so the three models keep separate result files in one results directory. `qwen3.8-omni-flash` reasons before answering; `--reasoning-effort low` asks it to keep that short. The endpoint can be overridden with `--base-url` or `DASHSCOPE_BASE_URL` for a private gateway. `--fps` controls the sampling rate sent to the provider (`<=0` uses the server default).

#### Qwen3-Omni family (local vLLM)

[`scripts/eval_qwen3omni.py`](scripts/eval_qwen3omni.py) runs the checkpoint on GPUs you own instead of calling an API, so it needs no `BASE_URL`, `API_KEY`, or upload step: point `--model-path` at a local directory of the release. Both variants reuse the same prompt, result fields, and resumable checkpoint format as the API adapters, so their numbers are directly comparable.

| Checkpoint | Flag |
|---|---|
| Qwen3-Omni-30B-A3B-Instruct | `--variant instruct` (default) |
| Qwen3-Omni-30B-A3B-Thinking | `--variant thinking` |

vLLM is not in `requirements.txt` because it is platform specific; install it in the environment that owns the GPUs:

```bash
pip install vllm transformers qwen-omni-utils torch
```

Instruct:

```bash
python scripts/eval_qwen3omni.py \
  --model-path /models/Qwen3-Omni-30B-A3B-Instruct \
  --annotation data/test_file.json \
  --video-root data/resized_video \
  --results-dir outputs/qwen3omni \
  --variant instruct
```

Thinking — same command with the other checkpoint and `--variant thinking`:

```bash
python scripts/eval_qwen3omni.py \
  --model-path /models/Qwen3-Omni-30B-A3B-Thinking \
  --annotation data/test_file.json \
  --video-root data/resized_video \
  --results-dir outputs/qwen3omni \
  --variant thinking
```

`--variant thinking` turns reasoning on through the chat template and removes the reasoning trace before the JSON reply is parsed, so a Thinking run produces the same answer-and-evidence records as an Instruct run. Result files are named after the model directory unless `--tag` is passed (`qwen3omni_eval_<tag>.jsonl`), which keeps the two checkpoints from resuming off each other's progress inside a shared results directory.

Videos are decoded at `--fps 1.0` (the benchmark protocol) with the audio track kept; add `--no-audio` for a vision-only run. `--chunk-size` (default `8`) is how many questions are preprocessed and generated per batch, and `--workers` how many processes decode frames and audio. A minute of video at 1 FPS is 60 frames, so lower `--chunk-size` first if the run exhausts memory; `--max-num-seqs` and `--gpu-mem-util` size the engine itself. Every visible GPU is used as a tensor-parallel rank, so set `CUDA_VISIBLE_DEVICES` to limit it.

#### Qwen2.5-Omni-7B (local transformers)

[`scripts/eval_qwen25omni.py`](scripts/eval_qwen25omni.py) loads the checkpoint with `transformers` instead of vLLM and generates one question at a time, so throughput comes from using more GPUs rather than from batching. It sends the checkpoint's own system prompt, then the same benchmark prompt and output format as every other adapter.

```bash
python scripts/eval_qwen25omni.py \
  --model-path /models/Qwen2.5-Omni-7B \
  --annotation data/test_file.json \
  --video-root data/resized_video \
  --results-dir outputs/qwen25omni
```

`--num-gpus N` splits the questions across N shards, runs one worker per shard with its own GPU, and merges the shards into a single result file when they finish. Each shard keeps its own checkpoint, so an interrupted run resumes where it stopped. Without the flag, a single GPU writes the result files directly.

Generation is bounded by `--max-new-tokens` (default `2048`) and uses the `flash_attention_2` kernel; pass `--attn-implementation sdpa` where flash-attn is not installed. `--fps` defaults to `1.0` and the audio track is kept unless `--no-audio` is given.

#### Nemotron-3-Nano-Omni (local vLLM)

[`scripts/eval_nemotron3omni.py`](scripts/eval_nemotron3omni.py) runs `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` the same way, with one difference that matters: this is a reasoning checkpoint, so it writes out its reasoning before the JSON answer, and reasoning is on by default. Pass `--no-thinking` to answer directly. The prompt, result fields and checkpoint format are identical to the other adapters.

```bash
python scripts/eval_nemotron3omni.py \
  --model-path /models/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 \
  --annotation data/test_file.json \
  --video-root data/resized_video \
  --results-dir outputs/nemotron3omni
```

Frames are decoded by the model's own processors rather than by the script, configured with `--fps` (default `2.0`) and `--num-frames` (default `256`); add `--no-audio` to drop the audio track. `--reasoning-budget` caps the reasoning length and defaults to half of `--max-tokens`.

Because the reasoning is where this model spends its tokens, a reply can stop at `--max-tokens` before reaching the JSON. Those records are written with status `truncated`, are never scored, and are retried by the next run, so the summary reports their count separately. Raise `--max-tokens` and rerun the same command to retry them; if the run died from memory pressure instead, lower `--chunk-size` or `--num-frames`.

#### Smoke test

All adapters accept `--limit N` to evaluate only the first N questions. Point the results at a scratch directory so the partial run is not mistaken for a completed checkpoint:

```bash
MODEL_NAME="mimo-v2.6-flash" python scripts/eval_mimo.py --limit 5 --results-dir outputs/smoke
MODEL_NAME="gemini-3.8-flash" python scripts/eval_gemini.py --limit 5 --results-dir outputs/smoke
python scripts/eval_qwen3omni.py --model-path /models/Qwen3-Omni-30B-A3B-Thinking \
  --variant thinking --limit 5 --results-dir outputs/smoke
python scripts/eval_qwen25omni.py --model-path /models/Qwen2.5-Omni-7B \
  --limit 5 --results-dir outputs/smoke
python scripts/eval_nemotron3omni.py --model-path /models/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 \
  --limit 5 --results-dir outputs/smoke
```

`--qa-ids 1,2,3` and `--levels 1,2` select specific questions or reasoning levels instead.

#### Resuming and outputs

All scripts display a live progress view and save each completed result. Rerun the same command to resume: successful questions are skipped and failed questions are retried. Each question is counted once in the summary even if it was attempted several times. Raw responses and human-readable logs are saved in the results directory.

> **TODO:** Adapters for the remaining model families evaluated in the paper (Doubao-Seed and the remaining proprietary endpoints) will be released incrementally.

For provider-specific adapters or an API-free orchestration check, see [`scripts/eval_example.py`](scripts/eval_example.py). The example supports `--mock --limit 8` and writes grounded metric snapshots without making network requests.

## 📚 Citation

```bibtex
@article{hu2026evaomni,
  title={EvaOmni: An Evidence-Grounded Benchmark for Audio-Visual Reasoning},
  author={Hu, Xiaoxing and Yao, Wenxi and Shi, Chaoyuan and Ye, Ziqi and Guo, Xiaorong and Li, Peixuan and Sun, Zhuoran and Gong, Ziyang and Zhang, Peiyuan and Liu, Mingxin and Ma, Shuran and Liu, Hongbo and Yu, Xiaomin and Tian, Yu and Wang, Wentao and Yang, Zhenjie and Hu, Jian and Shen, Yunhang and Cao, Haoyu and Yang, Xue},
  journal={arXiv preprint arXiv:2610.28444},
  year={2026}
}
```

## 📄 License

Repository code is released under the [MIT License](LICENSE). For dataset annotation and media terms, refer to the [dataset hosting pages](https://huggingface.co/datasets/VisionXLab/EvaOmni-Dataset).

## 🙏 Acknowledgements

We thank all the annotators, reviewers, and open-source communities whose work made this benchmark possible. Please open an issue if you find a broken link, an annotation problem, or an evaluation mismatch.

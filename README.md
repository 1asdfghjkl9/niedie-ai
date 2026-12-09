# 🦋 逆蝶AI v12

浏览器内运行真实大语言模型的 AI 对话应用，支持本地大模型 + 手搓神经网络 + 云端大模型 API 三引擎。

> 🎯 **主引擎：云端大模型 API**（v12.8 起设为默认模型，开箱即用，达到豆包级对话质量 + 无限长文本）

## ✨ 云端大模型 API（主引擎，默认启用）

- 接入 OpenAI 兼容接口的真实大模型：**豆包（火山方舟）、DeepSeek、通义千问、OpenAI**
- **默认模型已设为「☁️ 云端大模型 API」**，打开页面即可配置使用
- 左侧选择「☁️ 云端大模型 API」，选服务商预设 → 填 API Key / Base URL / 模型名 → 保存即可对话
- 请求经本地 `server.js` 转发，支持**流式输出**，长文本/写作/推理等能力直接到云端大模型水平
- **清晰的错误诊断**：Key 无效、Base URL 错误、余额不足等情况会返回明确的提示，不再静默降级
- API Key 仅存浏览器 localStorage，不上传到第三方
- 服务商预设：DeepSeek（deepseek-chat）、通义（qwen-plus）、豆包（doubao-1-5-pro-32k）、OpenAI（gpt-4o-mini）

## 🧠 泥巴大模型（离线手搓神经网络，兜底引擎 · v12.9 重点优化）
- **知识库长文本应答**：内置 **67 个主题**的高质量长文本知识库（每条 100-250 字），覆盖人工智能、历史、科学、文学名著、地理、医学、环保、心理学、节日祝福、文学写作、情感陪伴、生活建议等
- **同义词扩展检索（v12.9 新增）**：内置 `SYNONYM_MAP` 同义词表，「电脑」也能命中「计算机」、「伤心」也能命中「难过」，检索命中率大幅提升
- **智能规则引擎（v12.9 新增）**：未命中知识库时，自动处理数学计算（支持中文「加/减/乘/除」）、时间日期查询、天气说明等常见小问题，而非一律返回「超出知识范围」
- **三级响应**：知识库长文本 → 智能规则引擎 → 通用兜底（**告别乱码，离线 100% 可用**）
- 手搓 Transformer（4 层、4 头注意力、35 万参数）保留：负责短回复能力 + 训练演示
- **训练数据破千万（v12.7）**：`SYNTH_SLOTS`（20 类槽位库，1388 值）× `SYNTH_INTENTS`（20 意图域）× `SYNTH_PREFIXES`（10 前缀）× `SYNTH_DUAL_INTENTS`（10 双槽位意图），`countSyntheticData()` 理论总量 **≈ 1129 万条**；训练时按 `maxTrainSamples`（默认 20000）随机采样
- 静态 `TRAINING_DATA` **887 条**（20+ 主题）；词表/训练长度/采样上限可配置、离线训练脚本 `train_offline.mjs`、上下文 512 字

> 💡 定位说明：纯 JS 字符级小模型（35 万参数、CPU 训练）与豆包（千亿参数）差 6-7 个数量级，逐字生成可用长文本在物理上不可行（已三轮实证：loss 卡 5.0 乱码）。因此**主引擎改为云端大模型 API**（无限能力），泥巴大模型作为离线兜底（知识库长文本 + 短回复 + 训练演示）。

## 🚀 使用

### 本地运行（云端 API 主引擎）
```bash
node server.js
```
访问 http://localhost:3000，默认即为「☁️ 云端大模型 API」模式。

> 需要 Node.js 18+（使用了内置的全局 `fetch` 和 Web Streams API）。

### 接入云端大模型
1. 左侧选择「☁️ 云端大模型 API」（默认已选中）
2. 选服务商预设（DeepSeek/通义/豆包/OpenAI），填 API Key
3. 保存后即可对话（流式输出，长文本/写作/推理直达云端大模型水平）

也可通过环境变量配置（优先级低于前端配置）：
```bash
OPENAI_API_KEY=xxx OPENAI_API_BASE=https://api.deepseek.com/v1 OPENAI_MODEL=deepseek-chat node server.js
```

> ⚠️ 云端 API 需要本地运行 `server.js`（API Key 不能暴露在纯静态前端）。若部署在 GitHub Pages，请使用本地大模型或泥巴大模型离线模式。

### 在线访问（无云端 API）
https://1asdfghjkl9.github.io/niedie-ai/

> 纯静态托管无法使用云端 API（无 server.js），此时可用本地大模型（WebLLM）或泥巴大模型离线模式。

### 泥巴大模型离线深度训练（可选）
```bash
node train_offline.mjs 4 pretrained.bin          # 从头训练 4 epoch，导出权重
node train_offline.mjs 6 pretrained.bin old.bin  # 从旧权重继续微调
```
训练完成后浏览器直接加载新的 `pretrained.bin`。

## 🛠 技术栈
- 前端：单 HTML 文件（内联 CSS + JS）
- 主引擎：云端大模型 API（豆包/DeepSeek/通义/OpenAI，OpenAI 兼容，SSE 流式）
- 引擎 2：WebLLM (@mlc-ai/web-llm) — 浏览器内本地大模型
- 引擎 3：泥巴大模型（纯 JS 手搓 Transformer + 知识库长文本）— 离线零依赖、零乱码
- 后端：零依赖 Node.js（用于 API 转发、爬虫、图片识别）
- 部署：GitHub Pages（静态，云端 API 需本地 server）

## 📦 可选本地模型
| 模型 | 大小 | 特点 |
|------|------|------|
| Qwen2.5 0.5B | 278MB | 极速加载 |
| Qwen2.5 1.5B | 868MB | 中文最佳 |
| Llama 3.2 1B | 712MB | 均衡 |
| Llama 3.2 3B | 1.76GB | 更强能力 |
| Qwen2.5 3B | 1.7GB | 高质量 |
| Phi 3.5 mini | 2.1GB | 推理强 |
| Gemma 2 2B | 1.44GB | Google |

## License
MIT

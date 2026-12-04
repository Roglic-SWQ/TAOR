# Gemini 原生接口图片四维重评

项目 Judge 现在可以显式选择 Gemini `generateContent` 协议。E/X/C/U 规则、
逐事实观察、证据引用校验和有限格式纠错继续使用原实现。

在项目根目录 `.env` 中配置独立变量：

```dotenv
GEMINI_JUDGE_BASE_URL=https://api.n1n.ai/v1beta
GEMINI_JUDGE_API_KEY=你的密钥
```

`BASE_URL` 填 API 根路径，模型和 `:generateContent` 由客户端拼接；密钥只进入
`x-goog-api-key` 请求头，不写入输出目录、URL 或配置快照。

模型配置为 `configs/gemini-n1n-judge.yaml`：

```yaml
lmm:
  api_protocol: gemini_generate_content
  model_name: gemini-3.1-pro-preview
  base_url_env: GEMINI_JUDGE_BASE_URL
  api_key_env: GEMINI_JUDGE_API_KEY
inference:
  structured_response_format: json_object
  max_token: 16384
  temperature: 0.0
```

客户端以 `contents[].parts[].inlineData` 发送真实 PNG/JPEG 字节，不用图片路径、
生成提示词或旧判断代替像素；本次原生传输保持图像原始字节。响应的非 thought 文本
进入现有 Judge JSON 校验；截断、屏蔽、空响应与网络错误均记为失败，不当作低分。
`json_object` 只要求 JSON MIME 类型，完整评分 schema 仍在提示词中并由本地校验。

创建独立重评任务：

```bash
/home/lirunjin/miniconda3/envs/kb/bin/python -B scripts/rescore_completed_mkgy_images.py prepare \
  --output outputs/mkgy_selected514_gemini31_judge_20261201 \
  --model-config configs/gemini-n1n-judge.yaml --workers 3 --timeout 180
```

准备命令会拒绝覆盖已有任务。已准备任务可先验证一张：

```bash
/home/lirunjin/miniconda3/envs/kb/bin/python -u -B \
  outputs/mkgy_selected514_gemini31_judge_20261201/runner.py run \
  --output outputs/mkgy_selected514_gemini31_judge_20261201 --retry-failed --limit 1
```

单张成功后去掉 `--limit 1` 可继续全量。脚本复用最终入库的 514 张图片与原事实，
不会重新生成模态或执行 Reflection。任务目录包含 `summary.json`、`comparison.csv`、
`report.zh.md` 和逐图请求、响应；新任务不影响旧数据集或此前助手直接看图评分。

2026-12-01 的本地原生接口适配相关 29 项测试通过。首次单图联网测试在连接阶段失败，
两次请求均为 ConnectError，尚无有效 Gemini 评分；未启动全量任务。

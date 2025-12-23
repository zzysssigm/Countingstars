# Counting-Stars 评测脚本（API 额度可控）

本目录提供一个最小可用的评测 runner，用于把 `test_data/*.jsonl` 里的 `question` 逐条发给 **OpenAI 兼容** 的 Chat Completions API，并把模型输出与 `reference_counting_results` 做对比打分。

## 1) 安装依赖

仅需 `requests`：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip requests
```

## 2) 选择测试集（强烈建议从小上下文开始）

仓库自带 4 个 128K 的 JSONL（32 条/文件，`context_size` 从小到大）：

- `test_data/Counting_Stars_EN_multi-evidence-retrieval-searching_128000_32_32.jsonl`
- `test_data/Counting_Stars_EN_multi-evidence-retrieval-reasoning_128000_32_32.jsonl`
- `test_data/Counting_Stars_ZH_multi-evidence-retrieval-searching_128000_32_32.jsonl`
- `test_data/Counting_Stars_ZH_multi-evidence-retrieval-reasoning_128000_32_32.jsonl`

默认 runner 只会跑 **前 2 条** 且 `context_size <= 6400`，用于控制额度。

## 3) 配置 API（OpenAI 兼容）

至少设置：

```bash
export OPENAI_API_KEY="..."
```

如需自定义网关/私有部署：

```bash
export OPENAI_BASE_URL="https://your-host/v1"
```

### ARK（火山方舟）示例

```bash
export ARK_API_KEY="..."
python eval/run_eval.py \
  --input test_data/Counting_Stars_ZH_multi-evidence-retrieval-searching_128000_32_32.jsonl \
  --output-dir outputs/ark_demo \
  --model doubao-seed-1-6-250615 \
  --base-url https://ark.cn-beijing.volces.com/api/v3 \
  --api-key-env ARK_API_KEY
```

## 4) Dry-run 估算（不扣额度）

```bash
python eval/run_eval.py \
  --input test_data/Counting_Stars_EN_multi-evidence-retrieval-searching_128000_32_32.jsonl \
  --output-dir outputs/demo \
  --model YOUR_MODEL_NAME \
  --dry-run
```

## 5) 正式运行（默认额度很保守）

```bash
python eval/run_eval.py \
  --input test_data/Counting_Stars_EN_multi-evidence-retrieval-searching_128000_32_32.jsonl \
  --output-dir outputs/demo \
  --model YOUR_MODEL_NAME
```

输出：

- `outputs/demo/responses.jsonl`：每条请求的原始输出、解析结果、usage、指标
- `outputs/demo/summary.json`：汇总指标

## 6) 扩大规模（仍然可控）

常用控额度参数：

- `--max-samples`：最多请求多少条（硬上限）
- `--max-context-size`：只测到多长的上下文（例如先 6400/12800/25600 逐步加）
- `--max-prompt-tokens-approx`：按粗略估算跳过过长 prompt（避免超上下文直接报错）
- `--max-output-tokens`：限制模型回答长度
- `--token-budget`：累计 `usage.total_tokens` 超过即停止
- `--concurrency`：并发请求数（提高吞吐；建议配合 QPS 限制）
- `--max-qps`：全局 QPS 上限（可选）
- `--sleep-s`：全局“请求启动”最小间隔（秒，可选，和 `--max-qps` 取更严格的限制）
- `--rerun-errors`：在同一 `output-dir` 下仅重试失败请求（不会重复扣已成功样本的费用）

示例：跑前 8 条、最大上下文 25600：

```bash
python eval/run_eval.py \
  --input test_data/Counting_Stars_EN_multi-evidence-retrieval-searching_128000_32_32.jsonl \
  --output-dir outputs/en_search_25k \
  --model YOUR_MODEL_NAME \
  --max-samples 8 \
  --max-context-size 25600 \
  --max-output-tokens 256 \
  --concurrency 6 \
  --max-qps 6 \
  --token-budget 200000
```

## 8) 配置化批量跑多模型（推荐）

1) 复制配置模板并填写你的模型：

```bash
cp eval/config.example.json eval/config.json
```

2) 先估算（不扣额度）：

```bash
python eval/suite.py --provider ark --suite quick --estimate-only
```

3) 真跑（仍然受 suite 的 `max_samples/max_context_size/token_budget` 控制）：

```bash
python eval/suite.py --provider ark --suite quick
```

## 9) 只重试失败样本（推荐）

如果并发/限流导致部分请求失败（summary 里 `evaluated < max_samples`），可用 `--rerun-errors` 仅重试失败行：

```bash
python eval/suite.py --provider ark --suite full_16 --models deepseek-v3-250324 --rerun-errors
```

## 7) 离线重算汇总（不扣额度）

```bash
python eval/score_results.py \
  --responses outputs/demo/responses.jsonl \
  --out outputs/demo/summary.offline.json
```

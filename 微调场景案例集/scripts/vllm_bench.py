"""vLLM / OpenAI 兼容服务压测：并发扫描 + TTFT/TPOT/分位延迟/QPS/输出吞吐。

用法（先起 swift deploy 服务）：
    pip install openai
    python scripts/vllm_bench.py --model my-rag-model \
        --concurrency 1,4,8,16 --num-requests 64 --max-tokens 256

    # 用业务真实 prompt（每行一条，建议准备短/长两组对齐线上 P50/P95 输入长度）
    python scripts/vllm_bench.py --prompt-file prompts.txt --long-prompt

注意：只对测试环境压测；流式请求依赖服务端 usage（vLLM 支持 stream_options.include_usage）。
"""
import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

from openai import AsyncOpenAI

DEFAULT_PROMPT = '请用三句话介绍你自己。'
LONG_PROMPT = ('请阅读以下背景资料并总结要点。' + '大模型微调与部署涉及数据、训练、评测、推理等多个环节。' * 200)


def percentile(sorted_values, q):
    if not sorted_values:
        return float('nan')
    idx = min(len(sorted_values) - 1, max(0, round(q * (len(sorted_values) - 1))))
    return sorted_values[idx]


async def one_request(client, args, prompt):
    start = time.perf_counter()
    ttft = None
    output_tokens = 0
    chunks = 0
    stream = await client.chat.completions.create(
        model=args.model,
        messages=[{'role': 'user', 'content': prompt}],
        max_tokens=args.max_tokens,
        temperature=0,
        stream=True,
        stream_options={'include_usage': True},
    )
    async for chunk in stream:
        usage = getattr(chunk, 'usage', None)
        if usage is not None and usage.completion_tokens:
            output_tokens = usage.completion_tokens
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta and delta.content:
            if ttft is None:
                ttft = time.perf_counter() - start
            chunks += 1
    end = time.perf_counter()
    if output_tokens == 0:
        output_tokens = chunks  # 服务端未返回 usage 时按内容 chunk 数近似
    e2e = end - start
    ttft = ttft if ttft is not None else e2e
    tpot = (e2e - ttft) / max(output_tokens - 1, 1)
    return {'ttft': ttft, 'e2e': e2e, 'tpot': tpot, 'output_tokens': output_tokens}


async def run_level(client, args, prompts, concurrency):
    sem = asyncio.Semaphore(concurrency)
    results, errors = [], 0

    async def worker(i):
        nonlocal errors
        async with sem:
            try:
                results.append(await one_request(client, args, prompts[i % len(prompts)]))
            except Exception as e:
                errors += 1
                print(f'  request error: {type(e).__name__}: {e}')

    wall_start = time.perf_counter()
    await asyncio.gather(*(worker(i) for i in range(args.num_requests)))
    wall = time.perf_counter() - wall_start

    total_out = sum(r['output_tokens'] for r in results)
    row = {
        'concurrency': concurrency,
        'success': len(results),
        'errors': errors,
        'wall_s': round(wall, 2),
        'qps': round(len(results) / wall, 3),
        'output_tokens_per_s': round(total_out / wall, 1),
        'avg_output_tokens': round(total_out / max(len(results), 1), 1),
    }
    for key in ('ttft', 'e2e', 'tpot'):
        values = sorted(r[key] for r in results)
        row[f'{key}_p50'] = round(percentile(values, 0.50), 3)
        row[f'{key}_p90'] = round(percentile(values, 0.90), 3)
        row[f'{key}_p99'] = round(percentile(values, 0.99), 3)
        row[f'{key}_mean'] = round(statistics.fmean(values), 3) if values else float('nan')
    return row


def print_table(rows):
    cols = [('concurrency', '并发'), ('qps', 'QPS'), ('output_tokens_per_s', '输出tok/s'),
            ('ttft_p50', 'TTFT P50'), ('ttft_p99', 'TTFT P99'), ('tpot_p50', 'TPOT P50'),
            ('e2e_p50', 'E2E P50'), ('e2e_p99', 'E2E P99'), ('errors', '失败')]
    header = '| ' + ' | '.join(label for _, label in cols) + ' |'
    print('\n' + header)
    print('|' + ' --- |' * len(cols))
    for r in rows:
        print('| ' + ' | '.join(str(r[k]) for k, _ in cols) + ' |')


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--api-key', default='EMPTY')
    parser.add_argument('--model', default=None, help='served_model_name；缺省取服务第一个模型')
    parser.add_argument('--concurrency', default='1,4,8,16', help='并发档位，逗号分隔')
    parser.add_argument('--num-requests', type=int, default=64, help='每个档位的总请求数')
    parser.add_argument('--max-tokens', type=int, default=256, help='固定输出上限，保证档位间可比')
    parser.add_argument('--prompt-file', default=None, help='每行一条 prompt 的 txt 文件')
    parser.add_argument('--long-prompt', action='store_true', help='使用内置长 prompt（模拟 RAG 长上下文）')
    parser.add_argument('--output', default='vllm_bench_result.json')
    args = parser.parse_args()

    if args.prompt_file:
        prompts = [line.strip() for line in Path(args.prompt_file).read_text(encoding='utf-8').splitlines()
                   if line.strip()]
    else:
        prompts = [LONG_PROMPT if args.long_prompt else DEFAULT_PROMPT]

    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=600)
    if args.model is None:
        args.model = (await client.models.list()).data[0].id
    print(f'model={args.model} base_url={args.base_url} requests/level={args.num_requests} '
          f'max_tokens={args.max_tokens} prompts={len(prompts)}')

    rows = []
    for concurrency in [int(x) for x in args.concurrency.split(',')]:
        print(f'\n=== concurrency={concurrency} ===')
        row = await run_level(client, args, prompts, concurrency)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    print_table(rows)
    Path(args.output).write_text(json.dumps({'args': vars(args), 'rows': rows}, ensure_ascii=False, indent=2),
                                 encoding='utf-8')
    print(f'\n结果已保存: {args.output}')


if __name__ == '__main__':
    asyncio.run(main())

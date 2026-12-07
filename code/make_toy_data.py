import argparse
import copy
import json
from pathlib import Path
import random
import sqlite3
import struct
import zlib

from common import sha256_file, stable_id, write_jsonl

TASKS = ("rag", "agent", "fault", "text2sql", "multimodal")
SPLITS = ("train", "validation", "test")


def _identifier(task, split, index=0):
    return stable_id(f"toy/{task}/{split}", str(index))


def _gold_row(task, split):
    row_id = _identifier(task, split)
    if task == "rag":
        return {
            "id": row_id,
            "question": "设备报警时应依据哪些条款处理？",
            "evidence": [{"ref": "2", "content": "先确认报警级别。"}, {"ref": "7", "content": "必要时停机并通知维护人员。"}],
            "answer": "先确认级别[2]，必要时停机并通知维护人员[7]。",
            "cited_refs": ["2", "7"],
            "refused": False,
            "teaching_simulation": True,
        }
    if task == "agent":
        conversation_id = stable_id("toy/conversation", split)
        return {
            "id": row_id,
            "conversation_id": conversation_id,
            "state_id": conversation_id,
            "turn_index": 0,
            "messages": [{"role": "user", "content": "查询上海天气"}],
            "available_tools": [{
                "name": "lookup_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
            }],
            "tool_calls": [{"name": "lookup_weather", "arguments": {"city": "上海", "days": 1}}],
            "teaching_simulation": True,
        }
    if task == "fault":
        return {
            "id": row_id,
            "diagnosis": {
                "fault_type": "mechanical",
                "severity": "medium",
                "causes": ["松动", "振动"],
                "recommended_action": "停机检查连接部位",
            },
            "teaching_simulation": True,
        }
    if task == "text2sql":
        return {
            "id": row_id,
            "question": "按编号列出学生姓名",
            "db_path": "text2sql/assets/toy.db",
            "gold_sql": "SELECT name FROM students ORDER BY id;",
            "teaching_simulation": True,
        }
    return {
        "id": row_id,
        "image_path": "multimodal/assets/sample.png",
        "image_tokens": 1,
        "prompt": "<image> 判断设备状态",
        "fields": {"status": "normal"},
        "teaching_simulation": True,
    }


def _prediction(task):
    row = copy.deepcopy(_gold_row(task, "predictions"))
    row["id"] = _identifier(task, "predictions")
    if task == "rag":
        row["answer"] = "依据[99]处理。"
        row["cited_refs"] = ["99"]
    elif task == "agent":
        row["tool_calls"] = [{"name": "unknown_tool", "arguments": {}}]
    elif task == "fault":
        row["diagnosis"]["fault_type"] = "unknown"
    elif task == "text2sql":
        row["db_path"] = ""
        row["prediction"] = ""
    else:
        row["image_tokens"] = 2
    return row


def _png_chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)


def _write_png(path):
    header = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    pixels = zlib.compress(b"\x00\x40\x80\x40\xff")
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", pixels)
        + _png_chunk(b"IEND", b"")
    )


def _write_database(path, rng):
    if path.exists():
        path.unlink()
    names = ["小明", "小红", "小刚"]
    rng.shuffle(names)
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE students (id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
        connection.executemany("INSERT INTO students(name) VALUES (?)", [(name,) for name in names])


def generate(output_dir):
    output_dir = Path(output_dir)
    rng = random.Random(2026)
    for task in TASKS:
        (output_dir / task / "assets").mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            write_jsonl(output_dir / task / f"{split}.jsonl", [_gold_row(task, split)])
        write_jsonl(output_dir / task / "predictions.jsonl", [_prediction(task)])
    _write_database(output_dir / "text2sql" / "assets" / "toy.db", rng)
    _write_png(output_dir / "multimodal" / "assets" / "sample.png")
    files = {
        path.relative_to(output_dir).as_posix(): sha256_file(path)
        for path in sorted(output_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    manifest = output_dir / "manifest.json"
    manifest.write_text(json.dumps({"files": files}, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    return files


def main():
    parser = argparse.ArgumentParser(description="Generate deterministic teaching-simulation toy data.")
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "_generated"))
    args = parser.parse_args()
    files = generate(args.output_dir)
    print(f"Generated {len(files)} files in {args.output_dir}")


if __name__ == "__main__":
    main()

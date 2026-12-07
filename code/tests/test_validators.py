import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from common import read_jsonl, sha256_file, stable_id, write_jsonl
from fault_schema import normalize_diagnosis, validate_diagnosis
from validators import (
    validate_agent,
    validate_agent_sequence,
    validate_fault,
    validate_multimodal,
    validate_rag,
    validate_text2sql,
)


def error_codes(errors):
    return {error["code"] for error in errors}


def make_png(path):
    def chunk(kind, payload):
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    pixels = zlib.compress(b"\x00\xff\x00\x00\xff")
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", pixels)
        + chunk(b"IEND", b"")
    )


class CommonTests(unittest.TestCase):
    def test_read_jsonl_rejects_duplicate_missing_and_empty_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            cases = [
                ([{"id": "same"}, {"id": "same"}], "duplicate"),
                ([{"question": "missing"}], "id"),
                ([{"id": "  "}], "id"),
            ]
            for rows, message in cases:
                with self.subTest(rows=rows):
                    path.write_text(
                        "".join(json.dumps(row) + "\n" for row in rows),
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(ValueError, message):
                        read_jsonl(path)

    def test_write_read_stable_id_and_file_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            rows = [{"id": stable_id("test", "一"), "text": "中文"}]
            write_jsonl(path, rows)
            self.assertEqual(read_jsonl(path), rows)
            self.assertEqual(rows[0]["id"], stable_id("test", "一"))
            self.assertNotEqual(rows[0]["id"], stable_id("other", "一"))
            self.assertEqual(sha256_file(path), hashlib.sha256(path.read_bytes()).hexdigest())


class RagTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "id": "rag-1",
            "question": "如何处理？",
            "evidence": [
                {"ref": "2", "content": "第二条"},
                {"ref": "7", "content": "第七条"},
            ],
            "answer": "依据[2]与[7]处理。",
            "cited_refs": ["2", "7"],
            "refused": False,
            "teaching_simulation": True,
        }

    def test_non_contiguous_references_are_valid(self):
        self.assertEqual(validate_rag(self.row), [])

    def test_unknown_and_duplicate_references_are_rejected(self):
        unknown = copy.deepcopy(self.row)
        unknown["answer"] = "依据[8]。"
        unknown["cited_refs"] = ["8"]
        self.assertIn("unknown_ref", error_codes(validate_rag(unknown)))
        duplicate = copy.deepcopy(self.row)
        duplicate["evidence"][1]["ref"] = "2"
        self.assertIn("duplicate_ref", error_codes(validate_rag(duplicate)))

    def test_refusal_must_not_cite_and_answer_must_cite(self):
        refused = copy.deepcopy(self.row)
        refused["refused"] = True
        self.assertIn("refusal_citation", error_codes(validate_rag(refused)))
        unanswered = copy.deepcopy(self.row)
        unanswered["answer"] = "没有依据。"
        unanswered["cited_refs"] = []
        self.assertIn("missing_citation", error_codes(validate_rag(unanswered)))


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "id": "agent-1",
            "conversation_id": "conversation-1",
            "state_id": "conversation-1",
            "turn_index": 0,
            "messages": [{"role": "user", "content": "查询"}],
            "available_tools": [
                {
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                        },
                        "required": ["city"],
                        "additionalProperties": False,
                    },
                }
            ],
            "tool_calls": [{"name": "lookup", "arguments": {"city": "上海"}}],
        }

    def test_valid_tool_call(self):
        self.assertEqual(validate_agent(self.row), [])

    def test_unknown_tool_and_argument_errors(self):
        cases = []
        unknown = copy.deepcopy(self.row)
        unknown["tool_calls"][0]["name"] = "missing"
        cases.append(("unknown_tool", unknown))
        missing = copy.deepcopy(self.row)
        missing["tool_calls"][0]["arguments"] = {}
        cases.append(("missing_argument", missing))
        wrong_type = copy.deepcopy(self.row)
        wrong_type["tool_calls"][0]["arguments"] = {"city": 3}
        cases.append(("argument_type", wrong_type))
        extra = copy.deepcopy(self.row)
        extra["tool_calls"][0]["arguments"] = {"city": "上海", "extra": True}
        cases.append(("extra_argument", extra))
        for expected, row in cases:
            with self.subTest(expected=expected):
                self.assertIn(expected, error_codes(validate_agent(row)))

    def test_invalid_tool_schema_is_rejected(self):
        schemas = [
            {"type": "array"},
            {"type": "object", "properties": {"city": {"type": []}}},
        ]
        for schema in schemas:
            with self.subTest(schema=schema):
                row = copy.deepcopy(self.row)
                row["available_tools"][0]["parameters"] = schema
                self.assertIn("invalid_tool_schema", error_codes(validate_agent(row)))

    def test_sequence_requires_matching_state_and_contiguous_turns(self):
        second = copy.deepcopy(self.row)
        second["id"] = "agent-2"
        second["turn_index"] = 1
        self.assertEqual(validate_agent_sequence([self.row, second]), [])
        bad_state = copy.deepcopy(second)
        bad_state["state_id"] = "another-state"
        self.assertIn("state_mismatch", error_codes(validate_agent(bad_state)))
        self.assertIn("state_mismatch", error_codes(validate_agent_sequence([self.row, bad_state])))
        second["turn_index"] = 2
        self.assertIn("non_contiguous_turns", error_codes(validate_agent_sequence([self.row, second])))


class FaultTests(unittest.TestCase):
    def test_unknown_enum_and_fault_entry_point(self):
        diagnosis = {
            "fault_type": "unknown",
            "severity": "high",
            "causes": ["原因"],
            "recommended_action": "处理",
        }
        self.assertIn("unknown_enum", error_codes(validate_diagnosis(diagnosis)))
        self.assertIn("unknown_enum", error_codes(validate_fault({"id": "f1", "diagnosis": diagnosis})))

    def test_normalize_trims_sorts_and_deduplicates(self):
        diagnosis = {
            "fault_type": " mechanical ",
            "severity": " low ",
            "causes": [" 振动 ", "松动", "振动"],
            "recommended_action": " 停机检查 ",
        }
        self.assertEqual(
            normalize_diagnosis(diagnosis),
            {
                "fault_type": "mechanical",
                "severity": "low",
                "causes": sorted({"振动", "松动"}),
                "recommended_action": "停机检查",
            },
        )
        with self.assertRaises(ValueError):
            normalize_diagnosis(dict(diagnosis, recommended_action=" "))


class Text2SqlTests(unittest.TestCase):
    def test_valid_and_missing_fields(self):
        row = {"id": "sql-1", "question": "总数", "db_path": "toy.db", "gold_sql": "SELECT 1"}
        self.assertEqual(validate_text2sql(row), [])
        for field in ("id", "question", "db_path", "gold_sql"):
            with self.subTest(field=field):
                invalid = dict(row)
                invalid[field] = ""
                self.assertTrue(validate_text2sql(invalid))


class MultimodalTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.image = Path(self.directory.name) / "image.png"
        make_png(self.image)
        self.row = {
            "id": "mm-1",
            "image_path": str(self.image),
            "image_tokens": 1,
            "prompt": "<image> 描述图片",
            "fields": {"label": "正常"},
        }

    def tearDown(self):
        self.directory.cleanup()

    def test_valid_missing_corrupt_and_token_mismatch(self):
        self.assertEqual(validate_multimodal(self.row), [])
        missing = dict(self.row, image_path=str(self.image.with_name("missing.png")))
        self.assertIn("image_missing", error_codes(validate_multimodal(missing)))
        self.image.write_bytes(b"not a png")
        self.assertIn("invalid_png", error_codes(validate_multimodal(self.row)))
        make_png(self.image)
        mismatch = dict(self.row, prompt="<image><image>")
        self.assertIn("image_token_mismatch", error_codes(validate_multimodal(mismatch)))
        self.assertIn("empty_fields", error_codes(validate_multimodal(dict(self.row, fields={}))))


class ToyDataTests(unittest.TestCase):
    def test_deterministic_assets_manifest_and_valid_gold_rows(self):
        validators = {
            "rag": validate_rag,
            "agent": validate_agent,
            "fault": validate_fault,
            "text2sql": validate_text2sql,
            "multimodal": validate_multimodal,
        }
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first"
            second = Path(directory) / "second"
            for output in (first, second):
                subprocess.run(
                    [sys.executable, str(CODE_DIR / "make_toy_data.py"), "--output-dir", str(output)],
                    check=True,
                    cwd=CODE_DIR.parent,
                    env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                    capture_output=True,
                    text=True,
                )
            first_hashes = {
                path.relative_to(first).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in first.rglob("*") if path.is_file()
            }
            second_hashes = {
                path.relative_to(second).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in second.rglob("*") if path.is_file()
            }
            self.assertEqual(first_hashes, second_hashes)
            manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
            listed = manifest["files"]
            self.assertNotIn("manifest.json", listed)
            self.assertEqual(set(listed), set(first_hashes) - {"manifest.json"})
            for relative, digest in listed.items():
                self.assertEqual(sha256_file(first / relative), digest)

            checked = 0
            for task, validator in validators.items():
                for split in ("train", "validation", "test"):
                    for row in read_jsonl(first / task / f"{split}.jsonl"):
                        self.assertTrue(row["teaching_simulation"])
                        candidate = dict(row)
                        if task == "multimodal":
                            candidate["image_path"] = str(first / row["image_path"])
                        self.assertEqual(validator(candidate), [], (task, split, row))
                        checked += 1
                predictions = read_jsonl(first / task / "predictions.jsonl")
                self.assertTrue(predictions)
                for row in predictions:
                    self.assertTrue(row["teaching_simulation"])
                    candidate = dict(row)
                    if task == "multimodal":
                        candidate["image_path"] = str(first / row["image_path"])
                    self.assertTrue(validator(candidate), task)
            self.assertEqual(checked, 15)
            self.assertTrue((first / "text2sql" / "assets" / "toy.db").is_file())


if __name__ == "__main__":
    unittest.main()

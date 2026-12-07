import re
from pathlib import Path

from fault_schema import validate_diagnosis


def _error(code, field, message):
    return {"code": code, "field": field, "message": message}


def _base_errors(row):
    if not isinstance(row, dict):
        return [_error("invalid_type", "row", "row must be an object")]
    row_id = row.get("id")
    if not isinstance(row_id, str) or not row_id.strip():
        return [_error("invalid_id", "id", "id must be a non-empty string")]
    return []


def _required_string(row, field):
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        return _error("invalid_field", field, f"{field} must be a non-empty string")
    return None


def validate_rag(row):
    errors = _base_errors(row)
    if not isinstance(row, dict):
        return errors
    for field in ("question", "answer"):
        error = _required_string(row, field)
        if error:
            errors.append(error)
    evidence = row.get("evidence")
    refs = set()
    if not isinstance(evidence, list):
        errors.append(_error("invalid_type", "evidence", "evidence must be a list"))
    else:
        for index, item in enumerate(evidence):
            if not isinstance(item, dict) or not isinstance(item.get("ref"), str) or not item["ref"].strip():
                errors.append(_error("invalid_evidence", f"evidence[{index}]", "evidence needs a non-empty ref"))
                continue
            if not isinstance(item.get("content"), str):
                errors.append(_error("invalid_evidence", f"evidence[{index}].content", "content must be a string"))
            ref = item["ref"]
            if ref in refs:
                errors.append(_error("duplicate_ref", f"evidence[{index}].ref", f"duplicate evidence ref: {ref}"))
            refs.add(ref)
    cited_refs = row.get("cited_refs")
    if not isinstance(cited_refs, list) or any(not isinstance(ref, str) for ref in cited_refs):
        errors.append(_error("invalid_type", "cited_refs", "cited_refs must be a list of strings"))
        cited_refs = [ref for ref in cited_refs if isinstance(ref, str)] if isinstance(cited_refs, list) else []
    answer = row.get("answer") if isinstance(row.get("answer"), str) else ""
    answer_refs = re.findall(r"\[(\d+)\]", answer)
    for ref in sorted((set(cited_refs) | set(answer_refs)) - refs):
        errors.append(_error("unknown_ref", "cited_refs", f"unknown evidence ref: {ref}"))
    refused = row.get("refused")
    if not isinstance(refused, bool):
        errors.append(_error("invalid_type", "refused", "refused must be a boolean"))
    if not isinstance(row.get("teaching_simulation"), bool):
        errors.append(_error("invalid_type", "teaching_simulation", "teaching_simulation must be a boolean"))
    if refused is True and (cited_refs or answer_refs):
        errors.append(_error("refusal_citation", "answer", "a refusal must not contain citations"))
    if refused is False and not ((set(cited_refs) | set(answer_refs)) & refs):
        errors.append(_error("missing_citation", "cited_refs", "a non-refusal needs a valid citation"))
    return errors


def _matches_type(value, expected):
    checks = {
        "string": lambda item: isinstance(item, str),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
        "boolean": lambda item: isinstance(item, bool),
        "object": lambda item: isinstance(item, dict),
        "array": lambda item: isinstance(item, list),
        "null": lambda item: item is None,
    }
    if not isinstance(expected, str):
        return False
    return expected in checks and checks[expected](value)


def _tool_schema_errors(schema, field):
    if not isinstance(schema, dict) or schema.get("type") != "object":
        return [_error("invalid_tool_schema", field, "parameters must be an object JSON Schema")]
    errors = []
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        errors.append(_error("invalid_tool_schema", f"{field}.properties", "properties must be an object"))
    else:
        for name, definition in properties.items():
            expected = definition.get("type") if isinstance(definition, dict) else None
            if not isinstance(expected, str) or expected not in {
                "string", "integer", "number", "boolean", "object", "array", "null"
            }:
                errors.append(_error("invalid_tool_schema", f"{field}.properties.{name}", "invalid property schema"))
    required = schema.get("required", [])
    if not isinstance(required, list) or any(not isinstance(name, str) for name in required):
        errors.append(_error("invalid_tool_schema", f"{field}.required", "required must be a list of strings"))
    return errors


def validate_agent(row):
    errors = _base_errors(row)
    if not isinstance(row, dict):
        return errors
    if not isinstance(row.get("messages"), list):
        errors.append(_error("invalid_type", "messages", "messages must be a list"))
    conversation_id = row.get("conversation_id")
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        errors.append(_error("invalid_field", "conversation_id", "conversation_id must be non-empty"))
    state_id = row.get("state_id")
    if not isinstance(state_id, str) or not state_id.strip():
        errors.append(_error("invalid_field", "state_id", "state_id must be non-empty"))
    elif state_id != conversation_id:
        errors.append(_error("state_mismatch", "state_id", "state_id must equal conversation_id"))
    turn_index = row.get("turn_index")
    if not isinstance(turn_index, int) or isinstance(turn_index, bool) or turn_index < 0:
        errors.append(_error("invalid_turn", "turn_index", "turn_index must be a non-negative integer"))
    tools = {}
    available_tools = row.get("available_tools")
    if not isinstance(available_tools, list):
        errors.append(_error("invalid_type", "available_tools", "available_tools must be a list"))
        available_tools = []
    for index, tool in enumerate(available_tools):
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str) or not tool["name"].strip():
            errors.append(_error("invalid_tool", f"available_tools[{index}]", "tool needs a non-empty name"))
            continue
        tools[tool["name"]] = tool.get("parameters")
        errors.extend(_tool_schema_errors(tool.get("parameters"), f"available_tools[{index}].parameters"))
    tool_calls = row.get("tool_calls")
    if not isinstance(tool_calls, list):
        errors.append(_error("invalid_type", "tool_calls", "tool_calls must be a list"))
        tool_calls = []
    for index, call in enumerate(tool_calls):
        field = f"tool_calls[{index}]"
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            errors.append(_error("invalid_tool_call", field, "tool call needs a name"))
            continue
        name = call["name"]
        if name not in tools:
            errors.append(_error("unknown_tool", f"{field}.name", f"unknown tool: {name}"))
            continue
        arguments = call.get("arguments")
        if not isinstance(arguments, dict):
            errors.append(_error("invalid_type", f"{field}.arguments", "arguments must be an object"))
            continue
        schema = tools[name]
        if _tool_schema_errors(schema, "parameters"):
            continue
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            continue
        for required in schema.get("required", []):
            if required not in arguments:
                errors.append(_error("missing_argument", f"{field}.arguments.{required}", "required argument is missing"))
        for argument, value in arguments.items():
            if argument not in properties:
                if schema.get("additionalProperties", True) is False:
                    errors.append(_error("extra_argument", f"{field}.arguments.{argument}", "additional argument is not allowed"))
                continue
            expected = properties[argument].get("type")
            if not _matches_type(value, expected):
                errors.append(_error("argument_type", f"{field}.arguments.{argument}", f"expected {expected}"))
    return errors


def validate_agent_sequence(rows):
    errors = []
    conversations = {}
    for index, row in enumerate(rows):
        for error in validate_agent(row):
            item = dict(error)
            item["field"] = f"rows[{index}].{item['field']}"
            errors.append(item)
        if isinstance(row, dict) and isinstance(row.get("conversation_id"), str):
            conversations.setdefault(row["conversation_id"], []).append((index, row))
    for conversation_id, items in conversations.items():
        turns = [row.get("turn_index") for _, row in items]
        if sorted(turn for turn in turns if isinstance(turn, int) and not isinstance(turn, bool)) != list(range(len(items))):
            errors.append(_error("non_contiguous_turns", "turn_index", f"conversation {conversation_id} turns must be 0..n-1"))
        if any(row.get("state_id") != conversation_id for _, row in items):
            errors.append(_error("state_mismatch", "state_id", f"conversation {conversation_id} has inconsistent state_id"))
    return errors


def validate_fault(row):
    errors = _base_errors(row)
    if not isinstance(row, dict):
        return errors
    if "diagnosis" not in row:
        errors.append(_error("missing_field", "diagnosis", "missing required field: diagnosis"))
        return errors
    for error in validate_diagnosis(row["diagnosis"]):
        item = dict(error)
        item["field"] = f"diagnosis.{item['field']}" if item["field"] else "diagnosis"
        errors.append(item)
    return errors


def validate_text2sql(row):
    errors = _base_errors(row)
    if not isinstance(row, dict):
        return errors
    for field in ("question", "db_path", "gold_sql"):
        error = _required_string(row, field)
        if error:
            errors.append(error)
    if "prediction" in row and not isinstance(row["prediction"], str):
        errors.append(_error("invalid_type", "prediction", "prediction must be a string"))
    return errors


def _is_minimal_png(path):
    try:
        data = Path(path).read_bytes()
    except OSError:
        return False
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    offset = 8
    chunk_index = 0
    while offset < len(data):
        if offset + 12 > len(data):
            return False
        length = int.from_bytes(data[offset:offset + 4], "big")
        kind = data[offset + 4:offset + 8]
        end = offset + 12 + length
        if end > len(data):
            return False
        if chunk_index == 0:
            if kind != b"IHDR" or length != 13:
                return False
            if int.from_bytes(data[offset + 8:offset + 12], "big") == 0 or int.from_bytes(data[offset + 12:offset + 16], "big") == 0:
                return False
        if kind == b"IEND":
            return length == 0 and end == len(data)
        offset = end
        chunk_index += 1
    return False


def validate_multimodal(row):
    errors = _base_errors(row)
    if not isinstance(row, dict):
        return errors
    image_path = row.get("image_path")
    if not isinstance(image_path, str) or not image_path.strip():
        errors.append(_error("invalid_field", "image_path", "image_path must be non-empty"))
    elif not Path(image_path).is_file():
        errors.append(_error("image_missing", "image_path", "image file does not exist"))
    elif not _is_minimal_png(image_path):
        errors.append(_error("invalid_png", "image_path", "image is not a valid PNG"))
    image_tokens = row.get("image_tokens")
    if not isinstance(image_tokens, int) or isinstance(image_tokens, bool) or image_tokens < 0:
        errors.append(_error("invalid_type", "image_tokens", "image_tokens must be a non-negative integer"))
    prompt = row.get("prompt")
    if not isinstance(prompt, str):
        errors.append(_error("invalid_type", "prompt", "prompt must be a string"))
    elif isinstance(image_tokens, int) and not isinstance(image_tokens, bool) and image_tokens != prompt.count("<image>"):
        errors.append(_error("image_token_mismatch", "image_tokens", "image_tokens must equal the number of <image> placeholders"))
    fields = row.get("fields")
    if not isinstance(fields, dict):
        errors.append(_error("invalid_type", "fields", "fields must be an object"))
    elif not fields:
        errors.append(_error("empty_fields", "fields", "fields must not be empty"))
    return errors

FAULT_TYPES = {"normal", "mechanical", "electrical", "thermal"}
SEVERITIES = {"low", "medium", "high"}


def _error(code, field, message):
    return {"code": code, "field": field, "message": message}


def validate_diagnosis(value):
    if not isinstance(value, dict):
        return [_error("invalid_type", "diagnosis", "diagnosis must be an object")]
    errors = []
    for field in ("fault_type", "severity", "causes", "recommended_action"):
        if field not in value:
            errors.append(_error("missing_field", field, f"missing required field: {field}"))
    fault_type = value.get("fault_type")
    if "fault_type" in value:
        if not isinstance(fault_type, str):
            errors.append(_error("invalid_type", "fault_type", "fault_type must be a string"))
        elif fault_type.strip() not in FAULT_TYPES:
            errors.append(_error("unknown_enum", "fault_type", "unknown fault_type"))
    severity = value.get("severity")
    if "severity" in value:
        if not isinstance(severity, str):
            errors.append(_error("invalid_type", "severity", "severity must be a string"))
        elif severity.strip() not in SEVERITIES:
            errors.append(_error("unknown_enum", "severity", "unknown severity"))
    causes = value.get("causes")
    if "causes" in value and (
        not isinstance(causes, list) or any(not isinstance(cause, str) for cause in causes)
    ):
        errors.append(_error("invalid_type", "causes", "causes must be a list of strings"))
    action = value.get("recommended_action")
    if "recommended_action" in value:
        if not isinstance(action, str):
            errors.append(_error("invalid_type", "recommended_action", "recommended_action must be a string"))
        elif not action.strip():
            errors.append(_error("empty_action", "recommended_action", "recommended_action must not be empty"))
    return errors


def normalize_diagnosis(value):
    errors = validate_diagnosis(value)
    if errors:
        raise ValueError("; ".join(error["message"] for error in errors))
    return {
        "fault_type": value["fault_type"].strip(),
        "severity": value["severity"].strip(),
        "causes": sorted({cause.strip() for cause in value["causes"]}),
        "recommended_action": value["recommended_action"].strip(),
    }

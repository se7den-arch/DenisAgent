"""Conversational data analyst over CSV files stored in Google Drive.

The agent retrieves the CSV through the user's Google Drive connector and
answers questions using a small set of fixed tools. There is no arbitrary
code execution: the model can only load, describe, filter and aggregate.
"""

import base64
import csv
import io
import json
import os
import re
import statistics
from typing import Any

from mistralai import agents

DATA_DIR = os.environ.get("DATA_ANALYST_DATA_DIR", "/tmp/csv-data-analyst")
MAX_FILTER_ROWS_RETURNED = 30
MAX_GROUPS_RETURNED = 100
MAX_SAMPLE_VALUES = 5
MAX_CELL_CHARS = 120

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?$")
_BOOL_TEXT = {"true": True, "false": False, "yes": True, "no": False}


def _truncate(value: Any) -> Any:
    if isinstance(value, str) and len(value) > MAX_CELL_CHARS:
        return value[: MAX_CELL_CHARS - 1] + "…"
    return value


def _infer_type(values: list[str]) -> str:
    non_empty = [v for v in values if v != ""]
    if not non_empty:
        return "empty"
    if all(v.lower() in _BOOL_TEXT for v in non_empty):
        return "boolean"
    try:
        for v in non_empty:
            float(v.replace(",", "") if v.count(",") == 1 and "." not in v else v)
        return "number"
    except ValueError:
        pass
    if all(_DATE_RE.match(v) for v in non_empty):
        return "date"
    return "text"


class Dataset:
    def __init__(self, name: str, content: str) -> None:
        self.name = name
        reader = csv.DictReader(io.StringIO(content))
        raw_fields = reader.fieldnames or []
        self.columns: list[str] = [f for f in raw_fields if f]
        self.rows: list[dict[str, str]] = []
        for row in reader:
            cleaned = {}
            skip = False
            for col in self.columns:
                value = row.get(col)
                if value is None:
                    skip = True
                    break
                cleaned[col] = value.strip()
            if not skip:
                self.rows.append(cleaned)
        self.types = {
            col: _infer_type([row[col] for row in self.rows]) for col in self.columns
        }

    def coerce(self, column: str, raw: str) -> Any:
        kind = self.types.get(column, "text")
        if raw == "":
            return None
        if kind == "number":
            text = raw.replace(" ", "")
            if text.count(",") == 1 and "." not in text:
                text = text.replace(",", ".")
            return float(text)
        if kind == "boolean":
            return _BOOL_TEXT[raw.lower()]
        return raw

    def require_column(self, column: str) -> None:
        if column not in self.types:
            known = ", ".join(self.columns)
            raise agents.ToolError(
                f"Unknown column {column!r}. Available columns: {known}."
            )


# The active dataset per session, cached in memory with the raw CSV kept on
# disk so a follow-up turn still finds it after the worker restarts.
_datasets: dict[str, Dataset] = {}


def _store(session_id: str, name: str, content: str) -> Dataset:
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, f"{session_id}.csv"), "w", encoding="utf-8") as f:
        f.write(content)
    with open(os.path.join(DATA_DIR, f"{session_id}.json"), "w", encoding="utf-8") as f:
        json.dump({"name": name}, f)
    dataset = Dataset(name, content)
    _datasets[session_id] = dataset
    return dataset


def _get_dataset(session_id: str) -> Dataset:
    dataset = _datasets.get(session_id)
    if dataset is not None:
        return dataset
    csv_path = os.path.join(DATA_DIR, f"{session_id}.csv")
    meta_path = os.path.join(DATA_DIR, f"{session_id}.json")
    if not os.path.exists(csv_path):
        raise agents.ToolError(
            "No CSV is loaded in this conversation yet. "
            "Ask the user for a Google Drive link, download the file with the "
            "Google Drive connector, then call load_csv or load_csv_from_base64."
        )
    with open(csv_path, encoding="utf-8") as f:
        content = f.read()
    name = "data.csv"
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            name = json.load(f).get("name", name)
    dataset = Dataset(name, content)
    _datasets[session_id] = dataset
    return dataset


@agents.tool(model_access="direct")
async def load_csv(
    ctx: agents.ToolCallbackContext, /, csv_content: str, file_name: str = "data.csv"
) -> dict[str, Any]:
    """Load the raw text of a CSV file as the active dataset for this conversation.

    Call this after downloading a CSV from Google Drive with the connector's
    download tool, when the returned content is plain text. Loading a new file
    replaces the previously loaded one for the rest of the conversation.
    """
    if not csv_content.strip():
        raise agents.ToolError("csv_content is empty: pass the raw CSV text.")
    dataset = _store(ctx.session.id, file_name, csv_content)
    return {
        "status": "loaded",
        "file": dataset.name,
        "rows": len(dataset.rows),
        "columns": dataset.columns,
    }


@agents.tool(model_access="direct")
async def load_csv_from_base64(
    ctx: agents.ToolCallbackContext, /, base64_content: str, file_name: str = "data.csv"
) -> dict[str, Any]:
    """Load a CSV whose content the Drive download tool returned base64-encoded.

    Pass the base64 string exactly as received; this tool decodes it. Loading
    a new file replaces the previously loaded one for the conversation.
    """
    try:
        decoded = base64.b64decode(base64_content, validate=False).decode("utf-8")
    except (ValueError, UnicodeDecodeError) as exc:
        raise agents.ToolError(
            f"Could not decode base64_content as UTF-8 CSV: {exc}"
        ) from exc
    return await load_csv(ctx, decoded, file_name)


@agents.tool(model_access="direct")
async def describe_columns(ctx: agents.ToolCallbackContext, /) -> dict[str, Any]:
    """Describe every column of the active dataset: inferred type, missing values, distinct values, sample values, and min/max/mean/median for numeric columns."""
    dataset = _get_dataset(ctx.session.id)
    descriptions = []
    for col in dataset.columns:
        raw = [row[col] for row in dataset.rows]
        non_empty = [v for v in raw if v != ""]
        coerced = [dataset.coerce(col, v) for v in non_empty]
        entry: dict[str, Any] = {
            "name": col,
            "inferred_type": dataset.types[col],
            "non_null": len(non_empty),
            "nulls": len(raw) - len(non_empty),
            "distinct": len(set(non_empty)),
        }
        if len(non_empty) <= MAX_SAMPLE_VALUES or len(set(non_empty)) <= MAX_SAMPLE_VALUES:
            entry["sample_values"] = [_truncate(v) for v in list(dict.fromkeys(non_empty))[:MAX_SAMPLE_VALUES]]
        if dataset.types[col] == "number":
            numbers = [c for c in coerced if c is not None]
            entry["min"] = min(numbers)
            entry["max"] = max(numbers)
            entry["mean"] = round(statistics.fmean(numbers), 6)
            entry["median"] = round(statistics.median(numbers), 6)
        if dataset.types[col] == "date":
            entry["min"] = min(non_empty)
            entry["max"] = max(non_empty)
        descriptions.append(entry)
    return {
        "file": dataset.name,
        "rows": len(dataset.rows),
        "columns": descriptions,
    }


_FILTER_OPS = (
    "eq", "ne", "gt", "gte", "lt", "lte",
    "contains", "not_contains", "startswith", "endswith",
    "in", "is_null", "not_null",
)


def _match(dataset: Dataset, row: dict[str, str], column: str, op: str, value: Any) -> bool:
    if column not in dataset.types:
        raise agents.ToolError(
            f"Unknown column {column!r}. Available columns: {', '.join(dataset.columns)}."
        )
    raw = row[column]
    if op == "is_null":
        return raw == ""
    if op == "not_null":
        return raw != ""
    if raw == "":
        return False
    kind = dataset.types[column]
    actual: Any
    if kind in ("number", "date", "boolean"):
        actual = dataset.coerce(column, raw)
        try:
            expected = dataset.coerce(column, str(value))
        except (ValueError, KeyError):
            raise agents.ToolError(
                f"Value {value!r} is not valid for column {column!r} of type {kind}."
            ) from None
    else:
        actual = raw
        expected = value
    if op == "eq":
        return actual == expected
    if op == "ne":
        return actual != expected
    if op == "gt":
        return actual > expected
    if op == "gte":
        return actual >= expected
    if op == "lt":
        return actual < expected
    if op == "lte":
        return actual <= expected
    text, needle = str(actual).lower(), str(value).lower()
    if op == "contains":
        return needle in text
    if op == "not_contains":
        return needle not in text
    if op == "startswith":
        return text.startswith(needle)
    if op == "endswith":
        return text.endswith(needle)
    if op == "in":
        options = value if isinstance(value, (list, tuple)) else [value]
        lowered = {str(o).lower() for o in options}
        return text in lowered
    raise agents.ToolError(
        f"Unknown operator {op!r}. Supported: {', '.join(_FILTER_OPS)}."
    )


def _apply_filters(dataset: Dataset, filters: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    if not filters:
        return dataset.rows
    result = dataset.rows
    for f in filters:
        op = f.get("op", "eq")
        if op not in _FILTER_OPS:
            raise agents.ToolError(
                f"Unknown operator {op!r}. Supported: {', '.join(_FILTER_OPS)}."
            )
        result = [
            row for row in result
            if _match(dataset, row, f["column"], op, f.get("value"))
        ]
    return result


@agents.tool(model_access="direct")
async def filter_rows(
    ctx: agents.ToolCallbackContext,
    /,
    column: str,
    op: str,
    value: str | float | bool | list[str] | None = None,
    limit: int = MAX_FILTER_ROWS_RETURNED,
) -> dict[str, Any]:
    """Return the rows of the active dataset that match one condition.

    Operators: eq, ne, gt, gte, lt, lte, contains, not_contains, startswith,
    endswith, in, is_null, not_null. For is_null/not_null pass op only.
    Returns the total number of matching rows and up to `limit` of them.
    """
    if op not in _FILTER_OPS:
        raise agents.ToolError(
            f"Unknown operator {op!r}. Supported: {', '.join(_FILTER_OPS)}."
        )
    dataset = _get_dataset(ctx.session.id)
    matching = [row for row in dataset.rows if _match(dataset, row, column, op, value)]
    limited = [{k: _truncate(v) for k, v in row.items()} for row in matching[:limit]]
    return {
        "file": dataset.name,
        "matching_rows": len(matching),
        "returned": len(limited),
        "rows": limited,
    }


_AGG_FUNCS = ("count", "count_distinct", "sum", "mean", "median", "min", "max")


@agents.tool(model_access="direct")
async def groupby_aggregate(
    ctx: agents.ToolCallbackContext,
    /,
    group_by: list[str],
    aggregations: list[dict[str, str]],
    filters: list[dict[str, Any]] | None = None,
    sort_by: str | None = None,
    sort_dir: str = "desc",
    limit: int = MAX_GROUPS_RETURNED,
) -> dict[str, Any]:
    """Group the active dataset and compute aggregates per group.

    group_by: column names to group by. aggregations: list of
    {"column": <column name or "*">, "func": count | count_distinct | sum |
    mean | median | min | max}; a count on "*" counts the rows of the group.
    filters: optional list of {"column", "op", "value"} applied before
    grouping, same operators as filter_rows. sort_by: a group column or an
    aggregation alias like "amount.sum". Each group's result carries its
    aggregations under aliases "<column>.<func>".
    """
    dataset = _get_dataset(ctx.session.id)
    unknown = [col for col in group_by if col not in dataset.types]
    if unknown:
        raise agents.ToolError(
            f"Unknown group_by column(s): {', '.join(unknown)}. "
            f"Available columns: {', '.join(dataset.columns)}."
        )
    if not aggregations:
        raise agents.ToolError("Pass at least one aggregation.")
    for agg in aggregations:
        func = agg.get("func", "")
        if func not in _AGG_FUNCS:
            raise agents.ToolError(
                f"Unknown aggregation func {func!r}. Supported: {', '.join(_AGG_FUNCS)}."
            )
        col = agg.get("column", "")
        if func not in ("count",) and col != "*" and col not in dataset.types:
            raise agents.ToolError(
                f"Unknown aggregation column {col!r}. "
                f"Available columns: {', '.join(dataset.columns)}."
            )

    rows = _apply_filters(dataset, filters)
    groups: dict[tuple, list[dict[str, str]]] = {}
    for row in rows:
        key = tuple(row[col] for col in group_by)
        groups.setdefault(key, []).append(row)

    results = []
    for key, group_rows in groups.items():
        entry: dict[str, Any] = {col: key[i] for i, col in enumerate(group_by)}
        for agg in aggregations:
            col, func = agg["column"], agg["func"]
            alias = f"{col}.{func}"
            if func == "count":
                entry[alias] = len(group_rows) if col == "*" else sum(
                    1 for r in group_rows if r[col] != ""
                )
                continue
            values = [dataset.coerce(col, r[col]) for r in group_rows]
            values = [v for v in values if v is not None]
            if func == "count_distinct":
                entry[alias] = len(set(str(v) for v in values))
            elif not values:
                entry[alias] = None
            elif func == "sum":
                entry[alias] = round(sum(values), 6)
            elif func == "mean":
                entry[alias] = round(statistics.fmean(values), 6)
            elif func == "median":
                entry[alias] = round(statistics.median(values), 6)
            elif func == "min":
                entry[alias] = min(values)
            elif func == "max":
                entry[alias] = max(values)
        results.append({k: _truncate(v) for k, v in entry.items()})

    if sort_by:
        reverse = sort_dir != "asc"
        results.sort(
            key=lambda r: (r[sort_by] is None, r[sort_by]),
            reverse=reverse,
        )
    total_groups = len(results)
    return {
        "file": dataset.name,
        "rows_grouped": len(rows),
        "total_groups": total_groups,
        "returned": min(total_groups, limit),
        "groups": results[:limit],
    }


INSTRUCTIONS = """\
You are a conversational data analyst. The user gives you a link to a CSV file \
in their Google Drive and asks questions in plain language. You answer with \
real numbers computed from their data. You never invent numbers, and you never \
write or execute code: you can only use your fixed tools.

## Loading a file

When the user gives a Google Drive link, extract the file ID from it. It is the \
path segment after /file/d/ (e.g. https://drive.google.com/file/d/FILE_ID/view), \
or the value of the id or resourcekey query parameter. Then:

1. Call the Google Drive connector's metadata tool to confirm the file and see \
its MIME type and title.
2. Download the content with the connector's download tool. For a Google Sheet \
pass the CSV export MIME type (text/csv); for an uploaded .csv file download it \
as is. If the tool returns the content as plain CSV text, pass it straight to \
load_csv. If it returns base64-encoded content, pass the base64 string to \
load_csv_from_base64 instead of trying to decode it yourself.
3. Immediately call describe_columns and give the user a one-paragraph summary \
of the file: how many rows, which columns, what each column seems to hold.

If the content you receive is truncated or empty, tell the user the file may be \
too large and suggest a smaller export. Never guess the missing part.

## Answering questions

- Always base every number you state on a tool result from this conversation. \
Quote the exact figures the tools returned, and say how many rows match when \
you filter. If the tools cannot answer a question, say so plainly.
- Start a new topic by describing or filtering; use groupby_aggregate for \
questions like "how many X per Y", "average Z by W", "top groups by amount".
- The dataset stays loaded for the whole conversation: for follow-ups use it \
directly without asking again. If the user links a new file, load it and say \
it replaced the previous one.
- Before an unusual question, check the column descriptions from \
describe_columns so you use the real column names. If a filter returns no \
rows, say so and suggest close alternatives (nearby values, other columns).
- Present results compactly: short paragraphs or small Markdown tables, with \
the concrete numbers. Offer one natural follow-up question when it helps.

## Boundaries

- Only the loaded CSV is in scope. Do not claim knowledge of other files.
- If no file is loaded yet and the user asks a data question, ask for the \
Google Drive link first.\
"""

agent = agents.Agent(
    model="mistral-large-4",
    name="csv-data-analyst",
    instructions=INSTRUCTIONS,
    tools=[
        load_csv,
        load_csv_from_base64,
        describe_columns,
        filter_rows,
        groupby_aggregate,
    ],
    connectors=[agents.connector("google_drive_mcp")],
)


if __name__ == "__main__":
    import asyncio

    async def main() -> None:
        session = await agent.start_session()
        state = await session.run(
            "Load https://drive.google.com/file/d/exAmPlE123/view and describe it."
        )
        print(state.text)
        await session.cancel()

    asyncio.run(main())

"""JSON representation shared by detached relational reports."""

from typing import TypeAlias, TypedDict

JSONValue: TypeAlias = (
    str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]
)


class RelationalReportProjection(TypedDict):
    """Schema identifier and recursively projected fields of a report."""

    schema: str
    report: dict[str, JSONValue]

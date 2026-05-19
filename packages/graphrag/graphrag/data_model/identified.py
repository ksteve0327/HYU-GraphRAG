# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""A package containing the 'Identified' protocol."""

from dataclasses import dataclass


@dataclass
class Identified: # GraphRAG 데이터 모델들의 공통 ID 구조를 정의
    """A protocol for an item with an ID."""

    id: str # 시스템 내부에서 쓰는 고유 ID
    """The ID of the item."""

    short_id: str | None # 프롬프트나 리포트에서 사람이 보기 쉽게 쓰는 ID
    """Human readable ID used to refer to this community in prompts or texts displayed to users, such as in a report text (optional)."""

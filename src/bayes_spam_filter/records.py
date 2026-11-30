from enum import StrEnum

from pydantic import BaseModel, field_validator


class Label(StrEnum):
    SPAM = "spam"
    HAM = "ham"


class Email(BaseModel):
    subject: str = ""
    body: str = ""


class LabeledEmail(Email):
    label: Label

    @field_validator("label", mode="before")
    @classmethod
    def normalize_label(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

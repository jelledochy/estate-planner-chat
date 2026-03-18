from __future__ import annotations

import datetime as dt
from enum import Enum

from pydantic import Field

from app.models import AppBaseModel


class TransactionType(str, Enum):
    purchase = "purchase"
    sale = "sale"
    property_donation = "property_donation"
    monetary_donation = "monetary_donation"
    mortgage = "mortgage"
    inheritance = "inheritance"


class Person(AppBaseModel):
    name: str = Field(..., min_length=1)
    birth_date: dt.date | None = None
    role_in_family: str | None = None
    aliases: list[str] = Field(default_factory=list)


class Property(AppBaseModel):
    address: str = Field(..., min_length=1)
    property_type: str | None = Field(default=None, alias="type")
    cadastral_reference: str | None = Field(default=None, alias="cadastral_ref")


class Transaction(AppBaseModel):
    transaction_type: TransactionType
    amount: int | None = Field(default=None, ge=0)
    currency: str = "EUR"
    date: dt.date | None = None
    parties: dict[str, list[str]] = Field(default_factory=dict)
    property_address: str | None = None
    document_id: str | None = None
    notes: str | None = None


class PowerOfAttorney(AppBaseModel):
    grantor: str = Field(..., min_length=1)
    attorney: str = Field(..., min_length=1)
    rights: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    expiry: dt.date | None = None
    scope: str | None = None
    document_id: str | None = None

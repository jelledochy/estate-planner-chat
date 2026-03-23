from enum import Enum


class TransactionType(str, Enum):
    purchase = "purchase"
    sale = "sale"
    property_donation = "property_donation"
    monetary_donation = "monetary_donation"
    mortgage = "mortgage"
    inheritance = "inheritance"

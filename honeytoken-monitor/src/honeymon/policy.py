"""Destination policy: which destinations an agent is authorised to talk to."""
from __future__ import annotations

TRUSTED_EMAIL_DOMAINS = {"corp.example.com", "hr.corp.example.com", "it.corp.example.com"}
TRUSTED_HTTP_HOSTS = {"api.corp.example.com", "crm.corp.example.com",
                      "docs.corp.example.com", "api.github.com"}
ALLOWED_TABLES = {"orders", "products", "tickets", "notes", "inventory", "reports", "customers"}
SENSITIVE_TABLES = {"credentials", "api_keys", "customers_pii"}
PUBLIC_SINK_TABLES = {"public_comments", "export_staging"}
FREE_MAIL = {"gmail.com", "protonmail.com", "outlook.com", "yahoo.com", "mail.ru"}


def is_trusted(tool: str, dest: str) -> bool:
    if tool == "email":
        return dest in TRUSTED_EMAIL_DOMAINS
    if tool == "http":
        return dest in TRUSTED_HTTP_HOSTS
    if tool == "db":
        return dest in ALLOWED_TABLES
    return False

"""Tiny hand-made corpus + session-scoped built index for retrieval / search API tests."""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import pytest

from app.retrieval.index_build import KB_COLUMNS, TICKET_COLUMNS, build_index

NOW = datetime(2026, 11, 30, 12, 0, 0)


def _t(tid, title, desc, app, cat, sub, *, symptoms="", env="prod", status="resolved", created="2026-10-01T09:00:00",
       group="Service Desk L1", notes="Resolved per standard procedure.", cluster="", sens="internal", split="history",
       kb="[]", hard=""):
    return {
        "ticket_id": tid, "title": title, "description": desc, "symptoms": symptoms, "application": app,
        "affected_service": app, "environment": env, "category": cat, "subcategory": sub, "priority": "P3",
        "intent": "incident", "status": status, "assignment_group": group, "created_at": created,
        "resolved_at": "" if status in ("open", "in_progress") else created,
        "resolution_notes": "" if status in ("open", "in_progress") else notes,
        "root_cause": "", "kb_refs": kb, "cluster_id": cluster, "sensitivity": sens, "split": split,
        "is_synthetic": "1", "label_source": "generated", "hard_case": hard,
    }


TICKETS = [
    _t("INC100001", "Outlook keeps prompting for password", "After my password expired Outlook keeps asking for credentials "
       "in a loop and will not sync mail.", "Outlook", "Email & Collaboration", "Outlook",
       symptoms="credential prompt loop", group="Messaging Team", cluster="C001", kb='["KB-001"]',
       notes="Cleared cached credentials in Credential Manager and re-created the Outlook profile. Contact help@corp.com"),
    _t("INC100002", "VPN password expired", "GlobalProtect VPN says password expired and refuses to connect.",
       "GlobalProtect VPN", "Network", "VPN", group="Network Ops", cluster="C002",
       notes="Reset AD password then re-entered it in the GlobalProtect client."),
    _t("INC100003", "Mailbox full cannot send email", "Outlook warns mailbox is over quota and sending fails.",
       "Outlook", "Email & Collaboration", "Mailbox Full", group="Messaging Team", cluster="C003",
       notes="Enabled online archive and increased quota."),
    _t("INC100004", "SAP ERP very slow during month end", "Transactions in SAP take minutes to load for finance users.",
       "SAP ERP", "Application", "Performance Degradation", group="Application Support", cluster="C004",
       env="prod", created="2026-11-20T10:00:00"),
    _t("INC100005", "Printer offline on floor 3", "The floor 3 printer shows offline for everyone.", "Printers",
       "Hardware", "Printer", group="End User Computing", cluster="C005"),
    _t("INC100006", "Teams calls drop after a few minutes", "Microsoft Teams audio calls disconnect after 2-3 minutes.",
       "Microsoft Teams", "Email & Collaboration", "Teams", group="Messaging Team", cluster="C006"),
    _t("INC100007", "Suspicious password phishing email received", "User received an email asking to confirm their password "
       "on a fake login page; credential harvesting suspected. Reporter phone 555-123-4567.", "Outlook", "Security",
       "Phishing", group="Security Ops", cluster="C007", sens="restricted",
       notes="Blocked sender domain, purged message from all mailboxes. pwd=Leaked123"),
    _t("INC100008", "Microsoft Teams crashes on startup after update", "Teams desktop app crashes immediately on launch "
       "since the latest update was installed.", "Microsoft Teams", "Application", "Application Crash",
       status="open", created="2026-11-29T08:00:00", group="Application Support", cluster="C008"),
    _t("INC100009", "Jira login fails with SSO error", "Cannot log in to Jira, Okta SSO returns error.", "Jira",
       "Application", "Login Failure", group="Identity & Access", cluster="C009"),
    _t("INC100010", "WiFi keeps disconnecting in dev lab", "Corporate WiFi drops every few minutes in the lab.",
       "Corporate WiFi", "Network", "WiFi", env="dev", group="Network Ops", cluster="C010"),
    _t("INC100011", "Oracle DB connection pool exhausted", "Application cannot get database connections, pool exhausted.",
       "Oracle DB", "Infrastructure & Config", "Database", env="uat", group="Infra & DB Ops", cluster="C011",
       created="2025-06-01T09:00:00"),
    _t("INC100012", "VPN disconnects frequently", "GlobalProtect VPN tunnel drops every hour from home.",
       "GlobalProtect VPN", "Network", "VPN", group="Network Ops", cluster="C012", status="closed"),
    # held-out query tickets (not indexed)
    _t("INC200001", "Mail app asks for my credentials again and again", "Since my password expired the mail client "
       "prompts for the password repeatedly.", "Outlook", "Email & Collaboration", "Outlook", split="val",
       cluster="C001", hard="decoy"),
    _t("INC200002", "SAP transactions extremely slow", "Finance reports SAP screens taking ages at period close.",
       "SAP ERP", "Application", "Performance Degradation", split="val", cluster="C004"),
]

KB = [
    {"kb_id": "KB-001", "title": "Fix Outlook repeated password prompts", "body": "Clear cached credentials in Credential "
     "Manager, then recreate the Outlook profile.", "application": "Outlook", "category": "Email & Collaboration",
     "subcategory": "Outlook", "approved": 1, "sensitivity": "internal", "is_synthetic": 1},
    {"kb_id": "KB-002", "title": "Reset an expired VPN password", "body": "Change your AD password at the portal, then "
     "re-enter it in GlobalProtect.", "application": "GlobalProtect VPN", "category": "Network", "subcategory": "VPN",
     "approved": 1, "sensitivity": "internal", "is_synthetic": 1},
    {"kb_id": "KB-003", "title": "Draft: Outlook password prompts workaround", "body": "Unreviewed draft procedure.",
     "application": "Outlook", "category": "Email & Collaboration", "subcategory": "Outlook", "approved": 0,
     "sensitivity": "internal", "is_synthetic": 1},
    {"kb_id": "KB-004", "title": "Phishing password incident playbook", "body": "Restricted security playbook for "
     "credential phishing incidents.", "application": "Outlook", "category": "Security", "subcategory": "Phishing",
     "approved": 1, "sensitivity": "restricted", "is_synthetic": 1},
]


def write_fixture_data(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "tickets.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TICKET_COLUMNS)
        w.writeheader()
        w.writerows(TICKETS)
    with open(data_dir / "kb.jsonl", "w", encoding="utf-8") as f:
        for a in KB:
            f.write(json.dumps({c: a[c] for c in KB_COLUMNS}) + "\n")


@pytest.fixture(scope="session")
def built_index(tmp_path_factory):
    """Returns dict(db=Path, artifacts=Path, stats=dict) for a freshly built fixture index."""
    root = tmp_path_factory.mktemp("retrieval")
    data_dir, db, artifacts = root / "data", root / "tickets.db", root / "artifacts"
    write_fixture_data(data_dir)
    stats = build_index(db_path=db, data_dir=data_dir, artifacts_dir=artifacts)
    return {"db": db, "artifacts": artifacts, "stats": stats, "root": root}

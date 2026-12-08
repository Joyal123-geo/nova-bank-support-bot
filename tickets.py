"""Mock support ticket creation and local JSON persistence."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import List, Optional
import uuid

import config


@dataclass
class SupportTicket:
    ticket_id: str
    created_at: str
    intent: str
    priority: str
    status: str
    summary: str
    category: str
    notes: str = ""


def _load_raw(path: Path = config.TICKETS_FILE) -> List[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_raw(items: List[dict], path: Path = config.TICKETS_FILE) -> None:
    path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")


def create_ticket(
    masked_summary: str,
    intent: str,
    priority: str = "P3-Normal",
    category: str = "general",
    notes: str = "",
    tickets_path: Path = config.TICKETS_FILE,
) -> SupportTicket:
    """Create and persist a mock support ticket using masked query text."""
    now = datetime.now(timezone.utc)
    ticket_id = f"NOVA-{now.strftime('%Y%m%d')}-{uuid.uuid4().hex[:4].upper()}"
    ticket = SupportTicket(
        ticket_id=ticket_id,
        created_at=now.isoformat(timespec="seconds"),
        intent=intent,
        priority=priority,
        status="OPEN",
        summary=masked_summary[:300],
        category=category,
        notes=notes,
    )
    items = _load_raw(tickets_path)
    items.insert(0, asdict(ticket))
    _save_raw(items, tickets_path)
    return ticket


def list_tickets(tickets_path: Path = config.TICKETS_FILE) -> List[SupportTicket]:
    """Return all stored tickets ordered newest first."""
    return [SupportTicket(**item) for item in _load_raw(tickets_path)]


def update_ticket_status(
    ticket_id: str,
    status: str,
    tickets_path: Path = config.TICKETS_FILE,
) -> Optional[SupportTicket]:
    """Update the status of an existing ticket."""
    items = _load_raw(tickets_path)
    for item in items:
        if item.get("ticket_id") == ticket_id:
            item["status"] = status
            _save_raw(items, tickets_path)
            return SupportTicket(**item)
    return None

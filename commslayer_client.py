"""
Commslayer API client for fetching tickets and posting replies.
"""
import hashlib
import hmac
import os
from dataclasses import dataclass
from typing import Optional
import httpx


@dataclass
class Ticket:
    id: str
    subject: str
    body: str
    customer_name: str
    customer_email: str
    status: str
    created_at: str
    channel: str  # email, chat, social, etc.
    tags: list[str]
    metadata: dict


@dataclass
class TicketReply:
    ticket_id: str
    body: str
    is_internal_note: bool = False
    suggested: bool = True  # marks as a suggested reply (not auto-sent)


class CommslayerError(Exception):
    pass


class CommslayerClient:
    """Client for the Commslayer customer support platform."""

    def __init__(self):
        self.api_key = os.getenv("COMMSLAYER_API_KEY", "")
        self.base_url = os.getenv("COMMSLAYER_BASE_URL", "https://api.commslayer.com")
        self.webhook_secret = os.getenv("WEBHOOK_SECRET", "")

    def verify_webhook_signature(self, payload: bytes, signature: str) -> bool:
        """Verify that a webhook request came from Commslayer."""
        if not self.webhook_secret:
            # Skip verification if no secret configured (development mode)
            return True
        expected = hmac.new(
            self.webhook_secret.encode(),
            payload,
            hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(f"sha256={expected}", signature)

    def parse_webhook_payload(self, payload: dict) -> Ticket:
        """Parse a Commslayer webhook payload into a Ticket object."""
        # Commslayer webhook structure
        ticket_data = payload.get("ticket", payload)
        customer = ticket_data.get("customer", {})
        return Ticket(
            id=str(ticket_data.get("id", ticket_data.get("ticket_id", ""))),
            subject=ticket_data.get("subject", ""),
            body=ticket_data.get("body", ticket_data.get("message", ticket_data.get("content", ""))),
            customer_name=customer.get("name", ticket_data.get("customer_name", "Unknown")),
            customer_email=customer.get("email", ticket_data.get("customer_email", "")),
            status=ticket_data.get("status", "open"),
            created_at=ticket_data.get("created_at", ""),
            channel=ticket_data.get("channel", "email"),
            tags=ticket_data.get("tags", []),
            metadata=ticket_data.get("metadata", {}),
        )

    async def get_ticket(self, ticket_id: str) -> Ticket:
        """Fetch a specific ticket by ID."""
        async with httpx.AsyncClient() as client:
            try:
                response = await client.get(
                    f"{self.base_url}/v1/tickets/{ticket_id}",
                    headers=self._headers(),
                    timeout=10.0,
                )
                response.raise_for_status()
                return self.parse_webhook_payload(response.json())
            except httpx.HTTPStatusError as e:
                raise CommslayerError(f"Failed to fetch ticket {ticket_id}: {e}")

    async def post_reply(self, reply: TicketReply) -> dict:
        """Post a suggested reply to a ticket."""
        async with httpx.AsyncClient() as client:
            try:
                payload = {
                    "body": reply.body,
                    "internal": reply.is_internal_note,
                    "suggested": reply.suggested,
                }
                response = await client.post(
                    f"{self.base_url}/v1/tickets/{reply.ticket_id}/replies",
                    headers=self._headers(),
                    json=payload,
                    timeout=10.0,
                )
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as e:
                raise CommslayerError(f"Failed to post reply to ticket {reply.ticket_id}: {e}")

    async def add_internal_note(self, ticket_id: str, note: str) -> dict:
        """Add an internal note to a ticket (not visible to customer)."""
        reply = TicketReply(
            ticket_id=ticket_id,
            body=note,
            is_internal_note=True,
            suggested=False,
        )
        return await self.post_reply(reply)

    async def update_ticket_tags(self, ticket_id: str, tags: list[str]) -> dict:
        """Update tags on a ticket."""
        async with httpx.AsyncClient() as client:
            try:
                response = await client.patch(
                    f"{self.base_url}/v1/tickets/{ticket_id}",
                    headers=self._headers(),
                    json={"tags": tags},
                    timeout=10.0,
                )
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as e:
                raise CommslayerError(f"Failed to update tags on ticket {ticket_id}: {e}")

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

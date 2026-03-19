"""
Test script — demonstrates the CS AI agent processing sample tickets.
Run with: python test_agent.py
"""
import asyncio
import os
from dotenv import load_dotenv

load_dotenv()

from commslayer_client import Ticket
from cs_agent import CSAgent


SAMPLE_TICKETS = [
    Ticket(
        id="TEST-001",
        subject="Where is my order?",
        body=(
            "Hi, I placed an order (ORD-001) about 3 days ago and I haven't "
            "received any update. Can you tell me the status? I'm getting worried. "
            "Thanks, Alice"
        ),
        customer_name="Alice Johnson",
        customer_email="alice@example.com",
        status="open",
        created_at="2024-01-15T10:00:00Z",
        channel="email",
        tags=["order-inquiry"],
        metadata={},
    ),
    Ticket(
        id="TEST-002",
        subject="I want to return my laptop stand",
        body=(
            "Hello, I received my order ORD-002 but I'd like to return the laptop stand. "
            "It doesn't fit my desk setup. How do I proceed with a return? - Bob"
        ),
        customer_name="Bob Smith",
        customer_email="bob@example.com",
        status="open",
        created_at="2024-01-15T11:00:00Z",
        channel="chat",
        tags=[],
        metadata={},
    ),
    Ticket(
        id="TEST-003",
        subject="My package was delivered but it's empty!",
        body=(
            "This is really frustrating. My order ORD-003 arrived today but the "
            "box was completely empty. The USB-C hub and HDMI cable I ordered are "
            "not inside. This is unacceptable. I need a full refund or replacement immediately."
        ),
        customer_name="Carol White",
        customer_email="carol@example.com",
        status="open",
        created_at="2024-01-15T12:00:00Z",
        channel="email",
        tags=["urgent"],
        metadata={},
    ),
    Ticket(
        id="TEST-004",
        subject="Question about my cancelled order",
        body=(
            "Hi, I see that my order ORD-004 was cancelled. I didn't request this! "
            "Can you tell me what happened and help me re-order? Thanks"
        ),
        customer_name="David Lee",
        customer_email="david@example.com",
        status="open",
        created_at="2024-01-15T13:00:00Z",
        channel="email",
        tags=[],
        metadata={},
    ),
    Ticket(
        id="TEST-005",
        subject="Do you offer student discounts?",
        body=(
            "Hello! I'm a student and I'm interested in buying some accessories. "
            "Do you offer any student discounts or promotions? Thanks!"
        ),
        customer_name="Emma Davis",
        customer_email="emma@university.edu",
        status="open",
        created_at="2024-01-15T14:00:00Z",
        channel="email",
        tags=[],
        metadata={},
    ),
]


async def run_tests():
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY environment variable not set.")
        print("Copy .env.example to .env and add your API key.")
        return

    agent = CSAgent()
    print("=" * 60)
    print("CS AI Agent — Ticket Processing Demo")
    print("=" * 60)

    for ticket in SAMPLE_TICKETS:
        print(f"\n{'─' * 60}")
        print(f"Ticket: {ticket.id} | {ticket.subject}")
        print(f"From: {ticket.customer_name} <{ticket.customer_email}>")
        print(f"Message: {ticket.body[:100]}...")
        print()

        result = await agent.process_ticket(ticket)

        print(f"Category: {result['category']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Orders looked up: {result['orders_found'] or 'none'}")
        print()
        print("Suggested Reply:")
        print("─" * 40)
        print(result["suggested_reply"])
        print()


if __name__ == "__main__":
    asyncio.run(run_tests())

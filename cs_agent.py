"""
CS AI Agent — uses Claude with tool use to analyze tickets and generate
suggested replies based on order status.
"""
import json
import re
from typing import Optional
import anthropic

from commslayer_client import Ticket
from order_service import Order, OrderService, OrderServiceError


SYSTEM_PROMPT = """You are a helpful and empathetic customer support agent for an e-commerce company.
Your job is to analyze incoming customer support tickets and generate professional, helpful reply suggestions.

When a customer mentions an order, you MUST use the get_order_status tool to look up the current order details before writing a reply.
You may also use extract_order_ids to identify order IDs mentioned in the ticket text.

Guidelines for your replies:
- Be warm, professional, and empathetic
- Address the customer by name when possible
- Always look up order status before answering order-related questions
- Provide specific, accurate information based on the actual order data
- If an order is shipped, include tracking information
- If an order is delayed or has issues, acknowledge it and offer solutions
- Keep replies concise but complete — avoid unnecessary filler
- If you cannot find an order, ask the customer to verify the order number
- Sign off as "Customer Support Team"

Ticket categories you handle:
- Order status inquiries
- Shipping and delivery questions
- Returns and refunds
- Product issues
- General inquiries
"""

ORDER_ID_PATTERNS = [
    r'\b(ORD-\d+)\b',
    r'\b(ORDER[-_]\d{3,})\b',
    r'\border\s+(?:number|#|id|no\.?)\s*:?\s*([A-Z0-9][-A-Z0-9]{3,})\b',
    r'#(ORD[-A-Z0-9]{3,})',
]


def extract_order_ids_from_text(text: str) -> list[str]:
    """Extract potential order IDs from ticket text."""
    found = set()
    for pattern in ORDER_ID_PATTERNS:
        matches = re.findall(pattern, text, re.IGNORECASE)
        found.update(m.upper() for m in matches)
    return list(found)


class CSAgent:
    """Customer Support AI Agent powered by Claude."""

    def __init__(self):
        self.client = anthropic.Anthropic()
        self.order_service = OrderService()
        self.tools = self._define_tools()

    def _define_tools(self) -> list[dict]:
        return [
            {
                "name": "get_order_status",
                "description": (
                    "Look up the status and details of a customer order by order ID. "
                    "Returns order status, items, tracking info, and estimated delivery. "
                    "Always call this before answering any order-related question."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The order ID to look up (e.g., ORD-001, ORDER-12345)",
                        }
                    },
                    "required": ["order_id"],
                },
            },
            {
                "name": "extract_order_ids",
                "description": (
                    "Extract all order IDs mentioned in the customer ticket text. "
                    "Use this first to identify which orders to look up."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "The ticket text to scan for order IDs",
                        }
                    },
                    "required": ["text"],
                },
            },
        ]

    async def _execute_tool(self, name: str, tool_input: dict) -> str:
        """Execute a tool call and return the result as a string."""
        if name == "extract_order_ids":
            ids = extract_order_ids_from_text(tool_input["text"])
            if ids:
                return f"Found order IDs: {', '.join(ids)}"
            return "No order IDs found in the text."

        if name == "get_order_status":
            order_id = tool_input["order_id"]
            try:
                order = await self.order_service.get_order(order_id)
                if order is None:
                    return f"Order {order_id} not found. The order ID may be incorrect."
                return self.order_service.format_order_for_agent(order)
            except OrderServiceError as e:
                return f"Error fetching order {order_id}: {e}"

        return f"Unknown tool: {name}"

    async def process_ticket(self, ticket: Ticket) -> dict:
        """
        Process a support ticket and return a suggested reply.

        Returns a dict with:
          - suggested_reply: str
          - orders_found: list of order IDs that were looked up
          - category: str (detected ticket category)
          - confidence: str (high/medium/low)
        """
        ticket_context = (
            f"TICKET ID: {ticket.id}\n"
            f"FROM: {ticket.customer_name} ({ticket.customer_email})\n"
            f"CHANNEL: {ticket.channel}\n"
            f"SUBJECT: {ticket.subject}\n"
            f"MESSAGE:\n{ticket.body}"
        )

        messages: list[dict] = [
            {"role": "user", "content": ticket_context}
        ]

        orders_found: list[str] = []

        # Agentic loop — keep going until Claude stops calling tools
        while True:
            response = self.client.messages.create(
                model="claude-opus-4-6",
                max_tokens=2048,
                system=SYSTEM_PROMPT,
                tools=self.tools,
                messages=messages,
            )

            if response.stop_reason == "end_turn":
                # Extract final reply text
                reply_text = ""
                for block in response.content:
                    if block.type == "text":
                        reply_text += block.text

                category = self._detect_category(ticket.subject, ticket.body)
                confidence = "high" if orders_found else "medium"

                return {
                    "suggested_reply": reply_text.strip(),
                    "orders_found": orders_found,
                    "category": category,
                    "confidence": confidence,
                    "ticket_id": ticket.id,
                }

            # Claude wants to call tools — execute them
            tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
            if not tool_use_blocks:
                break

            # Append assistant message with tool calls
            messages.append({"role": "assistant", "content": response.content})

            # Execute all tool calls and collect results
            tool_results = []
            for tool_block in tool_use_blocks:
                result = await self._execute_tool(tool_block.name, tool_block.input)

                # Track discovered order IDs
                if tool_block.name == "get_order_status":
                    order_id = tool_block.input.get("order_id", "")
                    if order_id and "not found" not in result.lower():
                        orders_found.append(order_id)

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_block.id,
                    "content": result,
                })

            messages.append({"role": "user", "content": tool_results})

        # Fallback if loop exits unexpectedly
        return {
            "suggested_reply": "Thank you for contacting us. Our team will review your request and get back to you shortly.",
            "orders_found": orders_found,
            "category": "general",
            "confidence": "low",
            "ticket_id": ticket.id,
        }

    def _detect_category(self, subject: str, body: str) -> str:
        """Heuristically detect the ticket category."""
        text = (subject + " " + body).lower()
        if any(w in text for w in ["track", "shipping", "delivery", "arrive", "where is"]):
            return "shipping_inquiry"
        if any(w in text for w in ["refund", "return", "money back", "cancel"]):
            return "refund_return"
        if any(w in text for w in ["order", "purchase", "bought"]):
            return "order_inquiry"
        if any(w in text for w in ["broken", "defect", "damage", "wrong item", "missing"]):
            return "product_issue"
        return "general_inquiry"

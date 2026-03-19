"""
Order service client for fetching order status and details.
Replace the mock data with actual calls to your order management system.
"""
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional
import httpx


@dataclass
class OrderItem:
    name: str
    quantity: int
    price: float
    sku: str


@dataclass
class Order:
    order_id: str
    customer_name: str
    customer_email: str
    status: str  # pending, processing, shipped, delivered, cancelled, refunded
    items: list[OrderItem]
    total: float
    created_at: str
    updated_at: str
    tracking_number: Optional[str] = None
    carrier: Optional[str] = None
    estimated_delivery: Optional[str] = None
    notes: Optional[str] = None


# Mock order database for demonstration
MOCK_ORDERS: dict[str, dict] = {
    "ORD-001": {
        "order_id": "ORD-001",
        "customer_name": "Alice Johnson",
        "customer_email": "alice@example.com",
        "status": "shipped",
        "items": [
            {"name": "Wireless Headphones", "quantity": 1, "price": 79.99, "sku": "WH-100"},
            {"name": "Phone Case", "quantity": 2, "price": 14.99, "sku": "PC-200"},
        ],
        "total": 109.97,
        "created_at": (datetime.now() - timedelta(days=3)).isoformat(),
        "updated_at": (datetime.now() - timedelta(days=1)).isoformat(),
        "tracking_number": "1Z999AA10123456784",
        "carrier": "UPS",
        "estimated_delivery": (datetime.now() + timedelta(days=2)).strftime("%Y-%m-%d"),
    },
    "ORD-002": {
        "order_id": "ORD-002",
        "customer_name": "Bob Smith",
        "customer_email": "bob@example.com",
        "status": "processing",
        "items": [
            {"name": "Laptop Stand", "quantity": 1, "price": 49.99, "sku": "LS-300"},
        ],
        "total": 49.99,
        "created_at": (datetime.now() - timedelta(days=1)).isoformat(),
        "updated_at": datetime.now().isoformat(),
        "tracking_number": None,
        "carrier": None,
        "estimated_delivery": (datetime.now() + timedelta(days=5)).strftime("%Y-%m-%d"),
    },
    "ORD-003": {
        "order_id": "ORD-003",
        "customer_name": "Carol White",
        "customer_email": "carol@example.com",
        "status": "delivered",
        "items": [
            {"name": "USB-C Hub", "quantity": 1, "price": 39.99, "sku": "UH-400"},
            {"name": "HDMI Cable", "quantity": 1, "price": 12.99, "sku": "HC-500"},
        ],
        "total": 52.98,
        "created_at": (datetime.now() - timedelta(days=10)).isoformat(),
        "updated_at": (datetime.now() - timedelta(days=2)).isoformat(),
        "tracking_number": "1Z999AA10123456785",
        "carrier": "FedEx",
        "estimated_delivery": (datetime.now() - timedelta(days=2)).strftime("%Y-%m-%d"),
    },
    "ORD-004": {
        "order_id": "ORD-004",
        "customer_name": "David Lee",
        "customer_email": "david@example.com",
        "status": "cancelled",
        "items": [
            {"name": "Mechanical Keyboard", "quantity": 1, "price": 129.99, "sku": "MK-600"},
        ],
        "total": 129.99,
        "created_at": (datetime.now() - timedelta(days=5)).isoformat(),
        "updated_at": (datetime.now() - timedelta(days=4)).isoformat(),
        "notes": "Customer requested cancellation",
    },
}


class OrderServiceError(Exception):
    pass


class OrderService:
    """Client for the order management system."""

    def __init__(self):
        self.base_url = os.getenv("ORDER_SERVICE_URL", "")
        self.api_key = os.getenv("ORDER_SERVICE_API_KEY", "")
        self.use_mock = not self.base_url

    async def get_order(self, order_id: str) -> Optional[Order]:
        """Fetch order details by order ID."""
        if self.use_mock:
            return self._get_mock_order(order_id)
        return await self._fetch_order_from_api(order_id)

    def _get_mock_order(self, order_id: str) -> Optional[Order]:
        """Return mock order data for testing."""
        order_id_upper = order_id.upper()
        data = MOCK_ORDERS.get(order_id_upper)
        if not data:
            return None

        items = [
            OrderItem(
                name=item["name"],
                quantity=item["quantity"],
                price=item["price"],
                sku=item["sku"],
            )
            for item in data["items"]
        ]
        return Order(
            order_id=data["order_id"],
            customer_name=data["customer_name"],
            customer_email=data["customer_email"],
            status=data["status"],
            items=items,
            total=data["total"],
            created_at=data["created_at"],
            updated_at=data["updated_at"],
            tracking_number=data.get("tracking_number"),
            carrier=data.get("carrier"),
            estimated_delivery=data.get("estimated_delivery"),
            notes=data.get("notes"),
        )

    async def _fetch_order_from_api(self, order_id: str) -> Optional[Order]:
        """Fetch order from the real order management API."""
        async with httpx.AsyncClient() as client:
            try:
                response = await client.get(
                    f"{self.base_url}/orders/{order_id}",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=10.0,
                )
                if response.status_code == 404:
                    return None
                response.raise_for_status()
                data = response.json()
                items = [
                    OrderItem(
                        name=item["name"],
                        quantity=item["quantity"],
                        price=item["price"],
                        sku=item.get("sku", ""),
                    )
                    for item in data.get("items", [])
                ]
                return Order(
                    order_id=data["order_id"],
                    customer_name=data["customer_name"],
                    customer_email=data["customer_email"],
                    status=data["status"],
                    items=items,
                    total=data["total"],
                    created_at=data["created_at"],
                    updated_at=data["updated_at"],
                    tracking_number=data.get("tracking_number"),
                    carrier=data.get("carrier"),
                    estimated_delivery=data.get("estimated_delivery"),
                    notes=data.get("notes"),
                )
            except httpx.HTTPStatusError as e:
                raise OrderServiceError(f"Failed to fetch order {order_id}: {e}")
            except httpx.RequestError as e:
                raise OrderServiceError(f"Network error fetching order {order_id}: {e}")

    def format_order_for_agent(self, order: Order) -> str:
        """Format order data as a readable string for the AI agent."""
        lines = [
            f"Order ID: {order.order_id}",
            f"Customer: {order.customer_name} ({order.customer_email})",
            f"Status: {order.status.upper()}",
            f"Order Date: {order.created_at[:10]}",
            f"Last Updated: {order.updated_at[:10]}",
            "",
            "Items:",
        ]
        for item in order.items:
            lines.append(f"  - {item.name} (SKU: {item.sku}) x{item.quantity} @ ${item.price:.2f}")
        lines.append(f"Total: ${order.total:.2f}")

        if order.tracking_number:
            lines.append(f"\nTracking: {order.tracking_number} via {order.carrier}")
        if order.estimated_delivery:
            lines.append(f"Estimated Delivery: {order.estimated_delivery}")
        if order.notes:
            lines.append(f"Notes: {order.notes}")

        return "\n".join(lines)

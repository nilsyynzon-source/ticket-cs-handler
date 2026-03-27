"""
CS AI Ticket Handler — FastAPI application

Receives webhooks from Commslayer, processes tickets with the CS AI agent,
and posts suggested replies back to Commslayer.
"""
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from commslayer_client import CommslayerClient, Ticket, TicketReply
from cs_agent import CSAgent
from airbnb_review_agent import AirbnbReviewAgent

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("cs_handler")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("CS AI Ticket Handler starting up...")
    yield
    logger.info("CS AI Ticket Handler shutting down.")


app = FastAPI(
    title="CS AI Ticket Handler",
    description="AI-powered customer support ticket handler using Claude",
    version="1.0.0",
    lifespan=lifespan,
)

commslayer = CommslayerClient()
agent = CSAgent()
review_agent = AirbnbReviewAgent()


# ── Webhook endpoint ─────────────────────────────────────────────────────────

@app.post("/webhook/commslayer")
async def commslayer_webhook(request: Request, background_tasks: BackgroundTasks):
    """
    Receives incoming ticket webhooks from Commslayer.
    Validates the signature, then processes the ticket asynchronously.
    """
    body = await request.body()
    signature = request.headers.get("X-Commslayer-Signature", "")

    if not commslayer.verify_webhook_signature(body, signature):
        logger.warning("Invalid webhook signature received")
        raise HTTPException(status_code=401, detail="Invalid signature")

    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    # Only process new/open tickets
    event_type = payload.get("event", payload.get("type", "ticket.created"))
    if event_type not in ("ticket.created", "ticket.updated", "new_ticket"):
        return {"status": "ignored", "reason": f"event type '{event_type}' not handled"}

    ticket = commslayer.parse_webhook_payload(payload)
    logger.info(f"Received ticket {ticket.id} from {ticket.customer_email}")

    # Process in the background so we return 200 quickly to Commslayer
    background_tasks.add_task(process_and_reply, ticket)
    return {"status": "accepted", "ticket_id": ticket.id}


async def process_and_reply(ticket: Ticket):
    """Background task: run the agent and post the suggested reply."""
    try:
        logger.info(f"Processing ticket {ticket.id}...")
        result = await agent.process_ticket(ticket)

        logger.info(
            f"Ticket {ticket.id} processed — category={result['category']}, "
            f"orders={result['orders_found']}, confidence={result['confidence']}"
        )

        # Post suggested reply to Commslayer
        reply = TicketReply(
            ticket_id=ticket.id,
            body=result["suggested_reply"],
            is_internal_note=False,
            suggested=True,
        )
        await commslayer.post_reply(reply)
        logger.info(f"Suggested reply posted to ticket {ticket.id}")

        # Add internal metadata note for the support team
        meta_note = (
            f"[AI Agent] Category: {result['category']} | "
            f"Confidence: {result['confidence']} | "
            f"Orders referenced: {', '.join(result['orders_found']) or 'none'}"
        )
        await commslayer.add_internal_note(ticket.id, meta_note)

    except Exception as exc:
        logger.error(f"Failed to process ticket {ticket.id}: {exc}", exc_info=True)


# ── Manual trigger endpoint ──────────────────────────────────────────────────

class ManualTicketRequest(BaseModel):
    ticket_id: str
    subject: str
    body: str
    customer_name: str
    customer_email: str
    channel: str = "email"
    tags: list[str] = []


@app.post("/tickets/process")
async def process_ticket_manually(req: ManualTicketRequest):
    """
    Manually trigger ticket processing (useful for testing without webhooks).
    Returns the suggested reply directly.
    """
    ticket = Ticket(
        id=req.ticket_id,
        subject=req.subject,
        body=req.body,
        customer_name=req.customer_name,
        customer_email=req.customer_email,
        status="open",
        created_at="",
        channel=req.channel,
        tags=req.tags,
        metadata={},
    )

    try:
        result = await agent.process_ticket(ticket)
        return result
    except Exception as exc:
        logger.error(f"Error processing ticket {req.ticket_id}: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


# ── Airbnb review endpoints ───────────────────────────────────────────────────

class ReviewAnalyzeRequest(BaseModel):
    review_text: str
    guest_name: Optional[str] = None
    star_rating: Optional[int] = None


class ReviewRespondRequest(BaseModel):
    review_text: str
    guest_name: Optional[str] = None
    property_name: Optional[str] = None
    star_rating: Optional[int] = None


class ReviewProcessRequest(BaseModel):
    review_text: str
    guest_name: Optional[str] = None
    property_name: Optional[str] = None
    star_rating: Optional[int] = None


@app.post("/reviews/analyze")
async def analyze_review(req: ReviewAnalyzeRequest):
    """
    Analyze the sentiment and key themes of an Airbnb guest review.
    Returns structured sentiment data: overall sentiment, score, themes,
    praise/complaint points, and improvement suggestions.
    """
    try:
        analysis = review_agent.analyze_review(
            review_text=req.review_text,
            guest_name=req.guest_name,
            star_rating=req.star_rating,
        )
        return analysis
    except Exception as exc:
        logger.error(f"Error analyzing review: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/reviews/respond")
async def respond_to_review(req: ReviewRespondRequest):
    """
    Generate a professional host response to an Airbnb guest review.
    The response is personalized, warm, and addresses specific review content.
    """
    try:
        host_response = review_agent.write_response(
            review_text=req.review_text,
            guest_name=req.guest_name,
            property_name=req.property_name,
            star_rating=req.star_rating,
        )
        return {"host_response": host_response}
    except Exception as exc:
        logger.error(f"Error generating review response: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/reviews/process")
async def process_review(req: ReviewProcessRequest):
    """
    Full pipeline: analyze a guest review AND generate a ready-to-post host response.
    Returns the full analysis plus the suggested host response.
    """
    try:
        result = review_agent.process_review(
            review_text=req.review_text,
            guest_name=req.guest_name,
            property_name=req.property_name,
            star_rating=req.star_rating,
        )
        return result
    except Exception as exc:
        logger.error(f"Error processing review: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


# ── Health check ─────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "cs-ai-ticket-handler",
        "anthropic_key_set": bool(os.getenv("ANTHROPIC_API_KEY")),
        "commslayer_key_set": bool(os.getenv("COMMSLAYER_API_KEY")),
        "order_service_mode": "mock" if not os.getenv("ORDER_SERVICE_URL") else "live",
    }


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=True,
    )

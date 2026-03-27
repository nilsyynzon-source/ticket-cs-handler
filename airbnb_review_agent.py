"""
Airbnb Review Analyzer & Response Writer — uses Claude to analyze guest review
sentiment and generate professional host responses.
"""
import json
from typing import Optional
import anthropic


ANALYZER_SYSTEM_PROMPT = """You are an expert Airbnb review analyst. Your job is to deeply analyze
guest reviews and extract structured sentiment insights.

For every review you analyze, return a JSON object with EXACTLY this structure:
{
  "sentiment": "positive" | "negative" | "neutral" | "mixed",
  "score": <integer 1–10, where 10 is extremely positive>,
  "summary": "<one sentence capturing the overall impression>",
  "themes": {
    "cleanliness": "positive" | "negative" | "neutral" | "not_mentioned",
    "communication": "positive" | "negative" | "neutral" | "not_mentioned",
    "check_in": "positive" | "negative" | "neutral" | "not_mentioned",
    "accuracy": "positive" | "negative" | "neutral" | "not_mentioned",
    "location": "positive" | "negative" | "neutral" | "not_mentioned",
    "value": "positive" | "negative" | "neutral" | "not_mentioned"
  },
  "praise_points": ["<specific praise 1>", ...],
  "complaint_points": ["<specific complaint 1>", ...],
  "improvement_suggestions": ["<actionable suggestion 1>", ...],
  "guest_emotion": "<one word: delighted | satisfied | neutral | disappointed | frustrated | angry>",
  "would_return_likelihood": "likely" | "unlikely" | "uncertain"
}

Return ONLY the JSON object, no other text.
"""

WRITER_SYSTEM_PROMPT = """You are an experienced Airbnb Superhost writing responses to guest reviews.
Your responses reflect warmth, professionalism, and genuine care.

Guidelines:
- Open by thanking the guest by first name if provided, otherwise say "Thank you for staying with us"
- Keep responses between 3–6 sentences — concise but personal
- For positive reviews: reflect specific things they praised, express genuine gratitude
- For negative/mixed reviews: acknowledge specific issues with empathy, explain any context briefly, mention concrete improvements made or planned — never be defensive
- For neutral reviews: thank them and invite them back
- Reference the property name naturally if provided
- Close warmly (e.g., "Hope to host you again soon!" or "We hope to welcome you back.")
- Never use generic templates — each response must feel tailored to THAT review
- Do NOT use excessive exclamation marks (max 2 per response)
- Do NOT start with "I" as the first word

Return ONLY the response text, no preamble or metadata.
"""


class AirbnbReviewAgent:
    """AI agent for analyzing Airbnb reviews and writing host responses."""

    def __init__(self):
        self.client = anthropic.Anthropic()

    def analyze_review(
        self,
        review_text: str,
        guest_name: Optional[str] = None,
        star_rating: Optional[int] = None,
    ) -> dict:
        """
        Analyze a guest review for sentiment, themes, and key insights.

        Returns a dict with:
          - sentiment, score, summary, themes, praise_points,
            complaint_points, improvement_suggestions,
            guest_emotion, would_return_likelihood
        """
        context_parts = [f"REVIEW TEXT:\n{review_text}"]
        if guest_name:
            context_parts.append(f"GUEST NAME: {guest_name}")
        if star_rating is not None:
            context_parts.append(f"STAR RATING: {star_rating}/5")
        context = "\n".join(context_parts)

        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=ANALYZER_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": context}],
        )

        raw = response.content[0].text.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        analysis = json.loads(raw)
        if guest_name:
            analysis["guest_name"] = guest_name
        if star_rating is not None:
            analysis["star_rating"] = star_rating
        return analysis

    def write_response(
        self,
        review_text: str,
        analysis: Optional[dict] = None,
        guest_name: Optional[str] = None,
        property_name: Optional[str] = None,
        star_rating: Optional[int] = None,
    ) -> str:
        """
        Generate a professional host response to a guest review.

        Returns the response text as a string.
        """
        context_parts = [f"GUEST REVIEW:\n{review_text}"]

        if guest_name:
            context_parts.append(f"GUEST NAME: {guest_name}")
        if property_name:
            context_parts.append(f"PROPERTY NAME: {property_name}")
        if star_rating is not None:
            context_parts.append(f"STAR RATING: {star_rating}/5")
        if analysis:
            context_parts.append(
                f"ANALYSIS INSIGHTS:\n"
                f"- Overall sentiment: {analysis.get('sentiment', 'unknown')}\n"
                f"- Score: {analysis.get('score', 'N/A')}/10\n"
                f"- Praise points: {', '.join(analysis.get('praise_points', []))}\n"
                f"- Complaint points: {', '.join(analysis.get('complaint_points', []))}\n"
                f"- Guest emotion: {analysis.get('guest_emotion', 'unknown')}"
            )

        context = "\n\n".join(context_parts)

        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=512,
            system=WRITER_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": context}],
        )

        return response.content[0].text.strip()

    def process_review(
        self,
        review_text: str,
        guest_name: Optional[str] = None,
        property_name: Optional[str] = None,
        star_rating: Optional[int] = None,
    ) -> dict:
        """
        Full pipeline: analyze a review AND generate a host response.

        Returns a dict with:
          - analysis: full sentiment analysis
          - host_response: ready-to-post response text
          - review_text: original review
        """
        analysis = self.analyze_review(review_text, guest_name, star_rating)
        host_response = self.write_response(
            review_text,
            analysis=analysis,
            guest_name=guest_name,
            property_name=property_name,
            star_rating=star_rating,
        )
        return {
            "review_text": review_text,
            "analysis": analysis,
            "host_response": host_response,
        }

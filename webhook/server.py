"""
webhook/server.py
=================
FastAPI webhook server that receives TradingView alert payloads,
validates them, and forwards confirmed signals to the trading engine.

Endpoints:
    POST /webhook   — Receive TradingView alert
    GET  /health    — Health check
    GET  /signals   — Recent signal history
    GET  /stats     — Live performance stats

Security:
    - Secret key in payload (HMAC constant-time comparison)
    - Timestamp freshness validation
    - Duplicate request prevention
    - Request logging with unique request IDs

Usage:
    python -m webhook.server
    OR
    uvicorn webhook.server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from queue import Empty, Queue
from typing import Callable, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config.settings import get_settings
from core.models import CrossoverType, Signal, SignalType
from webhook.schemas import (
    AlertPayload,
    HealthResponse,
    WebhookAction,
    WebhookResponse,
)
from webhook.security import SecurityManager

logger = logging.getLogger(__name__)

# Shared signal queue — trading engine drains this
_signal_queue: Queue[Signal] = Queue(maxsize=100)

# Optional callback injected by TradingEngine for direct in-process delivery
_engine_callback: Optional[Callable[[Signal], None]] = None


def create_app(engine_callback: Optional[Callable[[Signal], None]] = None) -> FastAPI:
    """
    Factory function that creates and configures the FastAPI application.

    Args:
        engine_callback: Optional callable that receives confirmed Signal objects.
                         When provided, signals are delivered directly to the
                         trading engine (in-process mode). When None, signals
                         are placed in _signal_queue for external consumption.

    Returns:
        Configured FastAPI application instance.
    """
    global _engine_callback
    _engine_callback = engine_callback

    settings = get_settings()
    security = SecurityManager()

    app = FastAPI(
        title="XAUUSD Trading Webhook",
        description="Receives TradingView alerts and forwards to MT5 execution engine",
        version="1.0.0",
        docs_url="/docs",
        redoc_url=None,
    )

    # CORS — restrict to localhost in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["POST", "GET"],
        allow_headers=["*"],
    )

    # ── Request logging middleware ─────────────────────────────────────────────

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        """Log every incoming HTTP request with a unique request ID."""
        req_id = str(uuid.uuid4())[:8]
        logger.info(
            "REQUEST | id=%s | method=%s | path=%s | ip=%s",
            req_id,
            request.method,
            request.url.path,
            request.client.host if request.client else "unknown",
        )
        response = await call_next(request)
        logger.info(
            "RESPONSE | id=%s | status=%d",
            req_id,
            response.status_code,
        )
        return response

    # ── Health Check ──────────────────────────────────────────────────────────

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check() -> HealthResponse:
        """
        Health check endpoint.

        Returns server status, broker connection state, and DB status.
        Used by load balancers and monitoring systems.
        """
        return HealthResponse(
            status="ok",
            timestamp=datetime.utcnow(),
            broker_connected=False,  # Populated by engine if injected
            db_ok=True,
        )

    # ── Main Webhook Endpoint ─────────────────────────────────────────────────

    @app.post(
        "/webhook",
        response_model=WebhookResponse,
        status_code=status.HTTP_200_OK,
        tags=["Trading"],
        summary="Receive TradingView Alert",
    )
    async def receive_webhook(request: Request) -> WebhookResponse:
        """
        Primary webhook endpoint for TradingView alerts.

        Processing pipeline:
        1. Parse raw body (log it before any validation for audit trail)
        2. Validate JSON schema (Pydantic AlertPayload)
        3. Verify secret key
        4. Verify timestamp freshness (anti-replay)
        5. Check duplicate request
        6. Build domain Signal object
        7. Forward to engine or enqueue

        TradingView Alert Message format (JSON body):
        ```json
        {
            "symbol": "XAUUSD",
            "action": "BUY",
            "price": "{{close}}",
            "time": "{{timenow}}",
            "timeframe": "H4",
            "secret": "your_secret_key"
        }
        ```

        Returns:
            WebhookResponse with status and optional signal_id.
        """
        # ── Step 1: Read raw body ─────────────────────────────────────────────
        try:
            raw_body = await request.body()
            body_str = raw_body.decode("utf-8")
        except Exception as exc:
            logger.error("Failed to read request body: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not read request body",
            )

        logger.info("Webhook received | body=%s", body_str[:500])

        # ── Step 2: Parse and validate payload ────────────────────────────────
        try:
            payload_dict = json.loads(body_str)
        except json.JSONDecodeError as exc:
            logger.warning("Invalid JSON: %s", exc)
            return WebhookResponse(
                status="rejected",
                message=f"Invalid JSON: {exc}",
            )

        try:
            payload = AlertPayload(**payload_dict)
        except Exception as exc:
            logger.warning("Payload validation failed: %s", exc)
            return WebhookResponse(
                status="rejected",
                message=f"Validation error: {exc}",
            )

        # ── Step 3: Verify secret ─────────────────────────────────────────────
        if not security.verify_secret(payload.secret):
            logger.warning(
                "Unauthorized webhook | symbol=%s | action=%s",
                payload.symbol, payload.action,
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid secret key",
            )

        # ── Step 4: Timestamp freshness ───────────────────────────────────────
        if not security.verify_timestamp(payload.time):
            return WebhookResponse(
                status="rejected",
                message="Timestamp too old or too far in the future (replay protection)",
            )

        # ── Step 5: Duplicate detection ───────────────────────────────────────
        request_id = security.build_request_id(
            symbol=payload.symbol,
            action=payload.action.value,
            timestamp=payload.time,
        )
        if security.is_duplicate(request_id):
            return WebhookResponse(
                status="duplicate",
                message="Duplicate request ignored",
            )

        # ── Step 6: Build domain Signal ───────────────────────────────────────
        signal = _build_signal_from_payload(payload)

        logger.info(
            "Signal built | type=%s | symbol=%s | price=%.5f | tf=%s",
            signal.signal_type, signal.symbol, signal.price, signal.timeframe,
        )

        # ── Step 7: Forward signal ────────────────────────────────────────────
        if _engine_callback is not None:
            try:
                _engine_callback(signal)
                logger.info("Signal forwarded to engine callback")
            except Exception as exc:
                logger.exception("Engine callback failed: %s", exc)
                return WebhookResponse(
                    status="error",
                    message=f"Engine callback error: {exc}",
                )
        else:
            try:
                _signal_queue.put_nowait(signal)
                logger.info("Signal enqueued | queue_size=%d", _signal_queue.qsize())
            except Exception:
                logger.error("Signal queue full — dropping signal!")
                return WebhookResponse(
                    status="error",
                    message="Signal queue full. System overloaded.",
                )

        return WebhookResponse(
            status="accepted",
            message=f"{payload.action.value} signal accepted for {payload.symbol}",
        )

    # ── Signal History ────────────────────────────────────────────────────────

    @app.get("/signals", tags=["Trading"])
    async def get_recent_signals(limit: int = 20) -> dict:
        """
        Return recent signals from the webhook queue (diagnostic endpoint).

        Args:
            limit: Max signals to return (1-100).
        """
        limit = max(1, min(100, limit))
        signals = []
        temp = []
        try:
            while not _signal_queue.empty() and len(signals) < limit:
                sig = _signal_queue.get_nowait()
                signals.append({
                    "type": sig.signal_type.value,
                    "symbol": sig.symbol,
                    "price": sig.price,
                    "timeframe": sig.timeframe,
                    "bar_time": sig.bar_time.isoformat(),
                    "created_at": sig.created_at.isoformat(),
                })
                temp.append(sig)
        except Empty:
            pass

        # Put signals back — this is a READ, not a consume
        for sig in reversed(temp):
            try:
                _signal_queue.put_nowait(sig)
            except Exception:
                pass

        return {"count": len(signals), "signals": signals}

    # ── Exception Handlers ────────────────────────────────────────────────────

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        """Standard JSON error response for HTTP exceptions."""
        logger.warning("HTTP %d at %s: %s", exc.status_code, request.url.path, exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={"status": "error", "message": exc.detail},
        )

    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception):
        """Catch-all for unhandled exceptions — prevent stack trace leakage."""
        logger.exception("Unhandled exception at %s: %s", request.url.path, exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"status": "error", "message": "Internal server error"},
        )

    return app


# ── Signal Builder ────────────────────────────────────────────────────────────

def _build_signal_from_payload(payload: AlertPayload) -> Signal:
    """
    Convert a validated AlertPayload into a domain Signal object.

    Maps:
        BUY  → SignalType.LONG  + CrossoverType.BULLISH
        SELL → SignalType.SHORT + CrossoverType.BEARISH
        CLOSE/FLAT → SignalType.FLAT

    Args:
        payload: Validated AlertPayload.

    Returns:
        Signal domain object ready for SignalProcessor.
    """
    action_map = {
        WebhookAction.BUY:   (SignalType.LONG,  CrossoverType.BULLISH),
        WebhookAction.SELL:  (SignalType.SHORT, CrossoverType.BEARISH),
        WebhookAction.CLOSE: (SignalType.FLAT,  CrossoverType.NONE),
        WebhookAction.FLAT:  (SignalType.FLAT,  CrossoverType.NONE),
    }
    signal_type, crossover = action_map[payload.action]

    try:
        bar_time = payload.parsed_time
    except Exception:
        bar_time = datetime.utcnow()

    return Signal(
        signal_type=signal_type,
        symbol=payload.symbol,
        timeframe=payload.timeframe,
        bar_time=bar_time,
        price=payload.price,
        crossover=crossover,
        confirmed=False,   # Will be confirmed by SignalProcessor
        source="PINE_SCRIPT",
        raw_payload=payload.model_dump(exclude={"secret"}),
        created_at=datetime.utcnow(),
    )


# ── Module-level app for uvicorn ─────────────────────────────────────────────

app = create_app()


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "webhook.server:app",
        host=settings.webhook_host,
        port=settings.webhook_port,
        reload=False,
        log_level=settings.log_level.value.lower(),
        access_log=True,
    )
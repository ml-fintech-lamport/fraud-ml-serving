
import re
from uuid import uuid4

from fastapi import Request


async def trace_request(request: Request, call_next):
    incoming = request.headers.get("X-Trace-Id", "")

    trace_id = (
        incoming
        if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", incoming)
        else str(uuid4())
    )

    request.state.trace_id = trace_id

    response = await call_next(request)
    response.headers["X-Trace-Id"] = trace_id

    return response


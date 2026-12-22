"""Read the uploaded file, whichever way the client sent it."""

from collections.abc import AsyncGenerator

from fastapi import HTTPException, Request
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser


async def read_upload(request: Request, max_mb: int) -> bytes:
    """Return the first file in a multipart form (any field name), or the raw body."""
    stream = _limited(request, max_mb)
    if request.headers.get("content-type", "").lower().startswith("multipart/"):
        data = await _first_file(request, stream)
    else:
        data = b"".join([chunk async for chunk in stream])
        if not data:
            raise HTTPException(400, "No file was sent.")
    if not data:
        raise HTTPException(400, "The file is empty.")
    return data


async def _limited(request: Request, max_mb: int) -> AsyncGenerator[bytes, None]:
    """Pass the body on, but stop as soon as it goes over the limit."""
    received = 0
    async for chunk in request.stream():
        received += len(chunk)
        if received > max_mb * 1024 * 1024:
            raise HTTPException(413, f"The file is too large. The limit is {max_mb} MB.")
        yield chunk


async def _first_file(request: Request, stream: AsyncGenerator[bytes, None]) -> bytes:
    try:
        form = await MultiPartParser(request.headers, stream).parse()
    except MultiPartException as error:
        raise HTTPException(400, f"The upload form is not valid: {error.message}") from error
    try:
        for _, value in form.multi_items():
            if isinstance(value, UploadFile):
                return await value.read()
    finally:
        await form.close()
    raise HTTPException(400, "No file was sent.")

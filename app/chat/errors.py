"""Errors that end a chat completion request before a response is sent."""


class ChatRequestError(Exception):
    """A request failure carrying the response the client should receive."""

    def __init__(
        self,
        status_code: int,
        detail: str,
        headers: dict[str, str] | None = None,
    ):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.headers = headers

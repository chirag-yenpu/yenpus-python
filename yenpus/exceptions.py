"""YenPUs exception hierarchy."""


class YenPUsError(Exception):
    """Base exception for all YenPUs errors."""

    def __init__(self, message: str, code: str = "UNKNOWN", request_id: str = None):
        self.message = message
        self.code = code
        self.request_id = request_id
        super().__init__(message)

    def __str__(self):
        s = f"[{self.code}] {self.message}"
        if self.request_id:
            s += f" (request_id={self.request_id})"
        return s


class AuthError(YenPUsError):
    """Authentication or authorization error."""

    def __init__(self, message: str, **kwargs):
        super().__init__(message, code="AUTH_ERROR", **kwargs)


class JobError(YenPUsError):
    """Error in job creation or execution."""

    def __init__(self, message: str, **kwargs):
        super().__init__(message, code="JOB_ERROR", **kwargs)


class PrivacyError(YenPUsError):
    """Error related to privacy mechanisms."""

    def __init__(self, message: str, **kwargs):
        super().__init__(message, code="PRIVACY_ERROR", **kwargs)


class CompilationError(YenPUsError):
    """Error in ONNX compilation or model compatibility."""

    def __init__(self, message: str, **kwargs):
        super().__init__(message, code="COMPILATION_ERROR", **kwargs)


class TimeoutError(YenPUsError):
    """Timeout during operation."""

    def __init__(self, message: str, **kwargs):
        super().__init__(message, code="TIMEOUT_ERROR", **kwargs)


class HubConnectionError(YenPUsError):
    """Error connecting to or communicating with Hub."""

    def __init__(self, message: str, **kwargs):
        super().__init__(message, code="HUB_CONNECTION_ERROR", **kwargs)


class ConfigError(YenPUsError):
    """Configuration error."""

    def __init__(self, message: str, **kwargs):
        super().__init__(message, code="CONFIG_ERROR", **kwargs)

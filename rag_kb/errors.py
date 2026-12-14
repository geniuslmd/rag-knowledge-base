"""Exceptions raised by the library; the CLIs turn them into exit messages."""


class RagKbError(Exception):
    """Base class for expected, user-facing errors."""


class ConfigError(RagKbError, ValueError):
    """An invalid setting or argument."""


class IndexNotFoundError(RagKbError):
    """No usable index at the given directory."""


class UnsafeIndexDirError(RagKbError):
    """Refusing to replace a directory that is not a rag_kb index."""


class NoDocumentsError(RagKbError):
    """The data directory has no loadable documents."""


class MissingApiKeyError(RagKbError):
    """LLM mode was requested without an API key or an injected model."""


class EvalDataError(RagKbError, ValueError):
    """The eval question set does not match the index."""

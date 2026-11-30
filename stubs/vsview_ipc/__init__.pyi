# Partial type stub for the vsview_ipc module of the bundled vsview wheel
# (backend/src/dependencies/whls/vsview). The wheel is installed through the dependency
# manager, so the module is only present at run time; the backend imports `request`.
from typing import Any

MAX_MESSAGE: int

def endpoint_name(token: str) -> str: ...
def request(
    token: str, command: str, title: str, timeout_ms: int = 30000
) -> dict[Any, Any]: ...

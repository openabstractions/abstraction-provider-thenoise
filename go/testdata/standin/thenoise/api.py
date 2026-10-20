import json
import os
import sys


def create_app(runtime):
    async def app(scope, receive, send):
        if scope["type"] != "http":
            return
        if scope["path"] != "/health":
            await send({"type": "http.response.start", "status": 404, "headers": []})
            await send({"type": "http.response.body", "body": b""})
            return
        body = json.dumps({"status": "ok", "models": runtime.available(), "pid": os.getpid(),
                           "python": sys.version.split()[0]}).encode()
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": body})
    return app

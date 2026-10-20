"""A stand-in for the part of uvicorn OA's shim uses: Config, Server.serve
with sockets=[], and an HTTP/1.1 protocol factory over an ASGI app. It
answers one request per connection and closes it."""
import asyncio


class Config:
    def __init__(self, app):
        self.app = app
        self.http_protocol_class = HTTPProtocol

    def get_loop_factory(self):
        return None


class _Lifespan:
    def __init__(self):
        self.state = {}


class Server:
    def __init__(self, config):
        self.config = config
        self.server_state = object()
        self.started = False
        self.should_exit = False

    async def serve(self, sockets=None):
        if sockets != []:
            raise RuntimeError("the stand-in serves only on connections it is handed")
        self.lifespan = _Lifespan()
        self.started = True
        while not self.should_exit:
            await asyncio.sleep(0.05)


class HTTPProtocol(asyncio.Protocol):
    def __init__(self, config, server_state, app_state, _loop=None):
        self.app = config.app
        self.data = b""
        self.transport = None

    def connection_made(self, transport):
        self.transport = transport

    def data_received(self, data):
        self.data += data
        if self.transport is None or b"\r\n\r\n" not in self.data:
            return
        line = self.data.split(b"\r\n", 1)[0].decode("latin-1")
        method, path, _ = line.split(" ", 2)
        scope = {"type": "http", "method": method, "path": path, "headers": [], "query_string": b""}
        asyncio.get_running_loop().create_task(self.respond(scope))
        self.data = b""

    async def respond(self, scope):
        sent = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)

        await self.app(scope, receive, send)
        body = b"".join(m.get("body", b"") for m in sent[1:])
        head = "HTTP/1.1 %d X\r\ncontent-length: %d\r\nconnection: close\r\n" % (sent[0]["status"], len(body))
        for name, value in sent[0].get("headers", []):
            head += "%s: %s\r\n" % (name.decode("latin-1"), value.decode("latin-1"))
        self.transport.write(head.encode("latin-1") + b"\r\n" + body)
        self.transport.close()
        self.transport = None

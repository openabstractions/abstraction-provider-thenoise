# OA's engine shim (RULING-2026-11-28-engines-off-tcp, E), passed whole:
#   python -s -c <this> oa-endpoint:<N> <package> serve [arguments]
# Serves the package's app on listener N to the peer the kernel names as
# its parent, which ABSTRACTION_LAUNCHER=oa-launcher:<H> holds from reuse.
import asyncio, ctypes as C, os, socket, sys, threading, time
from ctypes import wintypes as W

V, Z, D = C.c_void_p, C.c_size_t, W.DWORD
k = C.WinDLL("kernel32", use_last_error=True)
w = C.WinDLL("ws2_32")
k.CreateToolhelp32Snapshot.restype = k.GetCurrentProcess.restype = V
k.CloseHandle.argtypes = k.GetProcessId.argtypes = [V]
k.GetProcessTimes.argtypes = [V] + [C.POINTER(C.c_uint64)] * 4
k.SetHandleInformation.argtypes, k.WaitForSingleObject.argtypes = [V, D, D], [V, D]
w.accept.restype, w.accept.argtypes = Z, [Z, V, V]
w.closesocket.argtypes, w.listen.argtypes = [Z], [Z, C.c_int]
w.bind.argtypes = w.connect.argtypes = w.getsockname.argtypes = [Z, V, V]
w.WSAIoctl.argtypes = [Z, D, V, D, V, D, C.POINTER(D), V, V]
BAD = Z(-1).value


class Entry(C.Structure):
    _fields_ = [("size", D), ("u", D), ("pid", D), ("h", Z), ("m", D), ("t", D), ("parent", D), ("b", C.c_long),
                ("f", D), ("n", C.c_wchar * 260)]


class Unix(C.Structure):
    _fields_ = [("family", C.c_ushort), ("path", C.c_char * 108)]


k.Process32FirstW.argtypes = k.Process32NextW.argtypes = [V, C.POINTER(Entry)]


def fail(message):
    sys.stderr.write("oa-shim: %s\n" % message)
    sys.stderr.flush()
    os._exit(2)


def word(arg, prefix):
    n = arg[len(prefix):] if arg.startswith(prefix) else ""
    if not (n.isascii() and n.isdigit()) or len(n) > 20 or n[0] == "0" or int(n) >> 64:
        fail("%r is not %s<N>" % (arg[:40], prefix))
    return int(n)


def launcher():
    parent, snap, e = 0, k.CreateToolhelp32Snapshot(2, 0), Entry()
    e.size = C.sizeof(e)
    ok = snap and snap != BAD and k.Process32FirstW(snap, C.byref(e))
    while ok:
        if e.pid == os.getpid():
            parent = e.parent
            break
        ok = k.Process32NextW(snap, C.byref(e))
    if snap and snap != BAD:
        k.CloseHandle(snap)
    process = word(os.environ.get("ABSTRACTION_LAUNCHER", ""), "oa-launcher:")
    a, b, x = C.c_uint64(), C.c_uint64(), C.c_uint64()
    if not parent or k.GetProcessId(process) != parent:
        fail("launcher handle names %d, parent %d" % (k.GetProcessId(process), parent))
    if not (k.GetProcessTimes(process, a, x, x, x) and k.GetProcessTimes(k.GetCurrentProcess(), b, x, x, x)):
        fail("launcher start time unread")
    if a.value > b.value:
        fail("the parent is younger than this process")
    if not k.SetHandleInformation(process, 1, 0):
        fail("launcher handle stays inheritable")
    # The engine ends with its launcher.
    threading.Thread(target=lambda: (k.WaitForSingleObject(process, 0xFFFFFFFF), os._exit(3)), daemon=True).start()
    return parent, process


def peer(handle):
    pid, n = W.ULONG(0), D(0)
    return 0 if w.WSAIoctl(handle, 0x58000100, None, 0, C.byref(pid), 4, C.byref(n), None, None) else pid.value


def listener():
    try:
        sock = socket.socket(fileno=word(sys.argv[1] if len(sys.argv) > 1 else "", "oa-endpoint:"))
    except (OSError, ValueError, OverflowError):
        fail("the endpoint is no socket")
    if sock.family != 1 or sock.type != socket.SOCK_STREAM or not sock.getsockopt(socket.SOL_SOCKET, 2):
        fail("the endpoint is no listening AF_UNIX stream")
    sock.set_inheritable(False)
    return sock


class Accepted(socket.socket):
    def getsockname(self):
        return None

    getpeername = getsockname


def pairs(endpoint):
    # CPython's Windows socketpair, asyncio's, is loopback TCP.
    a, n = Unix(), C.c_int(C.sizeof(Unix))
    w.getsockname(endpoint.fileno(), C.byref(a), C.byref(n))
    folder, count, lock = os.path.dirname(a.path), [0], threading.Lock()

    def pair(*_):
        with lock:
            return made()

    def made():
        count[0] += 1
        a.path = b"%s\\%d" % (folder, count[0])
        size = 3 + len(a.path)
        ls, c = socket.socket(1, socket.SOCK_STREAM), socket.socket(1, socket.SOCK_STREAM)
        ok = False
        try:
            if w.bind(ls.fileno(), C.byref(a), size) or w.listen(ls.fileno(), 1) or \
                    w.connect(c.fileno(), C.byref(a), size):
                raise OSError(w.WSAGetLastError(), "socketpair over AF_UNIX")
            h = w.accept(ls.fileno(), None, None)
            if h == BAD or peer(h) != os.getpid():
                h != BAD and w.closesocket(h)
                raise OSError("socketpair: a stranger connected")
            ok = True
            return socket.socket(fileno=h), c
        finally:
            ls.close()
            ok or c.close()
            if os.path.exists(a.path):
                os.unlink(a.path)

    return pair


def application(package, argv):
    # As the package's __main__.py _serve builds it.
    if not package.isidentifier():
        fail("bad package name")
    from importlib import import_module as load
    a = load(package + ".cli").build_parser().parse_args(argv)
    if a.command != "serve":
        fail("only serve runs on the endpoint")
    m = load(package + ".runtime")
    ModelPaths, Runtime, Settings = m.ModelPaths, m.Runtime, m.Settings
    runtime = Runtime(Settings(device=a.device, host=a.host, port=a.port, upscaler_dir=a.upscaler_dir,
                               offload_device=a.offload_device))
    paths = [a.dit, a.vae, a.text_encoder]
    if any(paths):
        if not all(paths):
            fail("give --dit, --vae and --text-encoder together")
        runtime.load(ModelPaths(dit_path=a.dit, vae_path=a.vae, text_encoder_path=a.text_encoder,
                                lora_dir=a.lora_dir))
    create_app = load(package + ".api").create_app
    print("serving %s on %s through OA's endpoint" % (
        "model '%s'" % runtime.model_name if runtime.available() else "WITHOUT a model", a.device), flush=True)
    return create_app(runtime)


def main():
    pid, process = launcher()
    endpoint = listener()
    socket.socketpair = pairs(endpoint)
    app = application(sys.argv[2] if len(sys.argv) > 2 else "", sys.argv[3:])
    import uvicorn
    config = uvicorn.Config(app)
    server = uvicorn.Server(config)

    async def serve():
        loop = asyncio.get_running_loop()
        # sockets=[]: uvicorn runs lifespan, clock and shutdown, no listener.
        task = loop.create_task(server.serve(sockets=[]))
        while not server.started:
            if task.done():
                return await task
            await asyncio.sleep(0.02)

        def protocol():
            return config.http_protocol_class(config=config, server_state=server.server_state,
                                              app_state=server.lifespan.state)

        def take(handle):
            try:
                conn = Accepted(fileno=handle)
                conn.setblocking(False)
            except OSError as error:
                w.closesocket(handle)
                return sys.stderr.write("oa-shim: %s\n" % error)
            loop.create_task(loop.connect_accepted_socket(protocol, conn))

        def accept():
            while True:
                handle = w.accept(endpoint.fileno(), None, None)
                if handle == BAD:
                    code = w.WSAGetLastError()
                    if code in (10004, 10035, 10054, 10024, 10055):
                        code in (10035, 10024, 10055) and time.sleep(0.001)
                        continue
                    sys.stderr.write("oa-shim: accept: WSA error %d\n" % code)
                    return loop.call_soon_threadsafe(setattr, server, "should_exit", True)
                if peer(handle) == pid:
                    loop.call_soon_threadsafe(take, handle)
                else:
                    w.closesocket(handle)

        threading.Thread(target=accept, name="oa-endpoint", daemon=True).start()
        await task

    asyncio.run(serve(), loop_factory=config.get_loop_factory())
    k.CloseHandle(process)


main()

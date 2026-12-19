import asyncio
import contextlib
import sys
import types
from pathlib import Path

SERVER_PATH = Path(__file__).resolve().parents[1] / "moshi" / "server.py"


class _FakeWebSocket:
    def __init__(self):
        self.closed = False
        self.sent = []

    async def prepare(self, request):
        await asyncio.sleep(0)

    async def send_bytes(self, data):
        self.sent.append(data)

    async def receive(self):
        # Simulates an idle, still-alive client: is_alive()'s 10 ms wait times out.
        await asyncio.sleep(10)

    def __aiter__(self):
        async def gen():
            if False:
                yield

        return gen()

    async def close(self):
        self.closed = True


class _FakeColorizedLog:
    @classmethod
    def randomize(cls):
        return cls()

    def log(self, *args, **kwargs):
        pass


class _FakeTokenizer:
    def encode(self, text):
        return [text]


class _FakeLMGen:
    def __init__(self):
        self.voice_prompt = None
        self.text_prompt_tokens = None
        self.observed = []
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    def load_voice_prompt(self, path):
        self.voice_prompt = path

    def load_voice_prompt_embeddings(self, path):
        self.voice_prompt = path

    def reset_streaming(self):
        pass

    async def step_system_prompts_async(self, mimi, is_alive=None):
        call = self.calls
        self.calls += 1
        if call == 0:
            # First session is still building its system prompt while holding the lock.
            self.entered.set()
            await asyncio.wait_for(self.release.wait(), timeout=3)
        self.observed.append(
            (
                list(self.text_prompt_tokens) if self.text_prompt_tokens else None,
                self.voice_prompt,
            )
        )


class _FakeMimi:
    sample_rate = 24000
    frame_rate = 12.5

    def reset_streaming(self):
        pass


class _Query(dict):
    pass


class _FakeRequest:
    def __init__(self, text_prompt, voice_prompt):
        self.query = _Query(text_prompt=text_prompt, voice_prompt=voice_prompt)
        self.remote = "127.0.0.1"
        self.transport = types.SimpleNamespace(
            get_extra_info=lambda key: ("127.0.0.1", 12345)
        )


class _FakeSphn:
    class OpusStreamWriter:
        def __init__(self, sample_rate):
            pass

        def read_bytes(self):
            return b""

    class OpusStreamReader:
        def __init__(self, sample_rate):
            pass

        def read_pcm(self):
            return None

        def append_bytes(self, payload):
            pass


@contextlib.contextmanager
def _load_server_without_heavy_deps():
    """Load server.py with stubbed ML/audio deps and without running ``main()``.

    The bottom of server.py currently calls ``main()`` unconditionally on import,
    so only the definitions before that call are executed.
    """
    names = [
        "aiohttp",
        "aiohttp.web",
        "huggingface_hub",
        "numpy",
        "sentencepiece",
        "sphn",
        "torch",
        "moshi",
        "moshi.client_utils",
        "moshi.models",
        "moshi.utils",
        "moshi.utils.connection",
        "moshi.utils.logging",
        "moshi.server_under_test",
    ]
    saved = {name: sys.modules.get(name) for name in names}

    aiohttp = types.ModuleType("aiohttp")

    class WSMsgType:
        ERROR = 1
        CLOSED = 2
        CLOSE = 3
        BINARY = 4

    class ClientConnectionError(Exception):
        pass

    aiohttp.WSMsgType = WSMsgType
    aiohttp.ClientConnectionError = ClientConnectionError
    web = types.ModuleType("aiohttp.web")
    web.WebSocketResponse = _FakeWebSocket
    aiohttp.web = web

    huggingface_hub = types.ModuleType("huggingface_hub")
    huggingface_hub.hf_hub_download = lambda *args, **kwargs: None

    numpy = types.ModuleType("numpy")
    numpy.ndarray = object

    sentencepiece = types.ModuleType("sentencepiece")
    sentencepiece.SentencePieceProcessor = object

    sphn = types.ModuleType("sphn")
    sphn.OpusStreamWriter = _FakeSphn.OpusStreamWriter
    sphn.OpusStreamReader = _FakeSphn.OpusStreamReader

    torch = types.ModuleType("torch")
    torch.no_grad = lambda: contextlib.nullcontext()
    torch.device = object
    torch.Tensor = object

    package = types.ModuleType("moshi")
    package.__path__ = []

    client_utils = types.ModuleType("moshi.client_utils")
    client_utils.make_log = lambda *args, **kwargs: ""
    client_utils.colorize = lambda *args, **kwargs: ""

    models = types.ModuleType("moshi.models")
    models.loaders = types.SimpleNamespace(
        DEFAULT_REPO="stub",
        MIMI_NAME="stub",
        TEXT_TOKENIZER_NAME="stub",
        MOSHI_NAME="stub",
    )
    models.MimiModel = object
    models.LMModel = object
    models.LMGen = object

    utils = types.ModuleType("moshi.utils")
    utils.__path__ = []
    connection = types.ModuleType("moshi.utils.connection")
    connection.create_ssl_context = lambda *args, **kwargs: (None, "http")
    connection.get_lan_ip = lambda: "127.0.0.1"
    logging_mod = types.ModuleType("moshi.utils.logging")
    logging_mod.setup_logger = lambda *args, **kwargs: types.SimpleNamespace(
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        error=lambda *a, **k: None,
    )
    logging_mod.ColorizedLog = _FakeColorizedLog

    stubs = {
        "aiohttp": aiohttp,
        "aiohttp.web": web,
        "huggingface_hub": huggingface_hub,
        "numpy": numpy,
        "sentencepiece": sentencepiece,
        "sphn": sphn,
        "torch": torch,
        "moshi": package,
        "moshi.client_utils": client_utils,
        "moshi.models": models,
        "moshi.utils": utils,
        "moshi.utils.connection": connection,
        "moshi.utils.logging": logging_mod,
    }
    sys.modules.update(stubs)
    try:
        source = SERVER_PATH.read_text(encoding="utf-8")
        source, separator, _ = source.partition("\nwith torch.no_grad():\n    main()")
        assert separator, "server.py layout changed; update test loader"
        module = types.ModuleType("moshi.server_under_test")
        module.__package__ = "moshi"
        module.__file__ = str(SERVER_PATH)
        sys.modules["moshi.server_under_test"] = module
        exec(compile(source, str(SERVER_PATH), "exec"), module.__dict__)  # noqa: S102
        yield module
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def test_second_session_does_not_clobber_prompt_before_lock(tmp_path):
    with _load_server_without_heavy_deps() as server:
        server.web = types.SimpleNamespace(WebSocketResponse=_FakeWebSocket)

        (tmp_path / "a.pt").write_bytes(b"")
        (tmp_path / "b.pt").write_bytes(b"")

        state = object.__new__(server.ServerState)
        state.mimi = _FakeMimi()
        state.other_mimi = _FakeMimi()
        state.text_tokenizer = _FakeTokenizer()
        state.lm_gen = _FakeLMGen()
        state.lock = asyncio.Lock()
        state.voice_prompt_dir = str(tmp_path)
        state.device = "cpu"
        state.frame_size = 16

        async def run():
            task_a = asyncio.create_task(
                state.handle_chat(_FakeRequest("PROMPT_A", "a.pt"))
            )
            await asyncio.wait_for(state.lm_gen.entered.wait(), timeout=3)

            # Second client arrives while the first session holds the lock.
            task_b = asyncio.create_task(
                state.handle_chat(_FakeRequest("PROMPT_B", "b.pt"))
            )
            await asyncio.sleep(0.05)

            # The first session resumes and must still see its own prompt.
            state.lm_gen.release.set()
            await asyncio.wait_for(asyncio.gather(task_a, task_b), timeout=5)

        asyncio.run(run())

        a_prompt, a_voice = state.lm_gen.observed[0]
        b_prompt, b_voice = state.lm_gen.observed[1]
        assert a_prompt == ["<system> PROMPT_A <system>"]
        assert a_voice == str(tmp_path / "a.pt")
        assert b_prompt == ["<system> PROMPT_B <system>"]
        assert b_voice == str(tmp_path / "b.pt")

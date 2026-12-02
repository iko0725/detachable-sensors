"""Make the Raspberry Pi scripts importable on a machine without their hardware."""

import sys
import types
from pathlib import Path

# The scripts live one level up, in a folder that is not a Python package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class FakeStream:
    """Stands in for a PyAudio input stream; tests call `callback` to feed audio."""

    def __init__(self, callback):
        self.callback = callback
        self.active = True

    def is_active(self):
        return self.active

    def stop_stream(self):
        self.active = False

    def close(self):
        pass


class FakePyAudio:
    def open(self, stream_callback, **_kwargs):
        stream = FakeStream(stream_callback)
        # Like PortAudio, start calling back as soon as the stream is open.
        stream_callback(bytes(2 * 4800), 4800, {}, 0)
        return stream

    def terminate(self):
        pass


fake_pyaudio = types.ModuleType("pyaudio")
fake_pyaudio.PyAudio = FakePyAudio
fake_pyaudio.paInt16 = 8
fake_pyaudio.paContinue = 0
sys.modules["pyaudio"] = fake_pyaudio

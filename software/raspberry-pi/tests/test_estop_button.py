import numpy as np
import pytest

from estop_button import Button

THRESHOLD = 100


def samples(*values):
    return np.array(values, dtype=np.int16)


def feed(button, *values):
    """Deliver one buffer of audio to the button, as PyAudio would."""
    data = samples(*values).tobytes()
    return button.stream.callback(data, len(values), {}, 0)


@pytest.fixture
def button():
    button = Button(input_device_index=0, threshold=THRESHOLD)
    button.start_time -= 10  # skip the start-up warm-up period
    yield button
    button.close()


class TestRisingEdgeDetector:
    def test_crossing_inside_buffer(self):
        assert Button.rising_edge_detector(samples(0, 50, 150), None, THRESHOLD)

    def test_crossing_between_buffers(self):
        assert Button.rising_edge_detector(samples(150, 150), samples(0, 50), THRESHOLD)

    def test_signal_already_high_with_no_history_is_not_an_edge(self):
        assert not Button.rising_edge_detector(samples(150, 150), None, THRESHOLD)

    def test_signal_that_stays_high_is_not_an_edge(self):
        assert not Button.rising_edge_detector(samples(150, 150), samples(150, 150), THRESHOLD)

    def test_signal_below_threshold_is_not_an_edge(self):
        assert not Button.rising_edge_detector(samples(0, 99, 50), samples(0), THRESHOLD)


class TestFallingEdgeDetector:
    def test_crossing_below_negative_threshold(self):
        assert Button.falling_edge_detector(samples(0, -50, -150), None, -THRESHOLD)

    def test_signal_above_negative_threshold_is_not_an_edge(self):
        assert not Button.falling_edge_detector(samples(0, -50, -99), None, -THRESHOLD)


class TestButton:
    def test_callback_during_open_finds_its_state(self):
        # FakePyAudio.open() calls back before returning, as PortAudio may.
        button = Button(input_device_index=0)
        assert button.callback_count == 1
        button.close()

    def test_threshold_sets_both_directions(self):
        button = Button(input_device_index=0, threshold=THRESHOLD)
        assert (button.max_threshold, button.min_threshold) == (THRESHOLD, -THRESHOLD)
        button.close()

    def test_press_is_latched_until_reset(self, button):
        feed(button, 0, 0, 0)
        assert not button.check()

        feed(button, 0, 50, 500, 500)
        assert button.check()
        assert button.check()  # stays set until reset

        button.reset()
        assert not button.check()

    def test_presses_are_ignored_during_warm_up(self):
        button = Button(input_device_index=0, threshold=THRESHOLD)
        feed(button, 0, 500)
        assert not button.check()
        button.close()

    def test_empty_buffer_is_ignored(self, button):
        feed(button)
        assert not button.check()

    def test_is_active_reports_a_stopped_stream(self, button):
        assert button.is_active()
        button.stream.stop_stream()
        assert not button.is_active()

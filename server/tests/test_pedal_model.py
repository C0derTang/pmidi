"""The vendored pedal network and the streaming arithmetic around it.

Needs the weights (scripts/fetch_pedal_model.sh); skips without them.

Upstream builds its spectrogram with torchlibrosa, which builds its filters
with librosa. The vendored copy has neither (see
vendor/piano_transcription_inference/__init__.py): it takes the filters from
the checkpoint, where upstream saved them. These tests show

* the checkpoint loads with `weights_only=True`, every parameter accounted
  for, and its filters are what torchlibrosa and librosa would have built
  (the mel filterbank is compared with librosa itself if it is installed; it
  is not a dependency, so run that one with
      uv run --with librosa pytest tests/test_pedal_model.py);
* the two halves the acoustic network was split into still add up to it;
* PedalStream, which computes the convolutions once per frame and keeps
  them, gives the same probabilities however the audio is cut into calls,
  and the same as the network given the whole excerpt at once.
"""

import numpy as np
import pytest
import torch

from pmidi_server.pedal_detector import (
    CONTEXT,
    HOP,
    MODEL_SHA256,
    AudioPedalDetector,
    PedalStream,
    load_model,
)
from pmidi_server.protocol import BLOCK, SAMPLE_RATE
from pmidi_server.vendor.piano_transcription_inference.models import Regress_pedal_CRNN
from tools.harness import blocks_of
from tools.pedal_harness import FrameScore, run_pedal, spans_to_frames


@pytest.fixture(scope="module")
def checkpoint(pedal_model_path):
    return torch.load(pedal_model_path, map_location="cpu", weights_only=True)


@pytest.fixture(scope="module")
def model(pedal_model_path):
    return load_model(pedal_model_path)


def music(seconds: float, seed: int = 0) -> np.ndarray:
    """Something with onsets, decays and a noise floor; it need not be a piano."""
    rng = np.random.default_rng(seed)
    n = round(seconds * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    audio = rng.normal(0, 0.001, n)
    for onset in np.arange(0.1, seconds, 0.23):
        f0 = 110 * 2 ** (rng.integers(0, 36) / 12)
        age = np.clip(t - onset, 0, None)
        note = sum(np.sin(2 * np.pi * f0 * h * age) / h for h in (1, 2, 3, 4))
        audio += 0.08 * note * np.exp(-3 * age) * (t >= onset)
    return audio.astype(np.float32)


# --------------------------------------------------------------------------
# the checkpoint and the vendored code


def test_checkpoint_is_the_pinned_one_and_loads_with_weights_only(pedal_model_path, checkpoint):
    import hashlib

    assert hashlib.sha256(pedal_model_path.read_bytes()).hexdigest() == MODEL_SHA256
    assert set(checkpoint) == {"model"}
    assert set(checkpoint["model"]) == {"note_model", "pedal_model"}
    fresh = Regress_pedal_CRNN(frames_per_second=100, classes_num=88)
    # strict: every parameter of the vendored network is in the checkpoint
    # and the other way round, the spectrogram's filters included.
    fresh.load_state_dict(checkpoint["model"]["pedal_model"], strict=True)


def test_stft_kernels_are_a_hann_windowed_fourier_basis(checkpoint):
    # What torchlibrosa.stft.STFT builds for n_fft=2048, window="hann".
    weights = checkpoint["model"]["pedal_model"]
    n = np.arange(2048)
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * n / 2048)
    angle = 2 * np.pi * np.arange(1025)[:, None] * n / 2048
    real = weights["spectrogram_extractor.stft.conv_real.weight"][:, 0].numpy()
    imag = weights["spectrogram_extractor.stft.conv_imag.weight"][:, 0].numpy()
    np.testing.assert_allclose(real, hann * np.cos(angle), atol=1e-6)
    np.testing.assert_allclose(imag, -hann * np.sin(angle), atol=1e-6)


def test_mel_filterbank_is_librosas(checkpoint):
    librosa = pytest.importorskip("librosa")
    ours = checkpoint["model"]["pedal_model"]["logmel_extractor.melW"].numpy()
    theirs = librosa.filters.mel(sr=16000, n_fft=2048, n_mels=229, fmin=30, fmax=8000).T
    np.testing.assert_allclose(ours, theirs, atol=1e-7)


def test_features_then_head_is_forward(model):
    net = model.reg_pedal_frame_model
    mel = model.logmel(torch.from_numpy(music(3.0))[None])
    assert mel.shape == (1, 1, 301, 229)
    whole = net(mel)
    assert whole.shape == (1, 301, 1)
    torch.testing.assert_close(net.head(net.features(mel)), whole)


def test_loaded_model_is_shared_and_frozen(model, pedal_model_path):
    assert load_model(pedal_model_path) is model
    assert not model.training
    assert not any(p.requires_grad for p in model.parameters())


# --------------------------------------------------------------------------
# PedalStream


def absorb_in(stream: PedalStream, audio: np.ndarray, sizes) -> tuple[int, np.ndarray]:
    result, at = None, 0
    while at < len(audio):
        size = next(sizes)
        result = stream.absorb(audio[at : at + size]) or result
        at += size
    first, probabilities, _ = result
    assert first + len(probabilities) == stream.n_frames
    return first, probabilities


def test_stream_gives_the_same_however_the_audio_arrives(model):
    audio = music(6.0)
    rng = np.random.default_rng(5)
    _, at_once = absorb_in(PedalStream(model), audio, iter([len(audio)]))
    _, in_hops = absorb_in(PedalStream(model), audio, iter(lambda: 5 * BLOCK, None))
    _, ragged = absorb_in(PedalStream(model), audio, iter(lambda: int(rng.integers(1, 9000)), None))
    assert len(at_once) == len(in_hops) == len(ragged) == (len(audio) - 1024) // HOP + 1
    assert at_once.std() > 0.01  # not a constant
    np.testing.assert_allclose(in_hops, at_once, atol=2e-4)
    np.testing.assert_allclose(ragged, at_once, atol=2e-4)


def test_stream_matches_the_network_given_the_whole_excerpt(model):
    # Upstream pads both ends of an excerpt by reflection, so its first and
    # last 7 frames are computed from audio that is not there; the stream
    # takes what came before as silence and waits until a frame's whole
    # analysis window has arrived. Wherever a frame and the CONTEXT frames
    # either side of it lie inside the audio, the convolutional features are
    # the same.
    audio = music(10.0, seed=1)
    net = model.reg_pedal_frame_model
    with torch.no_grad():
        features = net.features(model.logmel(torch.from_numpy(audio)[None]))[0]
        upstream = net.head(features[None])[0, :, 0].numpy()
    stream = PedalStream(model)
    first, ours = absorb_in(stream, audio, iter(lambda: 5 * BLOCK, None))
    assert first == 0 and len(upstream) == 1001 and len(ours) == 994
    inside = slice(7 + CONTEXT, 994 - CONTEXT)
    torch.testing.assert_close(stream._feat[inside], features[inside], atol=2e-4, rtol=0)
    # The probabilities then differ only through what the GRU makes of the
    # two ends, which it carries a long way on audio like this; so loosely.
    assert np.median(np.abs(ours[100:900] - upstream[100:900])) < 0.03


def test_stream_gain_is_the_same_as_scaling_the_audio(model):
    audio = music(4.0, seed=3)
    _, scaled = absorb_in(PedalStream(model), audio * 4, iter(lambda: 5 * BLOCK, None))
    stream, result, at = PedalStream(model), None, 0
    while at < len(audio):
        result = stream.absorb(audio[at : at + 5 * BLOCK], gain_db=20 * np.log10(4)) or result
        at += 5 * BLOCK
    np.testing.assert_allclose(result[1], scaled, atol=2e-3)
    _, as_it_is = absorb_in(PedalStream(model), audio, iter(lambda: 5 * BLOCK, None))
    assert np.abs(as_it_is - scaled).max() > 0.02  # and the level does matter to the network


def test_stream_window_slides(model):
    audio = music(6.0, seed=2)
    stream = PedalStream(model, window_frames=200)
    first, probabilities = absorb_in(stream, audio, iter(lambda: 5 * BLOCK, None))
    assert len(probabilities) == 200
    assert first == stream.n_frames - 200
    # The features kept for the window are those a longer memory would hold.
    longer = PedalStream(model, window_frames=1000)
    absorb_in(longer, audio, iter(lambda: 3 * BLOCK, None))
    torch.testing.assert_close(stream._feat, longer._feat[-200:], atol=2e-4, rtol=0)


def test_stream_restarts_on_a_frame_centre_only(model):
    stream = PedalStream(model)
    stream.restart(5 * BLOCK * 7)
    assert stream.n_frames == 5 * BLOCK * 7 // HOP
    first, _ = absorb_in(stream, music(2.0), iter([2 * SAMPLE_RATE]))
    assert first == 5 * BLOCK * 7 // HOP
    with pytest.raises(ValueError):
        stream.restart(BLOCK)
    assert CONTEXT == 8


# --------------------------------------------------------------------------
# the real detector on audio


def test_silence_and_noise_give_no_events(pedal_model_path, piano):
    quiet, _ = piano("silence")  # faint hiss
    rng = np.random.default_rng(0)
    cases = {
        "digital silence": np.zeros(10 * SAMPLE_RATE, dtype=np.float32),
        "the silence fixture": quiet,
        "hiss": rng.normal(0, 0.0005, 10 * SAMPLE_RATE).astype(np.float32),
    }
    for name, audio in cases.items():
        detector = AudioPedalDetector(pedal_model_path, synchronous=True)
        assert run_pedal(detector, audio).events == [], name


def test_contract_holds_on_piano_audio(pedal_model_path, piano):
    for name in ("piano_e2e", "chord", "after_silence"):
        audio, _ = piano(name)
        run = run_pedal(AudioPedalDetector(pedal_model_path, synchronous=True), audio)
        assert run.violations == [], name


def test_threaded_and_synchronous_agree_when_the_worker_keeps_up(pedal_model_path, piano):
    audio, _ = piano("piano_e2e")
    synchronous = run_pedal(AudioPedalDetector(pedal_model_path, synchronous=True), audio)
    detector = AudioPedalDetector(pedal_model_path)
    threaded = run_pedal(detector, audio, wait=True)
    detector.close()
    assert threaded.violations == []
    # The same changes, dated to the same blocks; each reported by the feed
    # after the one that would have computed it.
    assert [(k, b - ago) for b, k, ago in threaded.events] == [
        (k, b - ago) for b, k, ago in synchronous.events
    ]
    assert [b for b, _, _ in threaded.events] == [b + 1 for b, _, _ in synchronous.events]


def test_fed_faster_than_it_can_run_it_drops_audio_and_carries_on(pedal_model_path, piano):
    audio, _ = piano("piano_e2e")
    audio = np.tile(audio, 1 + 20 * SAMPLE_RATE // len(audio))  # 20 s or more
    detector = AudioPedalDetector(pedal_model_path)
    run = run_pedal(detector, audio)  # as fast as the blocks can be handed over
    assert detector.wait_until_idle(30)
    dropped = detector.stats["dropped_blocks"]
    runs = detector.stats["runs"]
    assert dropped > 0
    assert run.violations == []
    # Still working: it goes on taking audio in.
    for block in blocks_of(audio[: 2 * SAMPLE_RATE]):
        detector.feed(block)
        assert detector.wait_until_idle(30)
    assert detector.stats["runs"] > runs
    assert detector.stats["dropped_blocks"] == dropped
    detector.close()


def test_reset_makes_the_detector_repeat_itself(pedal_model_path, piano):
    audio, _ = piano("piano_e2e")
    detector = AudioPedalDetector(pedal_model_path, synchronous=True)
    first = run_pedal(detector, audio).events
    detector.reset()
    assert run_pedal(detector, audio).events == first


# --------------------------------------------------------------------------
# real performances with the instrument's own pedal record (data/eval)


def test_no_pedal_is_shown_when_none_is_used(pedal_model_path, eval_clip):
    clip = eval_clip("bach-italian")  # 75 s of Bach, pedal never touched
    assert clip.pedal == []
    run = run_pedal(AudioPedalDetector(pedal_model_path, synchronous=True), clip.audio)
    assert run.violations == []
    # Not never: a handful of short false presses, 4 s of the 75 in all.
    shown = sum(up - down for down, up in run.spans())
    assert shown < 0.1 * clip.seconds
    assert len(run.spans()) < 20


def test_pedalling_is_followed(pedal_model_path, eval_clip):
    clip = eval_clip("reminiscence")  # a ballad, pedal changed with every harmony
    run = run_pedal(AudioPedalDetector(pedal_model_path, synchronous=True), clip.audio)
    assert run.violations == []
    n = len(clip.audio) // HOP
    score = FrameScore.of(spans_to_frames(run.spans(), n), spans_to_frames(clip.pedal, n))
    assert score.f1 > 0.9

"""The vendored online_amt code after our changes to it.

Upstream computes its mel spectrogram with librosa and scipy. The vendored
copy replaces those calls with numpy (see vendor/online_amt/__init__.py).
These tests show the replacement changes nothing:

* the mel filterbank and STFT basis built by the vendored code are identical,
  bit for bit, to the ones stored in the trained checkpoint (which were
  written by librosa and scipy when the model was trained);
* if librosa is installed, the window, filterbank and STFT magnitudes are
  identical to librosa's. It is not a dependency, so run this one with
      uv run --with librosa pytest tests/test_vendor_mel.py
* the streaming transcriber, which caches convolution outputs between hops,
  produces the same key states as running the network over the whole
  recording at once.
"""

import numpy as np
import pytest
import torch

from pmidi_server.vendor.online_amt.autoregressive import mel as amt_mel
from pmidi_server.vendor.online_amt.autoregressive.models import AR_Transcriber
from pmidi_server.vendor.online_amt.transcribe import OnlineTranscriber
from tools.harness import blocks_of


@pytest.fixture(scope="module")
def checkpoint(model_path):
    return torch.load(model_path, map_location="cpu", weights_only=True)


def fresh_model(checkpoint) -> AR_Transcriber:
    model = AR_Transcriber(
        229, 88, checkpoint["model_complexity_conv"], checkpoint["model_complexity_lstm"]
    )
    return model


def test_checkpoint_loads_with_weights_only(checkpoint):
    assert set(checkpoint) >= {"model_state_dict", "model_complexity_conv", "model_complexity_lstm"}
    model = fresh_model(checkpoint)
    result = model.load_state_dict(checkpoint["model_state_dict"])
    assert not result.missing_keys and not result.unexpected_keys


def test_filterbank_and_stft_basis_match_the_trained_checkpoint(checkpoint):
    model = fresh_model(checkpoint)  # buffers as computed by the vendored code
    stored = checkpoint["model_state_dict"]
    assert torch.equal(model.melspectrogram.mel_basis, stored["melspectrogram.mel_basis"])
    assert torch.equal(
        model.melspectrogram.stft.forward_basis, stored["melspectrogram.stft.forward_basis"]
    )


def test_replacements_match_librosa():
    librosa = pytest.importorskip("librosa", reason="librosa not installed (it is optional)")
    scipy_signal = pytest.importorskip("scipy.signal")

    assert np.array_equal(
        amt_mel.get_window("hann", 2048), scipy_signal.get_window("hann", 2048, fftbins=True)
    )
    assert np.array_equal(
        amt_mel.mel(16000, 2048, 229, 30, 8000, htk=True),
        librosa.filters.mel(sr=16000, n_fft=2048, n_mels=229, fmin=30, fmax=8000, htk=True),
    )
    rng = np.random.default_rng(0)
    for n in (2048, 5120, 16000):
        for scale in (1e-4, 0.1, 1.0):
            y = np.clip(rng.standard_normal(n) * scale, -1, 1).astype(np.float32)
            ours = amt_mel.stft_magnitude(y, 2048, 512)
            theirs = np.abs(librosa.stft(y, n_fft=2048, hop_length=512, center=False))
            assert ours.dtype == theirs.dtype
            assert np.array_equal(ours, theirs)


def test_streaming_matches_whole_recording(checkpoint, piano):
    audio, _ = piano("chord")
    blocks = blocks_of(audio)

    # Streaming, hop by hop, gate off so every hop is processed.
    streaming_model = fresh_model(checkpoint)
    streaming_model.load_state_dict(checkpoint["model_state_dict"])
    transcriber = OnlineTranscriber(streaming_model, return_roll=True)
    transcriber.patience = 10**9
    streamed, features = [], []
    original = transcriber.update_acoustic_out

    def capture(mel):
        out = original(mel)
        features.append(out[0, 0].clone())
        return out

    transcriber.update_acoustic_out = capture
    for block in blocks:
        transcriber.inference(block)
        streamed.append(transcriber.prev_output[0, 0].numpy().copy())

    # The whole recording at once, through the network as it was trained
    # (convolutions padded in time). Frame i + 3 of that is what the
    # streaming path computes at hop i, three frames of look-ahead later.
    offline = fresh_model(checkpoint)
    offline.load_state_dict(checkpoint["model_state_dict"])
    offline.eval()
    lead_in = np.zeros(5120 - 512, dtype=np.float32)  # the transcriber starts on zeros
    padded = np.concatenate([lead_in, *blocks])
    with torch.no_grad():
        magnitudes = torch.from_numpy(amt_mel.stft_magnitude(padded, 2048, 512))
        mel = torch.log(torch.clamp(offline.melspectrogram.mel_basis @ magnitudes, min=1e-5))
        whole = offline.acoustic_model(mel.T.unsqueeze(0))[0]
        usable = len(blocks) - 3
        reference = whole[3 : 3 + usable]
        assert torch.allclose(torch.stack(features[:usable]), reference, atol=1e-4)

        hidden = offline.init_lstm_hidden(1, torch.device("cpu"))
        previous = torch.zeros((1, 1, 88), dtype=torch.long)
        states = []
        for i in range(usable):
            out, hidden = offline.lm_model_step(reference[i][None, None], hidden, previous)
            out[0, 0, :, 3:5] *= 2  # as OnlineTranscriber.inference does
            previous = out.argmax(dim=3)
            states.append(previous[0, 0].numpy().copy())

    assert np.array_equal(np.array(states), np.array(streamed[:usable]))
    assert {int(s) for s in np.unique(states)} == {0, 1, 2, 3}, "fixture should exercise the model"

"""Vendored from https://github.com/jdasam/online_amt (MIT, see LICENSE).

Taken at commit ad12550909a1d86f699097d11885f427054a5ac2:

    transcribe.py
    autoregressive/models.py
    autoregressive/mel.py
    autoregressive/constants.py
    LICENSE

Changes from upstream, each marked with a "pmidi:" comment in the code:

* transcribe.py: package-relative imports; `.clone()` on the three in-place
  buffer shifts whose source and destination overlap; `weights_only=True` in
  `load_model`.
* autoregressive/mel.py: librosa and scipy replaced by a few numpy functions
  that reproduce them bit for bit (hann window, HTK mel filterbank, STFT
  magnitude). tests/test_vendor_mel.py checks that.
* autoregressive/models.py, autoregressive/constants.py: unchanged.
* this file and autoregressive/__init__.py are new.

The weights (model-180000.pt) are not vendored; scripts/fetch_model.sh
downloads them.
"""

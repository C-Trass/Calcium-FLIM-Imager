from __future__ import annotations

from importlib import resources


def test_splash_asset_is_packaged() -> None:
    asset = resources.files("calcium_flim_imager").joinpath("assets", "flim_splash.png")

    assert asset.is_file()

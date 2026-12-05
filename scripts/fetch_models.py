"""Install Deckhand's pinned noncommercial research models and their notices."""

import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path


BASE_URL = "https://essentia.upf.edu/models/"
MTG = {
    "feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.onnx": "a280825b334797cf677939db8cd5762c0392aedd0ca6415dbc1cd083f045e43c",
    "feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.json": "a2e85b2e7372d5f8e0f35bdd6aeae1139f101087d183d0b2fb60b0ea0f01a0ff",
    "classification-heads/voice_instrumental/voice_instrumental-discogs-effnet-1.onnx": "20155e4c439714b0c45c08644b73c8e12d9dccb173bd4ab9934bf1e5aee837ca",
    "classification-heads/voice_instrumental/voice_instrumental-discogs-effnet-1.json": "43ac2c3b055dfaed20f6232e0f10636c287f1c5a6e5bd02c5585860031964c8f",
    "classification-heads/mood_happy/mood_happy-discogs-effnet-1.onnx": "0ca322819ef137b4b87e9866bffe7370a630e6f1165184ec106326cef6f81e06",
    "classification-heads/mood_happy/mood_happy-discogs-effnet-1.json": "ed4601bc396b23367d29cf45aa327366cdfdbd3e2baeb7a3f7893237f1ffd9e6",
    "classification-heads/mood_aggressive/mood_aggressive-discogs-effnet-1.onnx": "de36550b5d1660791ad732ed6de6ebfdc3e65dcf50b928b2578ddf103dbfb400",
    "classification-heads/mood_aggressive/mood_aggressive-discogs-effnet-1.json": "81773e95d78db1b93283d73b2d06344d1ff79685b57d9428a40d47fdfcf537b8",
    "classification-heads/mood_party/mood_party-discogs-effnet-1.onnx": "c50ac2106ec2f209dd04ad48756582df0e3f3512235310d1a4a3fcc453745f04",
    "classification-heads/mood_party/mood_party-discogs-effnet-1.json": "a7f15c6e05db7c3e9226646a87162ebb9cc00aea8bdbbc910aedafa7f4a8fdfb",
    "classification-heads/mood_relaxed/mood_relaxed-discogs-effnet-1.onnx": "8ba6515a1e5943a72b3b475e3a25fc7a2ff04142c3eaa6aa0716fca371efdfff",
    "classification-heads/mood_relaxed/mood_relaxed-discogs-effnet-1.json": "86c0fe1c2c6d49bf08537bc2d3a602204feaede011ed119c1fc6c36270f60e6a",
    "classification-heads/mood_sad/mood_sad-discogs-effnet-1.onnx": "1a50d11c23181bdfdeabc7d6032a2dad829dfc19c3776d2ee57ef1724cb08805",
    "classification-heads/mood_sad/mood_sad-discogs-effnet-1.json": "7f2c00099ad8255af33e43ab77d1ac2c86a1dd9f46d3e5ea2a9a52246f5033d9",
    "classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.onnx": "7d6270acaa5f4bba4b115a0d6849aca05ed6bd153dcb6d9da4f6ab9f99ef10ff",
    "classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.json": "d62cd90263e4d613fa7fcce7a831e339450394794af63685f96e065c1a896ab0",
    "LICENSE": "f0c076094cc08acb265ea3304ec522cf331917d19bdd271ed69f10ef174f3ea4",
}
SKEY_EXPORT = "https://huggingface.co/musetric/skey-onnx/resolve/main/"
SKEY = [
    ("skey.onnx", SKEY_EXPORT + "skey.onnx", "5113c1378c1007c8559fcb767593366ba9794397b060535eb80a113db50530fc"),
    ("skey-config.json", SKEY_EXPORT + "config.json", "20be1e139e1b05dea4bae2e2dde717d593c10c30bb38b300aeedc6693be88a52"),
    ("SKEY-LICENSE.txt", "https://raw.githubusercontent.com/deezer/skey/918b83d2/LICENSE", "2087d50b26616ddb94416f4f18f173ea40bd6614b132316ed515dfe22a4e066d"),
]
SKEY_NOTICE = """S-KEY by Yuexuan Kong et al. / Deezer, ICASSP 2025.
Original weights are available for non-commercial research purposes only.
The MIT license in SKEY-LICENSE.txt covers the original code.
Original model and terms: https://github.com/deezer/skey#-license
ONNX export by musetric: https://huggingface.co/musetric/skey-onnx
"""


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as src:
        for data in iter(lambda: src.read(1024 * 1024), b""):
            result.update(data)
    return result.hexdigest()


def download(url: str, destination: Path) -> None:
    if shutil.which("curl"):
        subprocess.run(["curl", "--fail", "--show-error", "--silent", "--location",
                        "--retry", "2", "--connect-timeout", "15", "--max-time", "120",
                        "--output", str(destination), url], check=True)
        return
    with urllib.request.urlopen(url, timeout=45) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output)


def install(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    assets = [(Path(src).name, BASE_URL + src, checksum) for src, checksum in MTG.items()]
    for name, url, expected in assets + SKEY:
        target = directory / name
        if target.is_file() and digest(target) == expected:
            print(f"Verified {target.name}")
            continue
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            temporary = Path(staging) / target.name
            download(url, temporary)
            if digest(temporary) != expected:
                raise ValueError(f"Publisher asset differs from the pinned version: {target.name}")
            os.replace(temporary, target)
        print(f"Installed {target.name}")
    (directory / "SKEY-NOTICE.txt").write_text(SKEY_NOTICE, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory for local model files")
    install(parser.parse_args().directory.expanduser())

# Deckhand setup and models

Deckhand listens through the microphone on a Jetson Orin Nano and serves a DJ monitor to a laptop or tablet on the same private network. The Jetson can identify music from imported recordings entirely offline. An optional Shazam lookup can identify recordings outside that library. The Jetson also measures the live sound, runs music models, ranks imported tracks, and verifies playback position before displaying an upcoming cue.

## Use the booth

Open the Jetson's IP address on port **8765** in a browser. The microphone is attached to the Jetson. The browser needs no microphone permission. The dashboard runs independently of the SSH terminal.

- **Live** shows the current recording, tempo, beat pulse, musical key, energy, styles, moods, current section, and the next cue. After a match clears, the booth keeps the last identified title visible while listening for the next track. The beat grid follows playback speed for a confidently aligned edit. During unknown tracks Deckhand estimates a pulse from recent microphone audio. The four-beat display appears only when the audio supports a bar-position estimate. A fresh match against an imported edit unlocks the cue clock.
- The booth's identification setting applies to every browser connected to this Jetson. **Library only** continuously matches the microphone against indexed audio files on the Jetson. Import the full edits you play and wait for them to finish processing. Saved titles and playlists without audio cannot provide a reference.
- **Library + Shazam on demand** keeps local identification running and checks Shazam when you request it. **Library + automatic Shazam** also checks for unknown tracks automatically. It skips automatic lookups while a local match is current and spaces out repeated misses. On-demand and library-only modes pause online discovery and use cached recommendations.
- Song covers come from Shazam. For an imported track without cached cover art, Deckhand can look up its tagged title and artist when Shazam is enabled. Library-only mode uses previously found covers. The microphone meter shows input level in dBFS. Shazam needs a fresh 12-second sample. The booth shows when a lookup is in progress, when a passage has no match, and how long to wait if Shazam returns a rate limit. The local library keeps working during that pause.
- **Library** accepts MP3, WAV, FLAC, AIFF, M4A, Ogg, Opus, and AAC files, up to 200 MB and 30 minutes each. Import the actual mix or edit you play. Track tags supply artist and title, with `Artist - Title.ext` as a filename fallback. Imports run in the background. Exact file duplicates reuse the existing analysis. Select a cue or click the waveform and use **Play from** to audition that point in your browser. The waveform shows bass in red, mids in green, and highs in blue. Enter a cue name to save the selected position.
- **Up next** uses the current track’s measured energy for **Lower**, **Hold**, and **Raise**. The selected direction and last usable reference stay available after the title clears. Library recommendations keep separate Lower, Hold, and Raise lists, ranked by sound similarity, tempo, key, mood, and your preferences. The selected direction moves its list to the top and highlights its best match. **Discover** combines the House chart with tracks by the last identified artist and uses the same energy ranking when a track has measured energy. A mood filter excludes entries without a mood.
- **Crate** shows the set’s play history, an energy chart, saved discoveries, and your ratings. Use **Show all** to expand longer tracklists and export them as text. Deckhand saves a first Shazam result as a tentative match and promotes the same entry after confirmation. Confirmed tracks count toward recent-play exclusion and listening preferences. The device stores imported files, analysis, and catalog metadata. Room audio lives in a short memory buffer. Catalog recognition sends a fingerprint to Shazam. Artist discovery and charts require internet. With internet disconnected and the local network available, the browser still has local analysis, library matching, and cached chart suggestions.

## Run on a Mac

With FFmpeg and Python 3.10–3.12 installed, start Deckhand in a Mac Terminal:

```sh
bash scripts/run_mac.sh
```

Open [Deckhand](http://127.0.0.1:8765/) on that Mac. The [sample set](http://127.0.0.1:8765/?demo=1) shows the redesigned screens with example tracks. Changes in the sample set are reset on reload. Leave Terminal open while using the booth and press Ctrl+C to stop it. The first run installs the Python dependencies and the models. Models run on the Mac CPU. The local Mac library is stored in `.deckhand/mac` and initially uses **Library + Shazam on demand**. Import the actual recordings you want Deckhand to recognize offline.

Deckhand starts with the default macOS audio input. Choose **Audio input** in the booth to switch between the mic and an installed DJ audio feed. For Serato, enable audio sharing under **Setup → Audio**, then select **Serato Virtual Audio** in Deckhand. If the source shows no audible signal, check that playback is routed to that input. If macOS prompts for microphone access, allow the Terminal app that started Deckhand. Check **System Settings → Privacy & Security → Microphone** if microphone audio is unavailable. [Serato audio routing](https://support.serato.com/hc/en-us/articles/223447488-Audio)

Mac live input uses Core Audio through PortAudio. To override the selected device at startup, run `DECKHAND_DEVICE="MacBook Pro Microphone" bash scripts/run_mac.sh` with the device name. To analyze a recording directly, run `DECKHAND_INPUT_FILE="/absolute/path/to/recording.wav" bash scripts/run_mac.sh`. [PortAudio installation](https://python-sounddevice.readthedocs.io/en/latest/installation.html)

## Install on the Jetson

The tested application path supports Linux ARM64, Python 3.10–3.12, a working ALSA input, FFmpeg, and a systemd user session. Use the existing JetPack installation. Keep the app on a trusted private LAN; anyone who can reach its port can operate the booth or import music.

From the Mac workspace, `bash scripts/deploy_jetson.sh USER@JETSON_HOST` transfers only the application and runs the installer. Use the Jetson’s current IP if it changes. With an existing SSH control socket, set `DECKHAND_SSH_SOCKET` to its path. Each deployment gets its own release folder. The previous release and the shared data directory remain available.

For manual installation:

1. Copy this project to a dedicated directory in the Jetson user's home folder, excluding the Mac virtual environment and any `.deckhand` data. Keep the code and imported music in separate directories.
2. Ensure `python3-venv`, `ffmpeg`, and `alsa-utils` are installed. In the project directory run `bash scripts/install_jetson.sh`. This installs an isolated environment, verifies model downloads against their checksums, and starts the user's `deckhand.service`. Initial installation needs internet. `DECKHAND_PYTHON` selects a compatible interpreter; `DECKHAND_DEVICE` selects a specific ALSA input instead of auto-selecting a USB capture device.
3. Use the address printed by the installer. To check the service, run `systemctl --user status deckhand`. For logs use `journalctl _SYSTEMD_USER_UNIT=deckhand.service -n 50 --no-pager`. An installation intended to start at boot before any user login needs user lingering enabled on that Jetson.
4. To stop the service run `systemctl --user stop deckhand`. To disable automatic startup use `systemctl --user disable deckhand`. The library stays under `~/.local/share/deckhand/` or the configured `DECKHAND_DATA`.

## Verify a set

Import two or three house edits you use, then wait for them to be indexed. Select **Library only** and play one through the speakers into the Jetson mic. Compare title, section, beat phase, and the upcoming cue against the deck. Try a tempo change, a loop jump, and a blend to the next track. Check that recommendations respond to the energy direction and genre or mood filters. Rate a track and change or clear that rating from **Crate → Your taste**. Use a passage with a clear first beat to check downbeat estimates. An evenly accented loop can provide a pulse with no defensible bar phase.

For a same-file performance comparison, run the following command on both machines with the same audio and model assets. On the Jetson, also run it with the service's `DECKHAND_TRT_ENGINE` and matching TensorRT environment. The report shows median and 95th percentile times for warmed local stages, including a one-reference match. The real-set check above measures the speaker-to-mic behavior.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m deckhand.benchmark /path/to/edit.wav \
  --models /path/to/models
```

For development, use one Uvicorn process. An example on a machine with FFmpeg, from the project directory:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/fetch_models.py .deckhand/models
DECKHAND_DATA="$PWD/.deckhand" DECKHAND_INPUT_FILE="/absolute/path/to/track.wav" \
  .venv/bin/python -m uvicorn deckhand.server:app --host 127.0.0.1 --port 8765
```

File replay runs at the original speed and is labeled in the UI. Leave `DECKHAND_INPUT_FILE` unset on the Jetson. HTTP integration tests use `httpx`. Run `.venv/bin/python -m unittest discover -s tests` in an environment with it installed. Set `DECKHAND_TEST_MODELS` to your downloaded model directory to run the weight-dependent checks.

## Recognition and models

ShazamIO 0.9.0 creates the signature locally and queries Shazam's catalog. Catalog IDs identify recordings; a locally aligned track provides the file clock. The booth uses timestamped microphone excerpts and a tempo-adjusted local matcher. It requires two consistent, distinctive alignments and suppresses stale cue clocks. [ShazamIO release](https://pypi.org/project/shazamio/0.9.0/)

Discogs-EffNet takes 16 kHz mono audio through the MusiCNN frontend and produces style scores and audio embeddings. The MTG-Jamendo mood/theme head and four supplementary mood heads produce multiple mood tags. A vocal presence head detects sustained vocal entries. Structural segmentation uses changes in the learned audio embeddings. S-KEY estimates musical key with a chroma fallback. The installer includes the model publishers' metadata and terms. On the Orin Nano, the main model can use a native TensorRT engine with per-batch checks against CPU output. The engine build command is in `deckhand/trt.py`. Create `discogs-effnet-fp32.plan` in the model directory and rerun the installer to enable it. Key, mood, and vocal models use CPU ONNX. The live state reports `model_provider` and successful `gpu_batches`. [MTG model catalog](https://essentia.upf.edu/models.html)

Drop cues use a dedicated local classifier over changes in bass, attacks, and rhythmic pulse. The bundled weights are trained on synthetic house-style examples. For a set-specific model, label real timestamps with a JSON manifest such as `[{"audio":"edit.wav","drops":[31],"not_drops":[52]}]`. Collect at least eight examples for each class with a complete seven-second context on each side. Audio paths are relative to the manifest or absolute. Train the replacement, then restart Deckhand. Indexed tracks refresh in the background.

```sh
.venv/bin/python -m scripts.train_drop_model --manifest /path/to/drop-labels.json \
  --output "$HOME/.local/share/deckhand/models/drop-classifier.json"
```

### Train cue detection on annotated recordings

The optional temporal cue model learns to detect drops and vocal entries from how Discogs-EffNet embeddings, vocal probabilities, and rhythm change around each candidate time. It runs locally when Deckhand indexes a track. The booth still requires a reliable match to the exact audio edit before counting down to a cue.

Create a JSON manifest with annotated cue times in seconds. Give alternate edits of one original the same `recording` identifier. Include both cue types in the training and held-out recordings, and annotate all occurrences in each file. The trainer uses recording groups for the split, so alternate edits stay together.

```json
[
  {"audio":"edit.wav","recording":"original-track-id","drops":[31.2],"vocal_entries":[47.4]}
]
```

Audio paths may be absolute or relative to the manifest. The following command writes a model and a separate held-out comparison against the built-in detector. The example manifest above shows a single entry. Training requires at least three recording groups.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.train_cue_model \
  --manifest /path/to/manifest.json --models .deckhand/models \
  --output /path/to/cue-model.json --metrics /path/to/cue-evaluation.json
```

Place `cue-model.json` in Deckhand’s model directory and restart the service. On the Mac runner this is `.deckhand/models`. On the Jetson installer it is `~/.local/share/deckhand/models`. Deckhand refreshes indexed tracks in the background when the cue model changes. With the supplied models and no custom temporal weights, Deckhand uses the built-in drop classifier and vocal-entry rules.

For a smoke test of training and evaluation, run `.venv/bin/python -m scripts.make_cue_training_fixture /path/to/new-fixture-dir`, then pass its `manifest.json` to the trainer with `--label-source 'Synthetic audio smoke fixture'`. The generated figures measure the workflow on synthesized beats and vocal-like tones. Use annotated recordings for a cue-accuracy claim about DJ sets.

### Learn transition preferences from comparisons

After an anchor track is playing, open **Up next → Library → Compare tracks**. Listen to two available tracks in the chosen energy direction and pick the better transition. Deckhand stores that pairwise choice locally. After six choices across at least two different anchor recordings, a fitted model adjusts ranking within each energy direction. It uses the same evidence as the initial ranking, including learned sound similarity, tempo, key, energy, and mood. It refits as more comparisons are saved and keeps learning from those choices after a restart.

To measure how well the ranker predicts choices on held-out anchor recordings, collect comparisons across at least three originals and run:

```sh
.venv/bin/python -m deckhand.transitions /path/to/deckhand.sqlite3
```

The output reports how many comparisons were evaluated and the prediction accuracy for the heuristic feature score and the learned correction. A fold needs enough comparisons in its training recordings before it contributes to the results.

See the [hardware guide](../hardware/README.md) for the printable enclosure components and fitting instructions.

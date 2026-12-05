# Deckhand

Deckhand is a DJ dashboard for the Jetson Orin Nano. It listens through a USB microphone and shows the current track, cue countdowns, and suggestions for what to play next.

## Set up on the Jetson

1. Start with JetPack and Python 3.10 to 3.12. Connect a USB microphone and put the Jetson and your laptop on the same private network.
2. Install the prerequisites and run the installer from the repository folder.

   ```sh
   sudo apt update
   sudo apt install git python3-venv ffmpeg alsa-utils
   git clone https://github.com/rhahudson1/Deckhand.git
   cd Deckhand
   bash scripts/install_jetson.sh
   ```

3. Open the address printed by the installer in a browser on your laptop. The dashboard uses port **8765** by default.
4. In **Library**, import the exact tracks or edits you plan to play. In **Booth settings**, select **Library only**, then play an imported edit near the microphone to check matching and cue timing.

The first installation downloads the audio models and starts `deckhand.service`. Your library stays on the Jetson under `~/.local/share/deckhand/`. If the code is already on your Mac, `bash scripts/deploy_jetson.sh USER@JETSON_HOST` installs it over SSH.

See the [setup and model guide](docs/setup-and-models.md) for TensorRT, cue training, and testing. The [hardware guide](hardware/README.md) includes the printable Jetson cradle and microphone saddle.

# ReelForge Library

Free media for ReelForge, the local video editor that Claude can drive: stock video, overlays (light leaks, film
burns, particles, grain), music, sound effects and images.

ReelForge includes this library by default. Browse it under **Assets → Library**; a file is downloaded only when you
add it to a project. To use it in a ReelForge setup that doesn't list it, add `gh:Tekush1/public` under
**Library → ⚙**.

## Layout

| Folder     | What goes in it                                                                    |
| ---------- | ---------------------------------------------------------------------------------- |
| `video/`   | Stock footage: b-roll, backgrounds, loops                                          |
| `overlay/` | Light leaks, film burns, particles, dust, grain (added on top with a screen blend) |
| `music/`   | Music beds and loops                                                               |
| `sfx/`     | Whooshes, hits, risers, transitions                                                |
| `image/`   | Textures, backgrounds, stickers                                                    |

Sub-folders become search tags: `sfx/whoosh/fast-01.wav` is tagged `whoosh`.

## Music

`music/` has 16 original tracks of about a minute each, every one with an intro, a main part and an ending:

| Style                   | Tracks                                                         |
| ----------------------- | -------------------------------------------------------------- |
| Chill                   | Lo-fi Chill (85 BPM), Ambient Calm, Sad Piano (70 BPM)         |
| Hip-hop                 | Boom Bap (90), Dark Trap (140), Phonk Drift (130)              |
| Dance                   | House Groove (124), EDM Drop (128), Drum & Bass Rush (174)     |
| Pop, retro, latin       | Upbeat Pop (120), Synthwave Night (110), Reggaeton Dembow (95) |
| Indian                  | Desi Dhol (100), Devotional Raag (70, Raag Bhupali)            |
| Cinematic and corporate | Epic Cinematic (100), Inspiring Rise (100)                     |

They were composed and synthesised by [tools/generate_music.py](tools/generate_music.py) with numpy: no samples, loops
or recordings from anywhere. The tracks and the script are dedicated to the public domain
([CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/)): use them anywhere, commercially too, without credit.
They are mastered to -14 LUFS (the calm ones a little lower) with true peaks below -1 dBTP, and their BPM is in the
library, so ReelForge can cut on the beat right away. If a platform's content-ID ever claims a video that uses one,
dispute it with a link to this repository.

To change a track or add one, edit the script and run it (Python 3.10+, numpy, ffmpeg with libmp3lame), then rebuild
the manifest as described below. The same script always produces the same files.

```bash
python tools/generate_music.py --list
python tools/generate_music.py                  # every track
python tools/generate_music.py --only phonk     # just one
```

## Adding files

1. Put the file in the right folder.
2. Say who made it and under which licence it is shared. A `meta.json` in a folder applies to every file below it; a
   `<file>.json` next to a file applies to that file only:

   ```json
   {
     "license": "CC0-1.0",
     "author": "Name",
     "source": "https://where-it-came-from.example"
   }
   ```

   Only add files you made yourself or that are free to share (CC0, CC-BY, …). The builder refuses files without a
   licence.

3. From the ReelForge folder, rebuild the manifest:

   ```bash
   npm run library:build -- ../reelforge-assets
   ```

   This updates `library.json`, `thumbs/` and `CREDITS.md`.

4. Commit everything and push.

GitHub refuses files over 100 MB. Upload those to a [release](https://github.com/Tekush1/public/releases) of this repo
instead, keep the local copy here, and give it a sidecar with the download URL, e.g. `drone-4k.mp4.json`:

```json
{ "url": "https://github.com/Tekush1/public/releases/download/v1/drone-4k.mp4" }
```

The builder then measures the local copy and keeps it out of git.

## Licences

Every file keeps its own licence, listed in [CREDITS.md](CREDITS.md) and in `library.json`. Files under CC-BY need
attribution in the video that uses them; ReelForge's `credits` tool lists the lines to copy into the description.

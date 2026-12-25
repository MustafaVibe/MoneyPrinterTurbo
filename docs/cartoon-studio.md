# Cartoon studio

`scripts/cartoon_studio` renders wordless, hand-drawn cartoon parables for TikTok, Reels and Shorts: a hook in a white box on top, the cartoon in the middle, sound effects instead of a voice-over. It is a standalone tool and does not touch the WebUI, the API or `config.toml`.

Everything runs locally on open models, so there are no API costs. The default settings need no GPU and fit into 16 GB of RAM, but they are slow: expect two to four hours for one minute of video on four CPU cores.

| Step | Script | Model or source | License |
| --- | --- | --- | --- |
| Pictures | `keyframes.py` | FLUX.2 [klein] 4B | Apache 2.0 |
| Motion | `clips.py` | FastWan2.2-TI2V-5B-FullAttn | Apache 2.0 |
| Sound | `sound.py` | FSD50K recordings, own synthesis | CC0 only, enforced by the script |
| Edit | `assemble.py` | FFmpeg, OpenCV | – |

## Setup

Use a separate environment, because the models need packages the app does not:

```bash
uv venv .venv-cartoon --python 3.12
uv pip install --python .venv-cartoon/bin/python torch diffusers transformers accelerate \
  sentencepiece ftfy safetensors scipy pillow opencv-python-headless soundfile huggingface_hub
.venv-cartoon/bin/hf download black-forest-labs/FLUX.2-klein-4B --local-dir models/klein \
  --exclude flux-2-klein-4b.safetensors
.venv-cartoon/bin/hf download FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers --local-dir models/fastwan
```

You also need a bold TTF for the hook, for example [TikTok Sans](https://fonts.google.com/specimen/TikTok+Sans) (OFL).

## Render a story

```bash
STORY=scripts/cartoon_studio/stories/skip_button.toml
PY=.venv-cartoon/bin/python
$PY scripts/cartoon_studio/keyframes.py $STORY --model models/klein
$PY scripts/cartoon_studio/clips.py     $STORY --model models/fastwan
$PY scripts/cartoon_studio/assemble.py  $STORY --font TikTokSans.ttf
```

All output goes to `storage/cartoon_studio/<slug>/`, which Git ignores. Finished pictures and clips are never rendered twice, so you can stop and continue at any time. `assemble.py` also works before the clips exist: shots without a clip fall back to their still, which gives you a quick animatic.

Look at the pictures before you animate them. To redo one, change its `seed` or `prompt` and run `keyframes.py … --only <id> --force`. You can also retouch a PNG by hand; the next steps use whatever file is there.

## Write a new story

Copy an existing file in `stories/` and change it.

- `[cast]` holds descriptions you insert into prompts as `{name}`. Repeating the exact same words keeps a character recognizable.
- `[[keyframes]]` are the pictures. `refs` names earlier keyframes as visual references. Use `ref_scale = 0.75` or more to keep the composition, for example for before-and-after pairs.
- `[[shots]]` are the cuts. Give a shot a `motion` prompt for generated video, `poses` for cheap pose-to-pose animation, or neither for a camera move. `loop = true` plays a short clip back and forth, for repeated actions such as hammering a button. `skip = true` enters with the fast-forward flash.
- `[[sounds]]` are placed relative to a `shot`. `fsd/<id>` is a Freesound ID from the FSD50K dev set, `synth/<name>` a generated effect.

TikTok's Creator Rewards Program only counts videos of at least one minute, so the bundled stories stay just above that. TikTok also requires a label on AI-generated content that looks realistic and asks for original work; do not copy another creator's characters, jokes or music.

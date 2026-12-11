# Phrase Clock

Phrase Clock slows a recording to exactly 1.7 times its original length while retaining the original speaker's pitch. It is a deterministic entry in Mozilla's *Speaking, Fast and Slow* challenge. The public evaluator scored release 3595 at **0.9074 speaker similarity** and a **0.6965 capped UTMOS ratio**. The same timing planner using Rubber Band instead of pitch-synchronous reconstruction scored 0.9051 and 0.4615 on release 3593. These are public-phase scores. [Organizer's leaderboard](https://competitions.mozilladatacollective.com/competitions/6/speaking-fast-and-slow/leaderboard/)

## Hear the timing change

The short example plays five mathematically generated tones separated by silence. The two recordings have the same tones in the same order. The example uses a uniform duration grid so anyone can reproduce it without competition data. [Original WAV](examples/original.wav) · [Slowed WAV](examples/slow.wav)

```console
python -m pip install -r requirements.txt
python -m pip install --no-deps praat-parselmouth==0.4.7
python tools/demo.py
```

## From source to slowed speech

1. The planner learns nine normalized timing landmarks from paired natural and deliberately slowed readings. Aggregate timings are grouped by utterance duration and the presence of a pause.
2. Praat finds voiced periods in the source. A duration tier maps the measured clock to the requested length. Pitch-synchronous overlap-add reuses the original source periods. The waveform starts and ends at its original PCM values.
3. An independent WAV reader checks the output archive. All 1,934 submitted files were 48 kHz mono PCM16. Every duration was exact to the nearest sample, the first and last 280 samples of every utterance matched, and all 365,117,179 output frames were below PCM full scale.

## Reproduce the competition entry

Use Python 3.12. Registered participants can download the official development archive, test archive and trimming script. Place these in a local `private/` folder. The code verifies the original input hash and identifies the aggregate grid used for the published release. Install the version of librosa documented below to prepare development pairs. The training and evaluation functions operate locally. [Organizer's download page](https://competitions.mozilladatacollective.com/competitions/6/speaking-fast-and-slow/data/)

```console
python -m pip install librosa==1.0.0
python tools/prepare_pairs.py --archive private/dev.tar.gz --helper private/trim.py --output private/dev-trimmed.zip
python tools/fit_clock.py --dev private/dev-trimmed.zip --output private/official-clock.json
python -m phraseclock build --renderer pulse-clock --input private/test.zip --output private/pulse-submission.zip --grid private/official-clock.json --report private/verified-build.json --workers 4
python -m phraseclock verify --input private/test.zip --output private/pulse-submission.zip --report private/independent.json
```

The expected submission ZIP is 641,995,072 bytes, SHA-256 `c84f9b3c13682aa281b0ff05cf2437355465d82fb71cd956e4c4d0c3b2c7fd03`. The optional earlier renderer requires the Rubber Band 4.0.0 CLI. On Windows, `python tools/get_renderer.py` installs a hash-verified publisher binary in the local work folder. On other systems, install that version and set `PHRASECLOCK_RUBBERBAND` if needed. Run `python -m unittest discover -s tests -v` for the source, PCM, package and synthetic tests.

## Evaluation and authorship

The final entry uses the official development pairs and mathematical test signals. Of 473 pairs, 184 went into the timing grid and 101 into model selection. On the remaining 188 pairs, previously used to evaluate the first renderer, median local timing error was 101.18 ms for pitch-synchronous reconstruction and 102.03 ms for Rubber Band. Mean spectral-shape cosine improved from 0.985972 to 0.987389. Mean retention of strongly periodic regions decreased from 0.993242 to 0.987803. Local acoustic measures cannot establish a listener's comprehension.

The entrant commissioned the project. OpenAI Codex designed, implemented and evaluated it. No restricted audio, transcripts or individual recording metrics were sent to Codex or a third-party inference service. An earlier separate WSOLA prototype evaluated public audiobook data and was discarded. The entrant disclosed this history to the organizers. It contributed no external recordings, weights or tuned parameters to either submitted system.

This repository contains the original algorithm and synthetic demonstration under MPL 2.0. Praat/Parselmouth and the optional Rubber Band binary are licensed and distributed separately. [MPL 2.0](LICENSE) · [Parselmouth](https://parselmouth.readthedocs.io/en/stable/) · [Rubber Band](https://breakfastquay.com/rubberband/) · [Competition rules](https://competitions.mozilladatacollective.com/competitions/6/speaking-fast-and-slow/rules/)

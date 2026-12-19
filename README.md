# Speech Atlas

[Open the live dashboard](https://speech-atlas-bala.unhurriedlarch9.chatgpt.site) · Private access

Speech Atlas turns multilingual conversations into speaker-labelled audio clips and transcripts. From 82 recordings, 951 clips passed screening for training.

[Language breakdown](REPORT.md#languages) · [Selection rules](REPORT.md#selection-rules) · [Run locally](#run-locally) · [Evaluation](#held-out-evaluation)

## Listen and compare

The dashboard shows aggregate results. To hear a clip and compare transcripts, choose **Open review ZIP** and select `Review-all.zip` without extracting it. Audio and text stay in your browser.

<details>
<summary>Why does Training show 973 clips?</summary>

The archive keeps 22 flagged clips alongside the 951 selected for training. Choose **Training → Default subset** to exclude them. For training code, read `all-clips/train.jsonl` from `ASR-Training-Dataset.zip`.

</details>

## Architecture

[![Speech Atlas pipeline from recording to private review](architecture.svg)](architecture.svg)

IndicConformer CTC writes the transcript in the original script. Whisper Large V3 predicts the language. Whisper or SraVaani supplies a second transcript for comparison.

## Run locally

From the repository root in PowerShell 7 on Windows, pass an audio file, folder or ZIP. Install Python 3.11 and make sure `curl.exe` and `tar.exe` are on your path.

~~~powershell
.\run.ps1 "D:\Audio\new-batch" -CheckLanguage
~~~

The first run downloads the models. The [batch runner](pipeline.py) runs the baseline. The assignment also used [separate recovery passes](REPORT.md#selection-rules).

<details>
<summary>Where do I find the results?</summary>

Open the run directory printed in the terminal.

| File | Use |
|---|---|
| `explorer/dashboard.html` | Listen to clips and inspect decisions |
| `explorer/training/metadata.jsonl` | Read selected Indic transcripts and metadata |
| `outputs/input-map.jsonl` | Check for input decoding errors |

</details>

## Held-out evaluation

**14.7% automated acceptance rate.** Of 204 clips from 10 recordings, 30 passed and 174 were flagged. Transcription accuracy was not measured.

The most common flags were duration under one second (64), low transcript confidence (39), low word confidence (37) and text integrity issues (36). Flags overlap. [See the evaluation and its limits](REPORT.md#evaluation-and-limits).

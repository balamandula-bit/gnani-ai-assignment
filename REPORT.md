# Speech Atlas | Dataset report

[Run locally](README.md#run-locally) · [Languages](#languages) · [Selection rules](#selection-rules) · [Evaluation](#evaluation-and-limits)

## Release 04

Use **`all-clips/train.jsonl`** in `ASR-Training-Dataset.zip` for the 951 selected clips. The other 22 are in `all-clips/review-first.jsonl` because of language uncertainty, conflicting language or channel evidence, or text integrity warnings.

| Stage | Count | Coverage |
|---|---:|---|
| Source audio | 82 recordings | 5 h 30 min 27 s |
| Initial segmentation | 5,585 clips | 81 recordings yielded playable clips |
| Review archive | 5,632 entries | Includes 47 rebuilt utterances that overlap earlier cuts |
| Candidates | 973 clips | 1 h 07 min 32 s across 36 recordings |
| Training manifest | **951 clips** | **1 h 06 min 02 s** |

Training on the full review archive would duplicate some speech. Durations sum across channels, which can share recording time.

## Languages

| Language | Training | Flagged | Candidates |
|---|---:|---:|---:|
| Kannada | 438 | 3 | 441 |
| Bengali | 225 | 4 | 229 |
| Tamil | 158 | 5 | 163 |
| Hindi | 100 | 8 | 108 |
| Gujarati | 30 | 0 | 30 |
| Urdu | 0 | 2 | 2 |
| **Total** | **951** | **22** | **973** |

## Selection rules

Silero VAD locates speech. Pyannote segmentation and speaker embeddings separate turns. A mono channel can still contain two voices, so uncertain speaker assignments and overlap trigger additional checks.

Whisper Large V3 predicts the language. Nearby turns help route short clips. Later passes also check MMS language predictions and the writing system. IndicConformer CTC produces the original-script text.

| Screening pass | Minimum language score | Maximum text difference |
|---|---:|---:|
| Original and strict recheck | 0.85 | 20% |
| Extended recovery | 0.80 | 25% |
| Under two seconds | Parent pass plus context checks | 10% |

<details>
<summary>How did we compare transcripts?</summary>

We compared IndicConformer with Whisper for 164 candidates and SraVaani TDT for 809. SraVaani CTC shares the TDT encoder, so it served as a diagnostic only.

We normalized Unicode, case, spacing and punctuation, then divided character edit distance by the longer text length. Empty outputs failed. We also checked repetition, character rate, timestamps, missing words and conflicts with detected speech. Two models can agree on an incorrect word.

</details>

<details>
<summary>How did we recover short or uncertain turns?</summary>

Short-turn recovery required at least one second of audio, supporting nearby turns and speaker checks. The tighter 10% limit applied to 155 candidates under two seconds. Rebuilt utterances retained source samples and required CTC evidence across the joined turns.

Selected speaker checks required two supporting references from the same recording and channel, a second match of at least 0.50 and a margin of 0.05 over competing speakers. WeSpeaker ResNet34 rechecked existing assignments.

</details>

## Reading the manifest

Audio is 16 kHz, 16-bit mono PCM WAV. Use `split` and `default_training` for the final decision. Earlier flags can reflect a previous screening pass.

<details>
<summary>Look up a field</summary>

| Fields | Meaning |
|---|---|
| `file_name`, `clip_sha256` | Path relative to `all-clips` and file checksum |
| `duration`, `sample_rate` | Seconds and Hz |
| `source`, `source_rate`, `source_start`, `source_end` | Original recording, sample rate and offsets in source frames |
| `channel`, `speaker_id` | Zero-based channel and speaker ID local to that recording and channel |
| `text`, `language`, `model` | Training transcript, language and recognizer |
| `validator`, `validator_text` | Comparison model and its transcript |
| `independent_difference`, `validator_threshold` | Measured difference and allowed maximum |
| `training_tier`, `needs_review`, `human_verified` | Selection group and review status |

Whisper word times apply only to the Whisper transcript.

</details>

## Scaling beyond the assignment

The runner processes local batches. For larger jobs, keep each recording together so workers retain speaker and language context. Separate CPU decoding from GPU inference. Cache by audio hash, model revision and settings. Retry failed batches independently and check for duplicate clips and shared sources before merging manifests. Thousands of hours remain untested.

## Evaluation and limits

**30 of 204 clips passed automated screening (14.7%).** The other 174 had at least one flag. No recording or clip hash overlapped the candidates.

All 30 passes were labelled Gujarati, and 29 came from one recording. The split changed during development. Speaker identities across recordings are unknown. Without human reference transcripts, these results cannot establish word or character error rates.

<details>
<summary>Why were 174 clips flagged?</summary>

92 had one flag and 82 had several. Only 14 failed solely because they were shorter than one second.

| Most frequent flags | Clips |
|---|---:|
| Under one second | 64 |
| Low transcript confidence | 39 |
| Low word confidence | 37 |
| Text integrity issues | 36 |

</details>

<details>
<summary>What happened on fresh audio?</summary>

Synthetic Hindi and Tamil produced three speech clips. All went to review for uncertain language. Silence produced no training clip.

A separate export check used two previously selected Hindi and Tamil clips with added silence. Both exported with matching normalized Indic and Whisper text.

</details>

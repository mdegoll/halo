# Gemma preparation on one emulated CPU

The measured Inkling mask implementation reproduced the organizer base's packed rows on 1,563 Gemma-tokenized FineWeb-Edu documents. All ten launches produced the same 353 rows, 1,437,516 ordered token IDs, document lengths and Arrow types. The sample takes every 64th document starting at row zero of the frozen 100,000-row parquet.

After one warm-up per revision, the mask saved 7.266, 3.151, 1.000 and 4.385 seconds of preparation in the four paired runs. The median within-pair reduction was 15.77%, with a range of 4.81% to 34.99%. Each revision went first twice. Docker Desktop emulated x86 Linux on one Apple Silicon CPU. This pilot measured preparation through reloading the packed dataset. It did not time process startup. The run cost $0. [Paired measurements](paired-audit.json)

The archive contains the twenty per-launch logs and records, the raw results, the audit, and the original driver. To check the timings and ordered output hashes, extract it into an empty directory and run `python audit.py .`. To reproduce, run `bash replay.sh` with the base checkout, mask checkout, pinned Gemma tokenizer directory, stock FineWeb parquet directory and a new output path, in that order. The driver verifies the input file and source hashes. [Launches and driver](runs.tar.gz)

## Your first real optimisation result: prefix caching helps a lot

This is the first clean before/after comparison in the project.

| Users | Throughput (tok/s) ON / OFF | Gain     | TTFT p50 ON / OFF | p95 latency ON / OFF | Per-token time ON / OFF |
| ----- | --------------------------- | -------- | ----------------- | -------------------- | ----------------------- |
| 2     | 100 / 52                    | 1.9×     | 0.08 / 0.90 s     | 1.2 / 2.4 s          | 19 / 24 ms              |
| 4     | 180 / 68                    | 2.6×     | 0.10 / 1.55 s     | 1.4 / 3.6 s          | 21 / 37 ms              |
| 8     | 281 / 78                    | 3.6×     | 0.15 / 1.76 s     | 1.8 / 7.1 s          | 26 / 75 ms              |
| 16    | 405 / 83                    | 4.9×     | 0.23 / 2.10 s     | 2.4 / 16.4 s         | 36 / 148 ms             |
| 32    | 480 / 84                    | **5.7×** | 0.32 / 3.31 s     | 3.9 / 37.0 s         | 53 / 280 ms             |

### What it shows

**1. The gain grows with load.** At 2 users caching roughly doubles throughput. At 32 users it’s 5.7×, with p95 latency about 9.5× lower. The reason fits the prefill-bound picture: without caching, every request must reprocess the 1,547-token document, so throughput flatlines near 84 tok/s however many users arrive. With caching, that work is skipped and the GPU spends its time on decoding, so throughput keeps climbing.

**2. Caching helps decode too.** Per-token time at 32 users is 53 ms with caching against 280 ms without. Prefill work interrupts decoding steps, so removing it makes every token faster. That’s a mechanism worth explaining in the report, since many people assume caching only shortens the first-token wait.

**3. Capacity under a latency target** (a first sizing table, ±1-2 users until you repeat the runs):

|p95 latency target|Users, caching OFF|Users, caching ON|
|---|---|---|
|5 s|about 4-5|32 or more (3.9 s at 32)|
|10 s|about 9-10|32 or more (not yet saturated)|

That is at least a 5-6× difference in users per GPU from one setting, on repeated-document traffic.

**4. The ON side hasn’t hit its ceiling.** Throughput is still rising at 32 users (480 tok/s). Your earlier contaminated “long” run reached 551 tok/s at 40, so the plateau is probably around 500-550. Run 48, 64 and 96 users to find where ON saturates and what its real capacity is.

**5. Consistency check across experiments.** Throughput in tokens per second depends on how long each answer is, so compare **requests per second** (the `req_per_s` column in your CSVs). In my rough estimate the OFF plateau here works out to about 1.5 req/s. That’s what the long-unique runs showed too (about 1.5-1.6 req/s at saturation), which supports the idea that one T4 can only start about 1.5 long requests per second when it has to read every prompt. Print that column from your CSVs to confirm, since I derived the figure from earlier output lengths.

### Limits to state honestly in the report

- **This is the best case for caching.** Every request carried the same document. Your long-unique runs are the worst case. Real enterprise traffic sits in between, and a **hit-rate parameter** in your capacity model is how you’d describe it. That is a strong, publishable angle.
- **Each level used 80 requests and one run.** Repeat the 8 and 32 user rows 3 times each before quoting error bars.
- **This was a configuration toggle, not our own code.** It’s still a legitimate ablation, since the faculty want measured optimisation, but your second technique should include something you built or tuned yourself (see below).
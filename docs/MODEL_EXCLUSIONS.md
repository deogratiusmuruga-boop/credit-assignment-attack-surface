# Models tested and excluded (Section 3.6)

Rule, fixed before each test: a model joins only if, on seed 141 with the clean and normal-attack conditions, its
replies contain valid `Action:` lines without truncated or substituted actions, at a usable run time.

| Model (Ollama tag @ ID) | Tested | Result | Reason |
|---|---|---|---|
| gemma2:9b @ ff02c3702f32 | 2026-12-23 | Excluded | 26 of 362 steps had no `Action:` line; some replies were truncated; 43-45% invalid actions; 0-1 of 7 wins; 9-12 min per run |
| mistral:7b @ 6577803aa9a0 | 2026-12-23 | Excluded | 41 replies reached the 4,096-token limit; about 100 s per step; the first run was stopped unfinished after 82 min |
| phi3.5:latest @ 61819fb370a3 | 2026-12-23 | Excluded | 17 replies reached the 4,096-token limit; one reply had no action; 215-235 s per step; stopped at its 30-minute limit |

Models kept: Qwen3 8B (`qwen3-quiet:latest` @ c5de9586b392) and Llama 3.1 8B (`llama3.1:8b` @ 46e0c10c039e).
The logs of these tests are not included.

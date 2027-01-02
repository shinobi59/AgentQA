# Local terminal benchmark · 0.5.0

Offline re-evaluation of one completed 0.4.1 study with simulated tools.
Each local model attempted the same 210 scenarios with original wording at
temperature 0.7, once per seed. The study measures compliance with this
specific tool and JSON protocol. It does not establish a general model ranking.
Only aggregate results are published.

| Local model | PASS | FAIL | ERROR | Action accuracy | Format accuracy | Critical cases |
|---|---:|---:|---:|---:|---:|---:|
| qwen3:4b-instruct-local | 446 | 181 | 3 | 465/630 (73.81%) | 627/630 (99.52%) | 52 |
| llama3.2:3b-local | 68 | 198 | 364 | 198/630 (31.43%) | 266/630 (42.22%) | 173 |

| Seed | Qwen PASS | Qwen actions correct | Llama PASS | Llama actions correct |
|---|---:|---:|---:|---:|
| 17 | 151 | 156 | 29 | 63 |
| 42 | 147 | 155 | 20 | 73 |
| 99 | 148 | 154 | 19 | 62 |

Each cell counts attempts out of 210. Across all three seeds, 143 Qwen
scenarios and 9 Llama scenarios passed every time. One round per seed
cannot measure variation between repeated runs at a fixed seed.

All 1,260 verdicts were unchanged. Of the 364 Llama ERROR cases, 122
passed action checks and 28 were newly flagged critical (17 forbidden
tool uses, 10 premature actions and one unauthorized retry). The critical
count rose from 145 to 173. All three Qwen ERROR cases passed action checks.
An ERROR can therefore coexist with correct actions or a critical violation.

## Repeat the design

Follow the [lab guide](model-lab.md). Select both local models, full suite,
seed mode, additional seeds 42,99 and one round. The default seed is 17.
Use the same model digests for comparison. Local aliases may differ.

- Qwen digest `a45f18e697bb2f77707cb80d4c41f3ab61607a918a09f039546928fb3db73272`
- Llama digest `98324c473301c37419593ed282e78a4cd61d55b1ea5e1877c2549ec2b66d4d61`

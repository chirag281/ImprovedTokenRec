# Authors' released checkpoints (Google Drive folder 12OFUuX7a5v7khx_MZiel04N0x5prkdGy)

Evaluated 2026-11-11. Files are dated 2024-09-24 10:38 IST, the day of the repo's first commit (09e4351, branch early_access).

## How they were run
- The released test path: `main.py --no_train` -> `test.py`, `T5Tokenizer(legacy=False)`, fp32, max_length padding.
- transformers 4.35.0 (the version in the checkpoints' config.json) in `env435` (+ protobuf 3.20.3). Under 4.28 the tokenizer fails to load (`Non-consecutive added token '<extra_id_99>'`).
- The shipped lgn vectors, train/test files and codebook files are byte-identical to the Sep 2024 first commit.
- The Sep 2024 prompt has no prefix; the current `'\n'` prefix gives identical token ids (checked on 200 users each for LastFM and Beauty).
- History cap 100, which is the Sep 2024 default and the paper's Table I setting. Cap 50 was also run (`logs/authors_eval_<D>_cap50.log`).
- `test.py` now loads `projection.pt` with `map_location=device`, because the Beauty and Clothing files were saved on cuda:1. This has no effect on results.

## Results: paper protocol, cap 100 (HR@10 / HR@20 / NDCG@10 / NDCG@20)
| Data | Paper Table | Authors' checkpoint | Our rerun of original | Our method (KD) |
|---|---|---|---|---|
| LastFM | .0532/.0936/.0247/.0348 | .0615/.1028/.0304/.0409 | .0495/.0872/.0241/.0335 | HR@20 .1523, NDCG@20 .0674 (3 seeds) |
| ML1M | .1008/.1677/.0528/.0697 | .1323/.2015/.0691/.0866 | training | control: .1344/.2045/.0695/.0872; KD training |
| Beauty | .0407/.0615/.0222/.0276 | .0429/.0672/.0231/.0292 | .0314/.0518/.0162/.0214 | .0624/.0918/.0330/.0404 |
| Clothing | .0171/.0240/.0108/.0112 | .0149/.0241/.0076/.0099 | .0114/.0197/.0054/.0075 | .0249/.0386/.0132/.0167 |

Paired bootstrap (2000 resamples) of our method minus the authors' checkpoint, paper protocol, HR@20 and NDCG@20. Logs: `cmp_<d>_authors_cap100.log`.
- LastFM: every KD seed is ahead by +.044 to +.054 HR@20 and +.025 to +.029 NDCG@20. All intervals exclude 0.
- Beauty: +.0246 HR@20, +.0111 NDCG@20. Both significant.
- Clothing: +.0146 HR@20, +.0068 NDCG@20. Both significant.
- ML1M (control, no KD): +.0031 HR@20 [-.0083, +.0147], +.0004 NDCG@20. This is a tie.
- ML1M on the clean protocol: the control leads by +.0389 HR@20 and +.0170 NDCG@20, both significant (.1599/.0692 vs .1210/.0522).

`compare_runs.py` scores in bf16. Its numbers for the checkpoints are within 0.001 of `test.py`'s fp32 numbers. Our runs' numbers under env435 equal the earlier env results.

## Notes
- Each released checkpoint is the best epoch on the test set. The released train.py saves whenever HR@10+NDCG@10 on the validation loader improves, and that loader is built from the test rows. The checkpoints' scores match the best epochs in the authors' own logs (results/*/valid_metric_record.csv), for example LastFM epoch 65 .0633/.0323 against the checkpoint's .0615/.0304. Comparing against these checkpoints therefore favours the authors.
- Our rerun of the original code is below the checkpoints. It used the current defaults (training cap 50, batch 128) and kept the last epoch. The authors used cap 100, batch 48 and the best epoch on test.
- The first commit's main.py appends the test rows to the training set (`# delete!`; removed 44 min later in 18efc63). This does not leak the test answers. LLM4RecTrainDataset trains each row on its second-to-last item and drops the last one, which is the test target.
- The released tokenizer (VQ) checkpoints load only into the 2024 MQ class. They reproduce the shipped codes for LastFM and ML1M (items 100%, users 99.2% and 98.4%). For Beauty and Clothing they reproduce 0% of the codes. This was not investigated further, because the backbones run on the shipped codebook files and reproduce the paper's numbers.

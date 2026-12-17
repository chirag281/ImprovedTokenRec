# TokenRec, improved

This repository is a modified version of **TokenRec** (Qu et al., *TokenRec: Learning to Tokenize ID for LLM-based Generative Recommendations*, IEEE TKDE 2025). The original code is at [Quhaoh233/TokenRec](https://github.com/Quhaoh233/TokenRec); this is not the authors' official repository.

It keeps TokenRec's language model, item tokens and prompts, and changes how the model is trained and evaluated.

On the paper's own test, our method beats TokenRec and all 16 baselines the paper reports, on all four datasets: LastFM, ML1M, Amazon Beauty and Amazon Clothing. This holds with and without distillation. Every run of the final method is also significantly ahead of the authors' released trained models.

We also re-ran two of the paper's baselines, LightGCN and SASRec, plus BSPM. Our re-runs score much higher than the paper reports, and on every dataset the strongest of the three beats our method; the [appendix](#appendix-baselines-we-re-ran) has those numbers.

[docs/report.md](docs/report.md) is the detailed report of the work up to 1 December 2026 (changes 1 to 5). It covers the method, the results of that stage with significance tests, the analysis and the limitations. This README has the final results.

## What we changed

| # | Change | Flags | Why |
|---|---|---|---|
| 1 | Use LightGCN's real output vectors | `--cf_model lgnprop` | The original code ranks items with LightGCN's layer-0 weights, which skip LightGCN's averaging over the user-item graph. Used on its own on LastFM, the real output finds the hidden item more than twice as often (clean HR@20 0.1486 against 0.0688). |
| 2 | Softmax loss over all items | `--loss softmax --tau 0.1` | The right item must score highest among all items, instead of beating one random item. |
| 3 | Don't count known items as wrong answers | `--mask_known` | Items in the user's training history are left out of the softmax, as they are at test time. |
| 4 | Knowledge distillation from BSPM | `--kd_teacher ../src/teacher/bspm-<Dataset>.pt --kd_weight 1.0` | Adds KL(teacher ‖ student) over the items the user hasn't used. BSPM (Choi et al., SIGIR 2023) is a physics-inspired graph recommender. Its settings are tuned on each user's last training item, and its temperature comes from a rule that uses no labels. |
| 5 | Choose the final model fairly | `--save_last --valid_mode holdout` | Keeps the last epoch. The original code keeps the epoch that scores best on rows built from the test set. |
| 6 | Train on each history in its real order | `--recent --no_shuffle` | The original code trains on the oldest 50 items of each history only, in shuffled order. With this change every position of a history is a training sample, with the 50 items before it in their order, and the clean test prompts with each user's 50 most recent items. The order carries information: on ML1M, counting which item follows a user's latest item, using the training data alone, gives HR@20 0.272 against BSPM's 0.144. |

We also added a second test, `--eval_clean`, which always predicts each user's real last item. No model ever trains on that item. The paper's test predicts item 101 of long histories, and that item is part of the training data.

With default flags, the code behaves like the original.

## Results

HR@20 / NDCG@20 on the paper's test, with the paper's history length of 100. Higher is better. The TokenRec and baseline columns are the numbers the TokenRec paper reports (its Tables II and III). Ours use changes 1 to 6, are trained at history 50 (the code's default) and are the mean of 3 seeds.

| Dataset | Best of the paper's 16 baselines | TokenRec | Ours, with distillation | Ours, no distillation |
|---|---|---|---|---|
| LastFM | 0.0786 / 0.0319 (CoLLM) | 0.0936 / 0.0348 | **0.1755 / 0.0768** | 0.1737 / 0.0711 |
| ML1M (1) | 0.1499 / 0.0620 (CoLLM) | 0.1677 / 0.0697 | 0.3495 / 0.1509 | **0.4018 / 0.1811** |
| Beauty | 0.0606 / 0.0259 (CoLLM) | 0.0615 / 0.0276 | **0.0955** / 0.0428 | 0.0949 / **0.0430** |
| Clothing | 0.0227 / 0.0110 (2) | 0.0240 / 0.0112 | **0.0391 / 0.0170** | 0.0375 / 0.0155 |

1. One seed. Each ML1M run takes 1 to 1.5 days.
2. HR@20 from TIGER-G, NDCG@20 from LTGNN.

- **Both versions beat TokenRec and the best reported baseline** on every dataset and both metrics, by 41% to 192% over the best baseline.
- **Every seed of both versions is significantly ahead of the authors' released models** on both tests (our evaluation of their checkpoints).
- **Order-aware training (change 6) helps most on ML1M.** Without distillation, clean-test NDCG@20 rises from 0.0692 to 0.1618 (one seed each). It adds 9% on Beauty, 6% on LastFM and 1% on Clothing.
- **Distillation (change 4) helps where BSPM alone beats the student.** It raises clean-test NDCG@20 by 11.5% on LastFM (significant for 1 of 3 seeds) and 9% on Clothing (3 of 3). It has no effect on Beauty, and lowers NDCG@20 by 20% on ML1M, where BSPM is far weaker than the student.
- **Significance** comes from a paired bootstrap over test users with 2,000 resamples. The logs are in `experiments/results/`, and [p9_results.txt](experiments/results/p9_results.txt) has every seed and interval.

## Appendix: baselines we re-ran

The main table uses the paper's own numbers for TokenRec and its baselines. We also scored four models ourselves, with the same splits, users and tests as our runs:
- **The authors' released TokenRec models**, from the link in the original README.
- **LightGCN:** the LightGCN file shipped with TokenRec, scored with its 3-layer output.
- **BSPM:** tuned on each user's last training item. It is our distillation teacher, and it is not in the paper's tables.
- **SASRec:** trained by `experiments/sasrec.py` with RecBole's default settings, and selected on each user's last training item.

Paper's test, history 100, HR@20 / NDCG@20 (ours: mean of 3 seeds; ML1M: 1 seed):

| Dataset | Authors' TokenRec | LightGCN | BSPM | SASRec | Ours, with distillation | Ours, no distillation |
|---|---|---|---|---|---|---|
| LastFM | 0.1028 / 0.0409 | 0.1752 / 0.0758 | **0.1890 / 0.0896** | 0.1440 / 0.0729 | 0.1755 / 0.0768 | 0.1737 / 0.0711 |
| ML1M | 0.2013 / 0.0868 | 0.2079 / 0.0810 | 0.2000 / 0.0790 | **0.4627 / 0.2127** | 0.3495 / 0.1509 | 0.4018 / 0.1811 |
| Beauty | 0.0672 / 0.0292 | 0.0911 / 0.0390 | 0.0906 / 0.0430 | **0.1268 / 0.0647** | 0.0955 / 0.0428 | 0.0949 / 0.0430 |
| Clothing | 0.0241 / 0.0099 | **0.0539 / 0.0240** | 0.0509 / 0.0221 | 0.0467 / 0.0220 | 0.0391 / 0.0170 | 0.0375 / 0.0155 |

Clean test (each user's real last item), history 100:

| Dataset | Authors' TokenRec | LightGCN | BSPM | SASRec | Ours, with distillation | Ours, no distillation |
|---|---|---|---|---|---|---|
| LastFM | 0.0771 / 0.0318 | **0.1486** / 0.0651 | 0.1422 / **0.0682** | 0.1018 / 0.0461 | 0.1333 / 0.0600 | 0.1324 / 0.0538 |
| ML1M | 0.1210 / 0.0522 | 0.1571 / 0.0617 | 0.1392 / 0.0542 | **0.4161 / 0.1987** | 0.3005 / 0.1293 | 0.3517 / 0.1618 |
| Beauty | 0.0670 / 0.0292 | 0.0910 / 0.0389 | 0.0903 / 0.0429 | **0.1268 / 0.0646** | 0.0953 / 0.0427 | 0.0949 / 0.0430 |
| Clothing | 0.0241 / 0.0099 | **0.0539 / 0.0240** | 0.0509 / 0.0221 | 0.0467 / 0.0220 | 0.0391 / 0.0169 | 0.0375 / 0.0155 |

- **Our re-runs score far above the paper's numbers for the same models.** On the paper's test, our LightGCN and SASRec reach 1.6 to 3.6 times the HR@20 the paper reports for them. We have not found the cause.
- **The strongest re-run baseline beats our method on every dataset.** With distillation, on the clean test, ours is significantly behind SASRec on ML1M and Beauty, BSPM on LastFM (NDCG@20, 2 of 3 seeds), and all three on Clothing.
- **Where ours wins:** with distillation, on the clean test, it is significantly ahead of SASRec on LastFM (HR@20 for every seed, NDCG@20 for 2 of 3), LightGCN on Beauty, and LightGCN and BSPM on ML1M. It ties LightGCN on LastFM and BSPM on Beauty (NDCG@20).

## What we tried and did not keep

Each idea had a keep rule written down before any result. Both failed their rule and are reported here.

- **Per-user teacher trust** (`--kd_trust`, built by `make_trust.py`): weights each user's distillation term by how well BSPM ranks that user's last training item. The rule needed ML1M's clean-test NDCG@20 to stay at or above the run without distillation. It got 0.0596 against 0.0637 (history 50, one seed), so plain distillation stayed. The Beauty and LastFM runs are in `cmp_<dataset>_p6_cap*.log`.
- **A leak-free validation set** (`train_lgn.py`, `make_teacher.py <Dataset> bspm ho`, `--cf_model lgnho --holdout_last --no_user`): the LightGCN file shipped with TokenRec was trained on every training item, including each user's last one, which validation hides. LightGCN alone gets validation HR@10 0.815 on LastFM against 0.101 on the clean test. We retrained LightGCN without those items. The rule: on this validation, our model must not be significantly behind the best baseline on both LastFM and Beauty. LastFM passed (NDCG@20 0.0688 against BSPM's 0.0623); Beauty failed (0.0494 against SASRec's 0.0813), so we stopped. The logs are `cmp_<dataset>_p8_valid.log`.

## What's in this repository

| Folder | Contents |
|---|---|
| `code/` | TokenRec's code with our changes. Training and testing run from here. |
| `experiments/` | Our scripts (below), `jobs/` with the exact settings of every queued run, and `results/` with the comparison logs and the final summary. |
| `docs/report.md` | The report of the work up to 1 December 2026. |

The runs were made in stages, called phases. Job files, scripts and logs carry the phase number.

| Phase | What ran | Outcome |
|---|---|---|
| 1 to 5 | Changes 1 to 5 and their tests | [docs/report.md](docs/report.md) |
| 6 | Per-user teacher trust; LightGCN-vectors-only runs on Beauty and Clothing; ML1M seeds 2025 and 2026 of the earlier design | Trust not kept |
| 7 | Order-aware training (change 6) on ML1M, Beauty and LastFM; the SASRec baseline | Kept |
| 8 | The leak-free validation set, on LastFM and Beauty | Stopped |
| 9 | 3 seeds of the final method, with and without distillation, on LastFM, Beauty and Clothing | The results above |

Not included:
- **From the original repository:** the datasets and LightGCN files, that is, its `data/` and `src/` folders. Setup step 2 copies them.
- **T5-small (`src/t5-small/`):** downloaded in setup step 3.
- **Files our scripts build or training writes:** `src/lgnprop/`, `src/lgnho/`, `src/teacher/`, `experiments/results/sasrec_<Dataset>.pt`, and the trained models in `checkpoints/`.

The scripts in `experiments/`:

| Script | What it does |
|---|---|
| `make_cf_embeddings.py` | LightGCN's output vectors, from the authors' LightGCN file and the training graph, saved to `src/lgnprop/` |
| `tune_bspm.py` | tunes BSPM on each user's last training item, saved to `experiments/results/bspm_best_<Dataset>.json` |
| `make_teacher.py` | builds a teacher file (scores, per-user z-scores, temperature rule), saved to `src/teacher/`; with a third argument `ho`, from the graph without each user's last training item |
| `make_trust.py` | per-user teacher trust for `--kd_trust` (tried, not kept) |
| `sasrec.py` | the SASRec baseline on TokenRec's splits; saves per-user scores that `compare_runs.py` reads with `+sasrec` |
| `train_lgn.py` | LightGCN retrained without each user's last training item, saved to `src/lgnho/` (phase 8) |
| `compare_runs.py` | scores trained models on both tests with the same users, plus LightGCN and BSPM alone and optionally SASRec, with paired bootstrap |
| `summarize_p9.py` | the final summary: 3-seed means, per-seed intervals, and ours against the paper's numbers; its output is `results/p9_results.txt` |
| `cfscore.py` | the LightGCN and BSPM scorers used by the scripts above |
| `fusion_check.py` | checks whether a TokenRec model adds anything to LightGCN and BSPM, with fixed 1:1 score sums |
| `step1_cf_teacher.py`, `leak_check.py`, `check_codes.py`, `dataset_sizes.py` | the first analysis of the data and the original code |
| `authors_ckpt_check.py`, `authors_vq_codes.py`, `authors_eval_queue.sh`, `authors_compare_queue.sh` | checks and evaluation of the authors' released models |
| `p6_cmp.sh`, `p7_cmp.sh`, `p8_cmp.sh`, `p9_final_cmp.sh` | the comparisons of phases 6 to 9, which wrote the logs in `results/` |
| `launch_queue.sh`, `launch_queue_x.sh`, `queue_lastfm.sh`, `queue_phase2.sh`, `make_phase3_jobs.sh`, `make_phase4_jobs.sh`, `make_phase5_jobs.sh`, `make_phase6_jobs.sh`, `make_phase7_jobs.sh`, `make_phase9_jobs.sh`, `status.sh` | run queues for shared GPUs, the job-file generators, and a progress check |

Each line of a job file is a job name followed by the `main.py` arguments. The generators wrote every job file except `p7_d.txt` and the `p8_*.txt` files, which were written by hand.

## Setup

1. **Python environment:** Python 3.9 with the packages in `requirements.txt`. If pip installs a CPU-only PyTorch, first install the build for your CUDA version from pytorch.org.
   ```bash
   pip install -r requirements.txt
   ```

2. **Data and LightGCN files from the original repository:**
   ```bash
   git clone https://github.com/Quhaoh233/TokenRec.git ../TokenRec-original
   cp -r ../TokenRec-original/data ../TokenRec-original/src .
   ```

3. **T5-small:**
   ```bash
   python -c "from transformers import T5Model, AutoTokenizer; T5Model.from_pretrained('t5-small').save_pretrained('src/t5-small'); AutoTokenizer.from_pretrained('t5-small').save_pretrained('src/t5-small')"
   ```

4. **Our inputs, once per dataset** (shown for Beauty):
   ```bash
   python experiments/make_cf_embeddings.py Beauty
   python experiments/make_teacher.py Beauty bspm
   ```
   - The tuned BSPM settings for ML1M, Beauty and Clothing are included in `experiments/results/`. LastFM's is built into `cfscore.py`.
   - To retune, run `python experiments/tune_bspm.py Beauty`.
   - Teacher files are large; Clothing's is 1.8 GB.

5. **The SASRec baseline, if you want it in comparisons:**
   ```bash
   python experiments/sasrec.py Beauty
   ```

## Training and testing

Run from `code/`. Beauty and Clothing need `--n_token 512`. LastFM and ML1M use the default, 256.

Our final method, with distillation:
```bash
cd code
python -u main.py --dataset Beauty --n_token 512 \
  --cf_model lgnprop --loss softmax --tau 0.1 --mask_known \
  --kd_teacher ../src/teacher/bspm-Beauty.pt --kd_weight 1.0 \
  --fast --valid_mode holdout --valid_every 10 --save_last --eval_clean \
  --epochs 97 --batch 128 --recent --no_shuffle --run_name _kd_recent
```

- **Epochs:** LastFM 49, Beauty 97, Clothing 100, ML1M 26. Order-aware training makes more samples per epoch, so these epochs give the same number of training samples as 100 epochs without it.
- **Without distillation:** leave out the `--kd_teacher` line and use `--run_name _maskknown_recent`.
- **The earlier design (changes 1 to 5):** leave out `--recent --no_shuffle` and use `--epochs 100`, with run names `_kd_bspm` and `_maskknown`.
- **Every run we made:** `experiments/jobs/` has its exact arguments. The final runs are in `p9_q*.txt`, and the ML1M ones in `p7_a.txt` and `p7_c.txt`.

The original method, for comparison:
```bash
python -u main.py --dataset Beauty --n_token 512 \
  --fast --valid_mode holdout --valid_every 10 --save_last --eval_clean \
  --epochs 100 --batch 128 --run_name _baseline
```

Options:
- **Other seeds:** add `--seed 2025`.
- **The paper's history length:** add `--item_limit 100`. Our final runs train at 50, and `compare_runs.py` tests them at 100.
- **Shared GPU:** add `--grad_ckpt --gpu_mem_gib 6`, or `--gpu_mem_gib 10` with `--item_limit 100`. Results are the same, and training uses less memory.
- **Restarts:** add `--resume` to save a resume point after every epoch (about 770 MB) and continue from it when the run is restarted.

At the end the log prints `test_hit@20` (the paper's test) and `clean_test_hit@20` (the clean test). The model is saved in `checkpoints/backbone/<Dataset><run_name>/`.

## Comparing runs

From the repository root:
```bash
ITEM_LIMIT=100 python experiments/compare_runs.py Beauty _baseline:lgn _kd_bspm _kd_recent:lgnprop:recent +sasrec
```
- **Arguments:** each one is a run name, with optional tags after colons. `:lgn` marks runs that use the original LightGCN vectors, that is, the original method and the authors' models. `:lgnprop:recent` marks runs trained with `--recent`, so the clean test prompts them with the most recent items. `+sasrec` adds SASRec from `experiments/results/sasrec_<Dataset>.pt`.
- **History length:** `ITEM_LIMIT=100` tests at the paper's history length. Without it, the test uses 50.
- **Output:** it also scores LightGCN alone and BSPM alone, prints the paired bootstrap for every pair of models, and saves a JSON file in `experiments/results/`.

The final tables, on GPU 0:
```bash
bash experiments/p9_final_cmp.sh 100 0
bash experiments/p9_final_cmp.sh 50 0
cd experiments/results && python ../summarize_p9.py
```

**The authors' released models:**
1. Download them from the Google Drive link in the original README.
2. Put each dataset's backbone folder at `checkpoints/backbone/<Dataset>_authors/`.
3. Add `_authors:lgn:slow` to the compare command. That command must run in a second environment with `transformers==4.35.0 tokenizers==0.14.1 protobuf==3.20.3`, because the released files need that version. Our scripts call it through the `PY435` variable, for example `PY435=~/env435/bin/python`; without it they use `python`.

## Limitations

- **Design decisions used the clean test.** The validation set leaks (see above), so the keep rules for teacher trust and order-aware training were checked on the clean test at history 50. Each rule was written down before any result and applied once, with no second round of changes.
- **LastFM test set used during development:** we built the method on LastFM and looked at its test results along the way.
- **ML1M:** one seed for each order-aware run.
- **A shortcut in the paper's test:** for long histories its target, item 101, is also a training item. This applies to 13% of LastFM users and 48% of ML1M users. Order-aware training trains on every position, so part of its gain on that test may come from the shortcut. The clean test has no shortcut.
- **Item order:** order-aware training takes the item order in TokenRec's data files as the order of use. TokenRec's own training shuffles it.
- **No tuning:** the temperature (0.1) and the distillation weight (1.0) were not tuned, and the epochs were set by sample count.
- **Stronger re-run baselines:** see the [appendix](#appendix-baselines-we-re-ran).

## Credit and license

The original TokenRec code is © 2024 Haohao Qu and released under the MIT license; see `LICENSE`. If you use this code, please cite the original paper:

> H. Qu, W. Fan, Z. Zhao, Q. Li. TokenRec: Learning to Tokenize ID for LLM-based Generative Recommendations. IEEE Transactions on Knowledge and Data Engineering, 2025. arXiv:2406.10450.

Methods we build on or compare with:
- LightGCN: X. He, K. Deng, X. Wang, Y. Li, Y. Zhang, M. Wang. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. SIGIR 2020.
- BSPM: J. Choi, S. Hong, N. Park, S.-B. Cho. Blurring-Sharpening Process Models for Collaborative Filtering. SIGIR 2023.
- SASRec: W.-C. Kang, J. McAuley. Self-Attentive Sequential Recommendation. ICDM 2018.
- RecBole, whose SASRec defaults `sasrec.py` follows: W. X. Zhao et al. RecBole: Towards a Unified, Comprehensive and Efficient Framework for Recommendation Algorithms. CIKM 2021.

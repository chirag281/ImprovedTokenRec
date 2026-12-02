# TokenRec, improved

This repository is a modified version of **TokenRec** (Qu et al., *TokenRec: Learning to Tokenize ID for LLM-based Generative Recommendations*, IEEE TKDE 2025). The original code is at [Quhaoh233/TokenRec](https://github.com/Quhaoh233/TokenRec); this is not the authors' official repository.

It keeps TokenRec's language model, item tokens and prompts, and changes how the model is trained and evaluated.

On the paper's own test, the result beats the paper's reported numbers on all four datasets: LastFM, ML1M, Amazon Beauty and Amazon Clothing. It also beats the authors' released trained models on three of them, and ties on ML1M.

The full write-up is in [docs/report.md](docs/report.md). It covers the method, every result with significance tests, the analysis and the limitations.

## What we changed

| # | Change | Flags | Why |
|---|---|---|---|
| 1 | Use LightGCN's real output vectors | `--cf_model lgnprop` | The original code ranks items with LightGCN's layer-0 weights, which skip LightGCN's averaging over the user-item graph. Used on its own on LastFM, the real output finds the hidden item more than twice as often (clean HR@20 0.1486 against 0.0688). |
| 2 | Softmax loss over all items | `--loss softmax --tau 0.1` | The right item must score highest among all items, instead of beating one random item. |
| 3 | Don't count known items as wrong answers | `--mask_known` | Items in the user's training history are left out of the softmax, as they are at test time. |
| 4 | Knowledge distillation from BSPM | `--kd_teacher ../src/teacher/bspm-<Dataset>.pt --kd_weight 1.0` | Adds KL(teacher ‖ student) over the items the user hasn't used. BSPM (Choi et al., SIGIR 2023) is a physics-inspired graph recommender. Its settings are tuned on each user's last training item, and its temperature comes from a rule that uses no labels. |
| 5 | Choose the final model fairly | `--save_last --valid_mode holdout` | Keeps the last epoch. The original code keeps the epoch that scores best on rows built from the test set. |

We also added a second test, `--eval_clean`, which always predicts each user's real last item. No model ever trains on that item. The paper's test predicts item 101 of long histories, and that item is part of the training data.

With default flags, the code behaves like the original.

## Results

HR@20 / NDCG@20 on the paper's test, with the paper's history length of 100. Higher is better.

| Dataset | Paper's table | Authors' released model | Ours, no distillation | Ours, with distillation |
|---|---|---|---|---|
| LastFM (1) | 0.0936 / 0.0348 | 0.1028 / 0.0409 | 0.1606 / 0.0660 | **0.1679 / 0.0746** |
| ML1M (2) | 0.1677 / 0.0697 | 0.2013 / 0.0868 | **0.2045 / 0.0872** | 0.1997 / 0.0808 |
| Beauty (3) | 0.0615 / 0.0276 | 0.0672 / 0.0292 | 0.0896 / 0.0393 | **0.0923 / 0.0406** |
| Clothing (3) | 0.0240 / 0.0112 | 0.0241 / 0.0099 | 0.0373 / 0.0153 | **0.0388 / 0.0169** |

1. Trained at history 100, one seed.
2. Trained at history 50, one seed.
3. Trained at history 50, mean of 3 seeds.

- **Most of the gain comes from change 1.** On LastFM it alone raises clean-test HR@20 from 0.0716 to 0.1073.
- **Distillation helps on three datasets.** It raises clean-test NDCG@20 by 16.5% on LastFM, 10.5% on Clothing and 3.1% on Beauty, and lowers it by 9.1% on ML1M. It helps where the teacher alone is stronger than the student.
- **LightGCN alone is still a strong baseline.** With no language model, it ties our best model on LastFM and Beauty and beats it on Clothing.
- **Significance** comes from a paired bootstrap over test users with 2,000 resamples. The logs are in `experiments/results/`.

## What's in this repository

| Folder | Contents |
|---|---|
| `code/` | TokenRec's code with our changes. Training and testing run from here. |
| `experiments/` | Our scripts (below), `jobs/` with the settings of the queued runs, and `results/` with the comparison logs. |
| `docs/report.md` | The full report. |

Not included:
- **From the original repository:** the datasets and LightGCN files, that is, its `data/` and `src/` folders. Setup step 2 copies them.
- **T5-small (`src/t5-small/`):** downloaded in setup step 3.
- **Files our scripts build or training writes:** `src/lgnprop/`, `src/teacher/` and the trained models in `checkpoints/`.

The scripts in `experiments/`:

| Script | What it does |
|---|---|
| `make_cf_embeddings.py` | LightGCN's output vectors, from the authors' LightGCN file and the training graph, saved to `src/lgnprop/` |
| `tune_bspm.py` | tunes BSPM on each user's last training item, saved to `experiments/results/bspm_best_<Dataset>.json` |
| `make_teacher.py` | builds a teacher file (scores, per-user z-scores, temperature rule), saved to `src/teacher/` |
| `compare_runs.py` | scores trained models on both tests with the same users, plus LightGCN and BSPM alone, with paired bootstrap |
| `cfscore.py` | the LightGCN and BSPM scorers used by the scripts above |
| `step1_cf_teacher.py`, `leak_check.py`, `check_codes.py`, `dataset_sizes.py` | the first analysis of the data and the original code |
| `authors_ckpt_check.py`, `authors_vq_codes.py`, `authors_eval_queue.sh`, `authors_compare_queue.sh` | checks and evaluation of the authors' released models |
| `launch_queue.sh`, `launch_queue_x.sh`, `queue_lastfm.sh`, `queue_phase2.sh`, `make_phase3_jobs.sh`, `make_phase4_jobs.sh`, `make_phase5_jobs.sh`, `status.sh` | run queues for shared GPUs, the job-file generators, and a progress check |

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

## Training and testing

Run from `code/`. Beauty and Clothing need `--n_token 512`. LastFM and ML1M use the default, 256.

Our method with distillation:
```bash
cd code
python -u main.py --dataset Beauty --n_token 512 \
  --cf_model lgnprop --loss softmax --tau 0.1 --mask_known \
  --kd_teacher ../src/teacher/bspm-Beauty.pt --kd_weight 1.0 \
  --fast --valid_mode holdout --valid_every 10 --save_last --eval_clean \
  --epochs 100 --batch 128 --run_name _kd_bspm
```

Our method without distillation is the same command without the `--kd_teacher` and `--kd_weight` line, and with `--run_name _maskknown`.

The original method, for comparison:
```bash
python -u main.py --dataset Beauty --n_token 512 \
  --fast --valid_mode holdout --valid_every 10 --save_last --eval_clean \
  --epochs 100 --batch 128 --run_name _baseline
```

Options:
- **Other seeds:** add `--seed 2025`.
- **The paper's history length:** add `--item_limit 100`.
- **Shared GPU:** add `--grad_ckpt --gpu_mem_gib 6`, or `--gpu_mem_gib 10` with `--item_limit 100`. Results are the same, and training uses less memory.

At the end the log prints `test_hit@20` (the paper's test) and `clean_test_hit@20` (the clean test). The model is saved in `checkpoints/backbone/<Dataset><run_name>/`.

## Comparing runs

From the repository root:
```bash
ITEM_LIMIT=100 python experiments/compare_runs.py Beauty _baseline:lgn _maskknown _kd_bspm
```
- **Arguments:** each one is a run name. `:lgn` marks runs that use the original LightGCN vectors, that is, the original method and the authors' models.
- **History length:** `ITEM_LIMIT=100` tests at the paper's history length. Without it, the test uses 50.
- **Output:** it also scores LightGCN alone and BSPM alone, prints the paired bootstrap for every pair of models, and saves a JSON file in `experiments/results/`.

**The authors' released models:**
1. Download them from the Google Drive link in the original README.
2. Put each dataset's backbone folder at `checkpoints/backbone/<Dataset>_authors/`.
3. Add `_authors:lgn:slow` to the compare command. That command must run in a second environment with `transformers==4.35.0 tokenizers==0.14.1 protobuf==3.20.3`, because the released files need that version.

## Limitations

- **LastFM test set used during development:** we built the method on LastFM and looked at its test results along the way. Beauty, Clothing and ML1M ran the finished method once.
- **ML1M:** one seed per setup, and our ML1M runs trained at history 100 did not finish.
- **LastFM at history 100:** one seed per run.
- **No tuning:** the temperature (0.1), the distillation weight (1.0) and the 100 epochs were not tuned.

## Credit and license

The original TokenRec code is © 2024 Haohao Qu and released under the MIT license; see `LICENSE`. If you use this code, please cite the original paper:

> H. Qu, W. Fan, Z. Zhao, Q. Li. TokenRec: Learning to Tokenize ID for LLM-based Generative Recommendations. IEEE Transactions on Knowledge and Data Engineering, 2025. arXiv:2406.10450.

Methods we build on:
- LightGCN: X. He, K. Deng, X. Wang, Y. Li, Y. Zhang, M. Wang. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. SIGIR 2020.
- BSPM: J. Choi, S. Hong, N. Park, S.-B. Cho. Blurring-Sharpening Process Models for Collaborative Filtering. SIGIR 2023.

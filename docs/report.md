# TokenRec, improved

**What the paper does, what we changed, and what we found**

Prepared for Chirag, 1 December 2026.

> **Note, 17 December 2026:** this report covers the work up to 1 December, that is, changes 1 to 5. Order-aware training (change 6) and the final results came later; they are in the [README](../README.md).

**How to read this.** Section 1 is the short version. Sections 2 and 3 explain the background and the original method from zero. Section 4 explains each change we made, Section 7 has every result, and Section 8 explains why the results look the way they do. Problems we found in the paper and its code are collected separately in Section 10.

**Where the numbers come from.** Every number comes from the logs and result files on the GPU server (Section 11 lists them). "Significant" always means a paired bootstrap 95% interval that excludes zero (Section 2.5). An asterisk (*) marks a significant difference. Scores are written as HR@20 / NDCG@20 unless a table says otherwise.

**Status.** Every planned run has finished except the two ML1M runs trained at history 100. Both crashed (Section 7.9).

---

## Contents

1. Summary
2. Background: the task, the data and the scores
3. How the original TokenRec works
4. What we changed, and why
5. How our version works, end to end
6. How we ran the experiments
7. Results
8. Analysis: why the results look like this
9. Limitations and open questions
10. Side findings: problems in the paper and the released code
11. Reproducing the work
12. Glossary
- Appendix A: Full result tables
- Appendix B: BSPM settings, teacher temperatures and simple baselines

---

## 1. Summary

### 1.1 The short version

TokenRec (Qu et al., IEEE TKDE 2025) recommends items with a small language model. It gives every user and every item three special "code-words", writes a user's history as a sentence made of those code-words, and trains T5-small to output a vector of 64 numbers. The items whose LightGCN vectors are closest to that output are the recommendations.

We did three things.

1. **Checked the paper.** We ran the authors' released models through their own test code. They score at or above the paper's table, so the paper's results are real.
2. **Improved the method.** We made four changes to how TokenRec is trained, plus one to how the final model is chosen:
   - Change 1: use LightGCN's real output vectors. The released code uses LightGCN's layer-0 weights, which are only the input to LightGCN's graph averaging. This is a bug fix.
   - Change 2: train with a loss that compares the right item with every item, not with one random item.
   - Change 3: stop treating items a user already has as wrong answers during training.
   - Change 4: add knowledge distillation from BSPM, a physics-inspired recommender (your topic).
   - Change 5: keep the last training epoch instead of the epoch that scored best on the test set.
3. **Tested it carefully.** Every model was scored on the same test users with the same code. We used the authors' released models as the main baseline, added a stricter "clean" test, repeated most runs with 3 training seeds, and ran significance tests.

### 1.2 Headline numbers

The paper's test, with the paper's history length of 100. HR@20 / NDCG@20; higher is better.

| Dataset | Paper's table | Authors' released model | Ours, no distillation | Ours, with distillation | With distillation vs paper |
|---|---|---|---|---|---|
| LastFM (1) | 0.0936 / 0.0348 | 0.1028 / 0.0409 | 0.1606 / 0.0660 | **0.1679 / 0.0746** | +79% / +114% |
| ML1M (2) | 0.1677 / 0.0697 | 0.2013 / 0.0868 | **0.2045 / 0.0872** | 0.1997 / 0.0808 | +19% / +16% |
| Beauty (3) | 0.0615 / 0.0276 | 0.0672 / 0.0292 | 0.0896 / 0.0393 | **0.0923 / 0.0406** | +50% / +47% |
| Clothing (3) | 0.0240 / 0.0112 | 0.0241 / 0.0099 | 0.0373 / 0.0153 | **0.0388 / 0.0169** | +62% / +51% |

1. Trained at history 100, one seed. Before seeing any result, we decided these runs would be the main LastFM result. Trained at history 50, the means over 3 seeds are 0.1355 / 0.0577 without distillation and 0.1523 / 0.0674 with it.
2. Trained at history 50, one seed. The ML1M runs at history 100 crashed.
3. Trained at history 50, means over 3 seeds.

### 1.3 Main findings

1. **The paper reproduces.** The authors' released models match or beat every number in the paper's table, except Clothing's HR@10, NDCG@10 and NDCG@20 (Section 7.1).
2. **We beat the paper on all four datasets.** With distillation, HR@20 is 19% to 79% higher than the paper's table. Against the authors' released models, we are significantly ahead on LastFM, Beauty and Clothing, on every seed. On ML1M we tie the released model on the paper's test and are 32% ahead on the clean test (Sections 7.2 to 7.4).
3. **Most of the gain comes from Change 1.** On LastFM, fixing the vectors alone raises clean-test HR@20 from 0.0716 to 0.1073 (+50%) and NDCG@20 from 0.0284 to 0.0473 (+67%) (Section 7.5).
4. **Distillation adds a smaller gain on top.** It raises clean-test NDCG@20 by 16.5% on LastFM, 10.5% on Clothing and 3.1% on Beauty (means over 3 seeds). The gain is significant on 8 of these 9 seed pairs. On ML1M it lowers NDCG@20 by 9%. It helped on exactly the datasets where the teacher alone is better than our model without distillation (Sections 7.6 and 8.2).
5. **The choice of teacher doesn't matter on LastFM.** BSPM and LightGCN as teachers tie on all 3 seeds (Section 7.7).
6. **Training at history 100 helps only on the paper's test.** On LastFM it raises the paper's-test scores significantly but leaves the clean-test scores unchanged (Section 7.8).
7. **Plain LightGCN is still a strong rival.** With no language model at all, it ties our best model on LastFM and Beauty and beats it on Clothing. Our model beats LightGCN only on ML1M NDCG (Section 7.10).

### 1.4 Things to keep in mind

- We built the method step by step on LastFM, and some of those steps looked at LastFM's test results. LastFM's numbers may therefore be a little optimistic. Beauty, Clothing and ML1M each ran the finished method once, without changes, so they are the cleaner evidence.
- ML1M has one seed per setup, and its history-100 runs crashed.
- The LastFM history-100 runs have one seed each.
- The authors' released models are the epochs that scored best on the test set. Ours are always the last epoch. This tilts the comparison in the authors' favour.

---

## 2. Background: the task, the data and the scores

### 2.1 The task

A recommender looks at what a person used in the past and suggests what they will want next. In this project each person (a "user") has a list of items they interacted with: music on LastFM, movies on MovieLens, products on Amazon.

The last item of each list is hidden. The recommender sees the rest of the list and must rank the whole catalogue so that the hidden item comes out near the top.

TokenRec belongs to a family of methods that use a language model for this job. A language model is an AI model trained on text. Here it reads the user's history written as a sentence and produces a prediction.

### 2.2 The four datasets

| | LastFM | ML1M | Beauty | Clothing |
|---|---|---|---|---|
| What it is | music listening | movie ratings (MovieLens 1M) | Amazon products, Beauty category | Amazon products, Clothing category |
| Users | 1,090 | 6,040 | 22,363 | 39,387 |
| Items | 3,646 | 3,416 | 12,101 | 23,033 |
| Interactions | 52,551 | 999,611 | 198,502 | 278,677 |
| Items per user (median) | 19 | 96 | 6 | 6 |
| Items per user (largest) | 899 | 2,277 | 204 | 136 |
| Users with more than 101 items | 140 (12.8%) | 2,885 (47.8%) | 17 (0.08%) | 1 (under 0.01%) |

- An interaction is one (user, item) pair. The counts include each user's hidden last item.
- The file `train.txt` holds every user's list without its last item. The file `test.txt` holds the full list. Every model in this project learns only from `train.txt`.
- The last row matters for Section 2.4.

### 2.3 How results are scored: HR@K and NDCG@K

For each test user, a model scores every item, removes the items the user already has, sorts the rest and keeps the top K. Then:

```text
HR@K   = the share of users whose hidden item is in their top K
NDCG@K = the average over users of  1 / log2(rank + 1)  if the hidden item's rank is K or better, else 0
```

HR (hit rate) only asks whether the hidden item made the list. NDCG also rewards ranking it higher. With one hidden item per user, NDCG is a hit rate in which a hit near the top counts more:

| Rank of the hidden item | 1 | 2 | 3 | 5 | 10 | 20 | 21 or worse |
|---|---|---|---|---|---|---|---|
| Counts towards NDCG@20 as | 1.000 | 0.631 | 0.500 | 0.387 | 0.289 | 0.228 | 0 |

**Worked example.** Four users have their hidden items at ranks 1, 3, 15 and 40.
- HR@20 = 3 of 4 users = 0.75.
- NDCG@20 = (1 + 0.5 + 0.25 + 0) / 4 = 0.4375. Rank 15 counts 1 / log2(16) = 0.25.

Real scores are much smaller because catalogues have thousands of items. HR@20 = 0.10 means the hidden item lands in the top 20 for 10% of users.

### 2.4 Two versions of the test

The model only reads a limited number of past items, called the **history cap**. The paper used 100. The released code now defaults to 50.

**The paper's test** keeps each user's first 101 items. Item 101 is the target, and the first 100 are the prompt and are excluded from the ranking. For a user with 101 items or fewer, the target is their real last item. For a user with more, item 101 is the target, and that item is also in their training data.

**The clean test** (we added it, flag `--eval_clean`) always uses the user's real last item as the target and excludes every earlier item from the ranking. The prompt holds the same first 100 items as the paper's test, so the two tests differ only in which item is the target.

```text
A user with 150 items. Item 150 is the held-out test item.

               items 1-100           item 101          items 102-149      item 150
Paper's test   prompt, not ranked    TARGET            ignored            ignored
Clean test     prompt, not ranked    not ranked        not ranked         TARGET
Training data  yes                   yes               yes                never
```

The paper's test is easier for long histories, because its target is an item the model was trained on. The table in Section 2.2 shows how often that happens at history 100: 12.8% of LastFM users and 47.8% of ML1M users, but almost nobody on Beauty and Clothing. At history 50 it is even more common: about 24% of LastFM users and 69% of ML1M users. Section 8.3 shows what this does to the scores.

We report both tests. We compare with the paper only on the paper's test at history 100, because that is how the paper measured.

### 2.5 How we decide whether a difference is real

**Seeds.** A training run makes random choices: how the history is shuffled, how the new code-words start, which neurons dropout switches off. A seed fixes those choices. Repeating a run with other seeds shows how much the result moves by chance. Most of our setups ran with seeds 2024, 2025 and 2026.

**Paired bootstrap.** To compare model A with model B on one test set:
1. For each user, compute A's score minus B's score. For HR@20 this is +1, 0 or −1.
2. The average of these differences is the gain of A over B.
3. To see how much that average could move by chance, draw a new set of users of the same size from the real users, with replacement. Recompute the average. Repeat 2,000 times.
4. The middle 95% of the 2,000 averages is the interval, written like +0.0089 [+0.0011, +0.0166].
5. If the whole interval is above zero, A is significantly better (*). If it contains zero, we call it a tie.

The bootstrap covers luck in which users happen to be in the test set. It does not cover luck in training. That is why we also repeat training with different seeds and look at every seed separately.

---

## 3. How the original TokenRec works

### 3.1 The big picture

```mermaid
flowchart TB
    DATA[("Training interactions<br/>who used what")] --> LGN["① LightGCN<br/>64 numbers per user and per item"]
    LGN --> MQ["② MQ-Tokenizer<br/>3 code-words per user and per item"]
    MQ --> PROMPT["③ Prompt<br/>user and item code-words in a sentence"]
    PROMPT --> T5["④ T5-small + projection head<br/>reads the prompt, outputs 64 numbers"]
    T5 --> SIM["⑤ Cosine similarity with<br/>every item's LightGCN vector"]
    LGN --> SIM
    SIM --> TOP["⑥ Highest-scoring items<br/>are the recommendations"]
```

In words: LightGCN turns users and items into vectors (①). A tokenizer turns each vector into three code-words (②). A user's history becomes a sentence of code-words (③). The language model reads it and outputs a vector (④). That vector is compared with every item's vector (⑤), and the closest items are recommended (⑥). The sections below go through each step.

### 3.2 Step 1: LightGCN vectors

LightGCN (He et al., SIGIR 2020) is a well-known recommender. It treats the data as a graph: users and items are nodes, and each interaction is an edge between a user and an item.

- It learns 64 starting numbers for every user and every item. These are called the layer-0 weights.
- It then runs 3 rounds of averaging over the graph. In each round, a user's numbers become a weighted average of their items' numbers, and an item's numbers become a weighted average of its users' numbers. Each edge has weight 1 / √(the user's number of items × the item's number of users), so very active users and very popular items don't dominate.
- LightGCN's output for each user and item is the average of layers 0, 1, 2 and 3.
- It scores a user-item pair with the dot product of their outputs. A higher score means a better match.

```mermaid
flowchart LR
    classDef changed fill:#fef3c7,stroke:#d97706,color:#78350f
    L0["Layer 0<br/>learned starting numbers<br/>(the released code stops here)"] --> L1["Layer 1<br/>average over neighbours"]
    L1 --> L2["Layer 2<br/>average over neighbours"]
    L2 --> L3["Layer 3<br/>average over neighbours"]
    L0 --> OUT["LightGCN output<br/>mean of layers 0 to 3<br/>(what we use)"]:::changed
    L1 --> OUT
    L2 --> OUT
    L3 --> OUT
```

An analogy: layer 0 is what you know about your own taste. Layer 1 adds what the things you used say about you. Layer 2 adds what other people who used those things also like. Averaging the layers mixes all of it.

The authors trained LightGCN once and shipped the result as `src/lgn/lgn-<dataset>-64.pth.tar`. Like any LightGCN checkpoint, that file stores only the layer-0 numbers; the averaging is meant to be run when the vectors are used. TokenRec's released code loads the layer-0 numbers and uses them directly, skipping the averaging. Section 4.1 shows how much this costs.

### 3.3 Step 2: the MQ-Tokenizer turns vectors into code-words

A language model reads tokens, which are pieces of text. TokenRec needs tokens for users and items, so it builds them from the LightGCN vectors with its MQ-Tokenizer (masked vector-quantized tokenizer).

- A small neural network (the encoder) reads an item's 64 numbers.
- There are 3 codebooks. Each codebook is a list of learned reference vectors: 256 per codebook for LastFM and ML1M, 512 for Beauty and Clothing.
- From each codebook, the tokenizer picks the entry closest to the encoder's output. The three picks are the item's code-words, for example `<0-119><1-125><2-192>`.
- Users get their own tokenizer and code-words, written with letters: `<a-133><b-240><c-135>`.
- During tokenizer training, part of each input vector is hidden at random ("masked"). The paper says this makes the codes generalise better.

```mermaid
flowchart LR
    V["Item vector<br/>64 numbers"] --> ENC["Encoder<br/>(small neural network)"]
    ENC --> C0["Codebook 0<br/>nearest of 256 entries"]
    ENC --> C1["Codebook 1<br/>nearest of 256 entries"]
    ENC --> C2["Codebook 2<br/>nearest of 256 entries"]
    C0 --> W["Code-words<br/>⟨0-119⟩ ⟨1-125⟩ ⟨2-192⟩"]
    C1 --> W
    C2 --> W
```

Similar items get similar code-words, so what the language model learns about one item partly carries over to its neighbours. The code-words are added to T5's vocabulary as new tokens: 1,536 new tokens for LastFM and ML1M (3 codebooks × 256 entries × users and items) and 3,072 for Beauty and Clothing. T5's vocabulary grows from 32,100 tokens to 33,636 or 35,172.

The code-words of every user and item are stored in `train_codebook.txt` and `test_codebook.txt`. We used these shipped files unchanged in every run.

### 3.4 Step 3: a user's history becomes a prompt

Each item in the history is written as `item_` plus its code-words, and the user as `user_` plus theirs. A real test prompt from LastFM:

```text
Given the user_<a-133><b-240><c-135>'s previous interactions with the item_<0-119><1-125><2-192>
item_<0-28><1-138><2-80> item_<0-238><1-164><2-170> item_<0-109><1-81><2-138> item_<0-64><1-90><2-110>
item_<0-76><1-130><2-44> item_<0-252><1-200><2-109>, what are the user preferences?
```

- **Wordings.** Training picks one of 10 wordings at random for each question. The test always uses the one above. The 10 training wordings:
  1. Given the following purchase history for the {user}: {items}. Predict the user preferences.
  2. I find the purchase history list for the {user}: {items}. I wonder what the user will like. Can you help me decide?
  3. Considering the {user} has interacted with {items}. What are the user preferences?
  4. According to what items the {user} has purchased: {items}. Can you describe the user preferences?
  5. By analyzing the {user}'s purchase of {items}, what are the expected preferences of the user?
  6. Given the {user}'s previous interactions with the {items}, what are the user preferences?
  7. Taking into account the {user}'s engagement with the {items}, what are the user potential interests?
  8. In light of the {user}'s interactions with the {items}, what might the user be interested in?
  9. Considering the {user}'s past interactions with the {items}, what are the user likely preferences?
  10. With the {user}'s history of engagement with the {items}, what would the user be inclined to like?
- **Order.** During training the items in each history are shuffled, so TokenRec treats the history as a set, not a sequence. The test keeps the stored order.
- **History cap.** Only the first 50 or 100 items are used (Section 2.4).
- **Training questions.** Each user's training list is cut at every point, and each cut becomes one question:

```text
A user's training list:   A  B  C  D  E  F

Question 1:   A B       -> predict C
Question 2:   A B C     -> predict D
Question 3:   A B C D   -> predict E

F, the last training item, is never a target. The test item comes after F.
```

Cuts stop at the history cap. One pass over all questions is one epoch: 23,546 questions on LastFM at history 50 (33,000 at history 100), 255,804 on ML1M (428,927), 105,532 on Beauty (108,443) and 120,941 on Clothing (121,095).

### 3.5 Step 4: T5-small and the projection head

T5-small (Raffel et al., 2020) is a language model from Google with about 60 million parameters. It has an encoder with 6 layers, which reads the input, and a decoder with 6 layers, which normally writes the output text. Every token is represented by 512 numbers inside the model.

TokenRec uses it like this:
- The encoder reads the prompt, up to 512 tokens.
- The decoder is always fed the same fixed sentence: "The interaction history shows that the user preference could be", padded to 20 tokens. No text is generated. The decoder's 20 output positions, 512 numbers each, are what TokenRec uses.
- The **projection head** flattens those 20 × 512 = 10,240 numbers, passes them through a layer of 256 numbers (with ReLU and, during training, dropout 0.2) and then a layer of 64 numbers. The result is the model's **guess**: a vector in the same 64-number space as LightGCN's item vectors.

```mermaid
flowchart LR
    P["Prompt<br/>up to 512 tokens"] --> ENC["T5 encoder<br/>6 layers, 512 wide"]
    D["Fixed answer start<br/>20 tokens"] --> DEC["T5 decoder<br/>6 layers, 512 wide"]
    ENC --> DEC
    DEC --> H["20 × 512 numbers"]
    H --> F["Flatten<br/>10,240 numbers"]
    F --> L1["Linear layer to 256<br/>ReLU, dropout 0.2"]
    L1 --> L2["Linear layer to 64"]
    L2 --> G["Guess<br/>64 numbers"]
```

Training updates all of T5's weights, including the new code-word tokens, and the projection head. The LightGCN vectors and the code-words stay fixed.

### 3.6 Step 5: the training loss in the released code

The loss is the number training tries to push down. The released code uses PyTorch's `CosineEmbeddingLoss` with one randomly drawn item per question:

```text
For the true next item:     1 - cos(guess, true item's vector)          pulls the guess towards it
For one randomly drawn item: max(0, cos(guess, random item's vector))   pushes the guess away from it
The two terms are averaged over the batch.
```

Cosine similarity, cos, measures whether two vectors point the same way: 1 means the same direction, 0 unrelated, −1 opposite.

So the model only ever learns "be closer to the right item than to one random item". It never sees how the right item ranks against all the other items, which is what the test measures.

The optimiser is AdamW with learning rate 0.00005 and weight decay 0.01, for 100 epochs.

### 3.7 Step 6: making recommendations

At test time the model reads the user's prompt and outputs a guess. The guess is compared with every item's LightGCN vector by cosine similarity. The items in the prompt get their score set to 0, which drops them out of the top of the list. The remaining items are sorted, and the top 10, 20, 30 and 40 are scored with HR and NDCG.

### 3.8 Step 7: how the released code chooses the final model

- `main.py` builds the validation set from the test rows, with the same function as the test set.
- After every epoch, `train.py` scores HR@10 and NDCG@10 on that set and saves a checkpoint whenever their average improves.
- So the final model is the epoch that did best on the test set itself.

This is model selection on the test set. It makes the reported numbers look better than a truly unseen test would. The validation loop uses a random training wording and a shuffled history, so its numbers are close to, but not the same as, the test numbers.

### 3.9 The paper versus the released code

The code that produced the authors' released models is not the code in the repository today.

| Setting | Code behind the released models (Sep 2024 to Apr 2025) | Code today (since 9 May 2025) |
|---|---|---|
| History cap | 100. The interaction counts in the paper's Table I match a cap of 100. | 50 |
| Batch size | 48 | 128 |
| Prompt prefix | none | none. A three-part prefix (role-play, example, "think step by step") was added and removed on 9 May 2025. |
| Tokenizer design | one shared encoder with residual codebooks | parallel encoders, as the paper describes |
| Tokenizer commitment loss | on | commented out |
| Item vectors | LightGCN layer-0 weights | LightGCN layer-0 weights |
| Training loss | cosine loss, one random item | cosine loss, one random item |
| Model selection | best epoch on the test rows | best epoch on the test rows |

"Residual codebooks" means each codebook encodes what the previous one missed, instead of all three reading the encoder's output in parallel.

---

## 4. What we changed, and why

### 4.0 Overview

The numbers in the last column come from one LastFM run per row: seed 2024, trained at history 50, scored on the clean test with 50-item prompts. Each row adds one change to the row above. Section 7.5 has the full table with intervals.

| # | Change | Flag | Kind | LastFM clean HR@20 / NDCG@20 after the change |
|---|---|---|---|---|
| 0 | The original method, rerun by us | (defaults) | starting point | 0.0716 / 0.0284 |
| 1 | Use LightGCN's real output vectors | `--cf_model lgnprop` | bug fix | 0.1073 / 0.0473 (both significant) |
| 2 | Softmax loss over all items | `--loss softmax --tau 0.1` | training | 0.1055 / 0.0431 (a tie with row 1) |
| 3 | Don't count known items as wrong answers | `--mask_known` | training | 0.1138 / 0.0496 (NDCG significant) |
| 4 | Distillation from BSPM | `--kd_teacher ... --kd_weight 1.0` | training, your topic | 0.1239 / 0.0578 (NDCG significant) |
| 5 | Keep the last epoch; validate on held-out training items | `--save_last --valid_mode holdout` | fair model selection | used in every row above |

Every flag defaults to the original behaviour, so the same code runs both the original method and ours.

### 4.1 Change 1: use LightGCN's real output vectors (bug fix)

**What was wrong.** LightGCN's output is the average of its layers after 3 rounds of averaging over the graph (Section 3.2). The released code uses only layer 0, the starting numbers that LightGCN learned in order to be averaged. Both the training targets and the final ranking use these vectors, so everything downstream depends on them.

**How much it matters.** We scored each kind of vector as a recommender on its own, with no language model, on LastFM:

| LastFM vectors used on their own | Clean test, HR@20 / NDCG@20 | Paper's test (history 50), HR@20 / NDCG@20 |
|---|---|---|
| Layer-0 weights (what TokenRec used) | 0.0688 / 0.0265 | 0.1413 / 0.0595 |
| LightGCN's real output (what we use) | 0.1486 / 0.0651 | 0.2193 / 0.0888 |

The real output finds the hidden item more than twice as often. TokenRec was training its language model to aim at a much weaker target.

```mermaid
flowchart LR
    classDef changed fill:#fef3c7,stroke:#d97706,color:#78350f
    subgraph BEFORE["Released code"]
        direction TB
        A0["LightGCN file<br/>layer-0 weights"] --> A1["Item vectors for the training<br/>targets and for ranking"]
    end
    subgraph AFTER["Ours"]
        direction TB
        B0["LightGCN file<br/>layer-0 weights"] --> B1["3 rounds of averaging over the<br/>training graph, mean of layers 0 to 3"]:::changed
        B1 --> B2["Item vectors for the training<br/>targets and for ranking"]
    end
```

**How we compute it.** The script `make_cf_embeddings.py` reads the authors' LightGCN file, builds the user-item graph from `train.txt`, runs LightGCN's 3 rounds of averaging and saves the mean of layers 0 to 3 to `src/lgnprop/`. Nothing is retrained, and the graph never contains a test item.

**Effect.** On LastFM, this change alone adds +0.0358 HR@20 [+0.0193, +0.0523]* and +0.0189 NDCG@20 [+0.0107, +0.0278]* on the clean test.

**What we kept.** We kept the shipped code-words. We tried rebuilding the tokenizer from the new vectors, but it collapsed: only 9 distinct codes were used, and 793 after rescaling the vectors, so many items would have shared code-words.

### 4.2 Change 2: a softmax loss over all items

**Idea.** Train the model on the same question the test asks: out of the whole catalogue, which item comes next?

```text
score(item) = cos(guess, item's vector) / 0.1
p(item)     = exp(score(item)) / (sum of exp(score(j)) over every allowed item j)
Loss 1      = -log p(true next item)
```

- This is a softmax followed by cross-entropy, the standard loss for picking one answer out of many. Loss 1 is small when the true next item gets a high probability.
- **Allowed items** are all items except a masked set. Without Change 3, the masked set is the question's own prompt items, which are already known to be good. The true next item is always allowed.
- **The temperature 0.1** stretches cosine scores from the range −1 to 1 into −10 to 10, so the probabilities can be sharp. It is a common default and was not tuned.

```mermaid
flowchart LR
    subgraph OLD["Released code: cosine loss"]
        direction TB
        G1["Guess"] -->|"pull closer"| T1["True next item"]
        G1 -->|"push away"| N1["One random item"]
    end
    subgraph NEW["Ours: softmax over all items"]
        direction TB
        G2["Guess"] -->|"must score highest"| T2["True next item"]
        G2 -->|"must score lower"| N2["Every other allowed item"]
    end
```

**Effect.** On its own the new loss helps the original method a little: with the layer-0 vectors, NDCG@20 rises from 0.0284 to 0.0341, significant. On top of Change 1 it is a tie (0.1073 / 0.0473 to 0.1055 / 0.0431). We kept it because Changes 3 and 4 need a probability for every item.

### 4.3 Change 3: don't count known items as wrong answers

**What was wrong.** Training questions are cuts of the user's list (Section 3.4). In question "A B → C", the items D, E and F are later items of the same user, so they are real positives. Without masking, the softmax treats them as wrong answers and pushes the guess away from them.

**The change.** With `--mask_known`, the masked set is every item in the user's training list, except the target. This also matches the test, which never ranks items the user already has.

**Effect.** On LastFM, on top of Changes 1 and 2: NDCG@20 +0.0065 [+0.0012, +0.0121]*, HR@20 +0.0083 (a tie).

### 4.4 Change 4: knowledge distillation from BSPM (your topic)

#### 4.4.1 What knowledge distillation is

Knowledge distillation trains a "student" model to copy the full predictions of a "teacher" model, not just the correct answers.

- The answer key says: "the next item was X".
- A teacher says: "X is likely, Y and Z are plausible, the rest are unlikely".

The teacher's view carries far more information per question, especially about items that never appear as answers. Here the student is TokenRec and the teacher is BSPM. The teacher is used only during training, so testing costs nothing extra.

#### 4.4.2 What BSPM is

BSPM, the Blurring-Sharpening Process Model (Choi et al., SIGIR 2023), is a physics-inspired recommender. It treats a user's history like heat placed on an object and lets it spread.

- **The item graph.** Two items are linked by the users they share, normalised by how active those users and items are. Spreading over this graph moves heat from items the user used to items that the same kind of people used.
- **Blurring.** Start from the user's row (1 for items they used, 0 elsewhere) and spread it once along the item graph. Items close to the user's items warm up.
- **Sharpening.** Run the spreading backwards for a time T_s with an ODE solver (an equation solver that steps forward in time; we use Euler or RK4). This makes the user-specific signals stand out again.
- The result is one score for every item. BSPM has no trained weights, only a few settings.

```mermaid
flowchart LR
    classDef added fill:#dcfce7,stroke:#16a34a,color:#14532d
    R["User's training items<br/>1 = used, 0 = not used"] -->|"blur: spread once<br/>along the item graph"| B["Blurred scores<br/>similar items warm up"]:::added
    B -->|"sharpen: run the spreading<br/>backwards for time T_s"| S["Final scores<br/>one number for every item"]:::added
```

In our code (`cfscore.py`), blurring is one Euler step of the graph filter, and sharpening solves dy/dt = −P·y for time T_s, where P is the item graph filter. This follows BSPM's official code.

#### 4.4.3 Building the teacher file

```mermaid
flowchart LR
    classDef added fill:#dcfce7,stroke:#16a34a,color:#14532d
    T1[("train.txt only")] --> T2["Tune BSPM settings<br/>target: each user's<br/>last training item"]:::added
    T2 --> T3["Score every item<br/>for every user"]:::added
    T3 --> T4["Per user: z-score over<br/>items not yet used"]:::added
    T4 --> T5["Choose the temperature:<br/>top 50 items hold<br/>half the probability"]:::added
    T5 --> T6["Teacher file<br/>src/teacher/bspm-dataset.pt"]:::added
```

1. **Tune the settings** (`tune_bspm.py`). Each user's last training item is removed from the graph and used as the target. Settings are chosen by how well BSPM finds it. No test item is involved. LastFM's settings came from the first analysis, which tried 816 settings the same way. The grid was widened once, because Beauty and Clothing picked values at its edge.
2. **Score every item for every user** (`make_teacher.py`), using the full training graph.
3. **Z-score per user.** For each user, subtract the mean and divide by the spread of their scores over the items they haven't used. This puts all users on the same scale.
4. **Choose the temperature without labels.** The rule is fixed in advance: pick the temperature at which the teacher's top 50 items hold half of its probability, on average. No answers are looked at.

The tuned settings and the temperatures for each dataset are in Appendix B. The BSPM temperatures are 1.5 for LastFM, 1.0 for ML1M, 2.0 for Beauty and 1.5 for Clothing.

#### 4.4.4 The distillation loss

```text
Over the items the user has NOT used in training:
  teacher:  p_T(item) = softmax(teacher z-score / teacher temperature)
  student:  p_S(item) = softmax(cos(guess, item's vector) / 0.1)
  Loss 2 = KL(p_T || p_S) = sum over items of  p_T(item) x (log p_T(item) - log p_S(item))

Total loss = Loss 1 + 1.0 x Loss 2
```

- KL divergence measures how different two probability lists are. It is 0 when the student's list matches the teacher's.
- Loss 2 covers only items the user has not used, so it teaches the student how to rank the unknown part of the catalogue. Loss 1 still teaches the true next item.
- The teacher's scores are per user, computed from the user's whole training list. So every training question of a user gets the same teacher view of that user's overall taste.
- The weight 1.0 was not tuned.

#### 4.4.5 Why BSPM, and how the teacher was chosen

- **Physics-inspired.** It matches one of the topics you listed.
- **Strong on LastFM.** In our first analysis on LastFM, BSPM had the best clean-test NDCG@20 of the simple models we tried (Appendix B): BSPM 0.0682, GF-CF 0.0663, LightGCN 0.0651, LightGCN's layer-0 weights 0.0265, MF 0.0175.
- **Free at test time.** Only the student runs when recommending.

The first distillation run used LightGCN as the teacher. Before seeing BSPM's result, we fixed a rule: use BSPM if its LastFM clean NDCG@20 is at least the LightGCN teacher's. BSPM scored 0.0578 and LightGCN 0.0555, so BSPM was used for all other datasets. This rule looked at LastFM's test set, which is a weakness (Section 9). Later we trained matching LightGCN-teacher runs on 3 seeds, and the two teachers tie on every seed (Section 7.7), so the choice does not change any conclusion.

### 4.5 Change 5: choose the final model fairly

```mermaid
flowchart LR
    classDef changed fill:#fef3c7,stroke:#d97706,color:#78350f
    subgraph OLD["Released code"]
        direction TB
        O1["After every epoch, score on<br/>rows built from the test set"] --> O2["Save the best epoch so far"]
    end
    subgraph NEW["Ours"]
        direction TB
        N1["Every 10 epochs, score on each user's<br/>last training item, for monitoring only"]:::changed --> N2["Always keep epoch 100"]:::changed
    end
```

We always keep the last of 100 epochs (`--save_last`). We still score each user's last training item every 10 epochs (`--valid_mode holdout`), but only to watch progress.

We don't pick the epoch with that score, because it is not a fair test for models built from the graph. That item is part of the training graph, so LightGCN on its own gets HR@10 = 0.83 on it, against about 0.10 on real test items. A model that copies LightGCN would look excellent there for the wrong reason.

### 4.6 Engineering changes that don't change the method

The GPUs are shared with other people, so we made training cheaper without changing what is computed:
- `--fast`: bf16 arithmetic, prompts padded only to the longest in the batch (T5 ignores padding, so outputs are the same), no PyTorch anomaly detection (it made training about 27 times slower) and fixed seeds.
- `--grad_ckpt`: gradient checkpointing, which recomputes activations instead of storing them. Same results, less memory.
- `--gpu_mem_gib 6`: caps our share of a GPU at 6 GiB (10 GiB for the history-100 runs).

A few fixes were needed just to run the code: loading the tokenizer with `AutoTokenizer` (SentencePiece was missing), moving tensors to the right device in `vq.py`, using the device name `cuda:0`, and mapping checkpoints to the current device when loading.

With default flags, the first training batch gives exactly the same loss as the unmodified code (8.985733985900879), so the defaults still reproduce the original behaviour.

### 4.7 Ideas we tried or considered and dropped

| Idea | What happened |
|---|---|
| Rebuild the tokenizer from the new vectors | Collapsed onto 9 codes (793 after rescaling). Kept the shipped code-words. |
| LightGCN as the teacher | Ties BSPM on all 3 LastFM seeds. Kept as a check that the result doesn't depend on the teacher. |
| Mix the language model's scores with LightGCN's and BSPM's at test time | Used only as a diagnostic. It would make the final model partly a different model, so it is not part of the method. |
| Mamba (a sequence model) | TokenRec shuffles the history, so the order Mamba relies on is thrown away, and the history adds little. |
| A digital twin of each user | Needs a large language model to simulate users, is noisy, and risks leaking test answers. |
| Quantum computing | No realistic accuracy gain for a model of this kind today. |

---

## 5. How our version works, end to end

### 5.1 The architecture

Plain boxes are the paper's TokenRec, unchanged. Amber boxes are parts we changed, and green boxes are parts we added.

```mermaid
flowchart TB
    classDef changed fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef added fill:#dcfce7,stroke:#16a34a,color:#14532d

    subgraph OFF["① Prepared once, from the training data only"]
        DATA[("Training interactions<br/>who used what")]
        LGN["LightGCN<br/>paper's shipped model, frozen"]
        VEC["Item vectors after graph propagation<br/>64 numbers per item<br/>(released code used the starting weights)"]:::changed
        MQ["MQ-Tokenizer, paper's<br/>3 code-words per user and per item"]
        BSPM["BSPM teacher<br/>spreads each history over the item graph, then sharpens it<br/>settings tuned on each user's last training item"]:::added
        TS["Teacher scores<br/>every user × every item"]:::added
        DATA --> LGN
        LGN --> VEC
        LGN --> MQ
        DATA --> BSPM --> TS
    end

    subgraph MODEL["② Student: the paper's TokenRec model (T5-small and projection head are trained)"]
        HIST["User's past items"]
        PROMPT["Prompt written in code-words<br/>Given the user_⟨a-133⟩⟨b-240⟩⟨c-135⟩'s previous interactions<br/>with the item_⟨0-119⟩⟨1-125⟩⟨2-192⟩ item_⟨0-28⟩⟨1-138⟩⟨2-80⟩ …"]
        T5["T5-small encoder–decoder<br/>6 + 6 layers, 512 wide, + 1,536 or 3,072 code-words<br/>decoder is always fed: The interaction history shows that<br/>the user preference could be"]
        PROJ["Projection head<br/>20 × 512 → 256 → 64"]
        GUESS["Guessed vector<br/>64 numbers"]
        SIM["Cosine similarity<br/>with every item vector"]
        HIST --> PROMPT --> T5 --> PROJ --> GUESS --> SIM
    end

    MQ --> PROMPT
    VEC --> SIM

    subgraph TRAIN["③ Training"]
        PS["Student probabilities<br/>÷ 0.1, owned items struck off, softmax"]:::changed
        CE["Loss 1: cross-entropy<br/>the true next item should win"]:::changed
        PT["Teacher probabilities<br/>÷ temperature 1.0 to 2.0, owned items struck off, softmax"]:::added
        KL["Loss 2: KL divergence<br/>student should match teacher"]:::added
        TOTAL["Total loss = Loss 1 + 1.0 × Loss 2<br/>updates T5-small and the projection head"]:::added
        PS --> CE --> TOTAL
        PS --> KL
        PT --> KL --> TOTAL
    end

    subgraph TEST["④ Testing (teacher not used)"]
        TOP["Rank every item, owned items removed<br/>top 20 = recommendations"]
        MET["HR@20 and NDCG@20<br/>paper's test and our clean test"]
        TOP --> MET
    end

    SIM --> PS
    TS --> PT
    SIM --> TOP
```

### 5.2 One training step, in order

1. Take a batch of 128 training questions. Each question is a user, a cut of their history and the next item.
2. Write each question as a prompt: a random wording out of 10, the history shuffled, at most 50 items (100 in the history-100 runs).
3. T5-small and the projection head turn each prompt into a guess of 64 numbers.
4. Compare every guess with every item's LightGCN vector by cosine similarity, and divide by 0.1. This gives a score for every item, for every question.
5. Mask the user's known items, keep the target, apply the softmax and compute Loss 1.
6. Look up the teacher's scores for these users, mask the known items on both sides and compute Loss 2.
7. Add them, Loss 1 + 1.0 × Loss 2, and update T5 and the projection head with AdamW.

The actual loss code, slightly shortened (from `train.py`, function `softmax_loss`):

```python
logits = F.normalize(predicts, dim=-1) @ F.normalize(item_emb, dim=-1).t() / tau  # [batch, items]
mask = known.clone()                                    # every item in the user's training list
mask[torch.arange(len(target_id)), target_id] = False   # the target always stays allowed
loss = F.cross_entropy(logits.masked_fill(mask, float('-inf')), target_id)        # Loss 1
if teacher is not None and kd_weight > 0:
    log_t = F.log_softmax((teacher.float() / kd_tau).masked_fill(known, -1e4), dim=-1)
    log_s = F.log_softmax(logits.masked_fill(known, -1e4), dim=-1)
    loss = loss + kd_weight * (log_t.exp() * (log_t - log_s)).sum(-1).mean()       # Loss 2: KL(teacher || student)
```

### 5.3 One test step

1. Write the user's prompt with the fixed test wording, the history in stored order, capped at 100 items (or 50).
2. T5-small and the projection head produce the guess.
3. Compare the guess with every item's vector by cosine similarity.
4. Exclude the prompt items (paper's test) or every earlier item (clean test).
5. Take the top 20 and score HR@20 and NDCG@20. The teacher is not used.

### 5.4 What is trained and what is fixed

| Part | Trained? | Comes from |
|---|---|---|
| LightGCN item vectors | no, fixed | the authors' LightGCN file, averaged over the training graph by us |
| User and item code-words | no, fixed | the authors' shipped code-word files |
| BSPM teacher scores | no, fixed | the training graph; settings tuned on each user's last training item |
| T5-small, including the new code-word tokens | yes | starts from Google's pre-trained T5-small |
| Projection head | yes | starts from random numbers |

### 5.5 The code changes, file by file

We changed 6 files of the authors' code (254 lines added, 75 removed). Every new flag defaults to the original behaviour.

| File | What changed |
|---|---|
| `code/train.py` | the softmax loss with known-item masking and distillation; loading the teacher; holdout validation every N epochs; keeping the last epoch; gradient checkpointing; bf16 |
| `code/test.py` | scores the paper's test and the clean test in one pass; tokenizer loading options; loading checkpoints onto the current device |
| `code/dataset.py` | `HeldOutDataset`, used for the clean test and for holdout validation |
| `code/main.py` | wires up the new flags, builds the clean-test and holdout loaders, caps GPU memory, fixes seeds |
| `code/parse.py` | the new flags |
| `code/vq.py` | device fixes so the tokenizer code runs on a GPU |

New scripts live in `experiments/` (Section 11).

### 5.6 An example command

Our method with distillation, on Beauty, seed 2025, run from `TokenRec/code`:

```bash
python -u main.py --dataset Beauty --n_token 512 \
  --cf_model lgnprop --loss softmax --tau 0.1 --mask_known \
  --kd_teacher ../src/teacher/bspm-Beauty.pt --kd_weight 1.0 \
  --fast --valid_mode holdout --valid_every 10 --save_last --eval_clean \
  --epochs 100 --batch 128 --grad_ckpt --gpu_mem_gib 6 \
  --seed 2025 --run_name _kd_bspm_s2025
```

Our rerun of the original method uses the same command without the second and third lines, with `--run_name _baseline`. So the rerun also keeps the last epoch and uses bf16 and batch 128.

---

## 6. How we ran the experiments

### 6.1 Hardware and sharing rules

- The server has 5 NVIDIA A100 GPUs with 40 GB each, shared with other people's jobs.
- Our rules: at most one of our runs per GPU; start a run only when its GPU has at least 9 GB free (13 GB for the history-100 runs); cap our memory at 6 GiB (10 GiB at history 100). Our runs peaked at 2.5 to 3.8 GiB at history 50 and 8.7 GiB at history 100.
- A queue script (`launch_queue.sh`) starts each run when a suitable GPU is free and retries a failed run up to 3 times.
- On 12 November, 6 of our attempts on GPU 2 were killed from outside our code, each shortly before another user's job started there. Queues started after that use `launch_queue_x.sh`, which skips GPU 2.

### 6.2 Every kind of run

| Run name | What it is | Datasets | Seeds | Trained at history |
|---|---|---|---|---|
| `_authors` | the authors' released models, tested only | all 4 | (theirs) | 100 |
| `_baseline` | the original method, rerun by us | all 4 | 2024 | 50 |
| `_vectors_only` | original + Change 1 | LastFM | 2024 | 50 |
| `_loss_only` | original + Change 2 only | LastFM | 2024 | 50 |
| `_improved` | Changes 1 and 2 | LastFM | 2024 | 50 |
| `_maskknown` | Changes 1, 2 and 3: **ours without distillation** | all 4 | 2024, 2025, 2026 (ML1M: 2024) | 50 |
| `_kd_bspm` | Changes 1 to 4: **ours with distillation** | all 4 | 2024, 2025, 2026 (ML1M: 2024) | 50 |
| `_kd_lgn` | early version: Changes 1 and 2 with a LightGCN teacher, no masking | LastFM | 2024 | 50 |
| `_kd_lgnmk` | Changes 1 to 3 with a LightGCN teacher | LastFM | 2024, 2025, 2026 | 50 |
| `_maskknown_cap100`, `_kd_bspm_cap100` | ours, trained at the paper's history of 100 | LastFM (done), ML1M (crashed) | 2024 | 100 |

Every run we trained used Change 5: 100 epochs, the last one kept, with holdout monitoring every 10 epochs.

### 6.3 Settings shared by all our runs

| Setting | Value |
|---|---|
| Epochs | 100, the last one kept |
| Batch size | 128 |
| Optimiser | AdamW, learning rate 0.00005, weight decay 0.01 |
| Longest prompt | 512 tokens |
| Decoder input | 20 tokens |
| Code-words | 3 per user and per item; codebooks of 256 entries (LastFM, ML1M) or 512 (Beauty, Clothing) |
| Softmax temperature | 0.1 |
| Distillation weight | 1.0 |
| Teacher temperature | 1.0 to 2.0, set by the top-50 rule |
| Arithmetic | bf16 |
| Seeds | 2024, 2025, 2026 |

None of these values was tuned on test results. The softmax temperature and the distillation weight were not tuned at all.

### 6.4 How each number was produced

- One script, `compare_runs.py`, scores every model on exactly the same test users, rows and excluded items. That makes the paired bootstrap valid.
- It scores in bf16. For the authors' models, its numbers are within 0.002 of their own test code in full precision.
- The authors' models need transformers 4.35, the version their files were saved with, so we score them in a separate environment with that version.
- LightGCN alone and BSPM alone are scored by the same script with the same exclusions.
- Bootstrap: 2,000 resamples of the test users, seed 0, separately for each test.

### 6.5 Run times on the shared GPUs

| Dataset | One run at history 50 | One run at history 100 |
|---|---|---|
| LastFM | 3 to 6 hours | 12 to 15 hours |
| ML1M | 26 to 40 hours | 0.9 to 1.7 hours per epoch, so 4 to 7 days |
| Beauty | 8 to 16 hours | not run (history 100 adds 3% more training questions) |
| Clothing | 5 to 12 hours | not run (history 100 adds 0.1% more training questions) |

---

## 7. Results

### 7.1 Can the paper's results be reproduced?

We tested the authors' released models directly:
- We downloaded them from the Google Drive link in their GitHub README and loaded the weights only, without running any code from the files.
- We ran them through their own test code, with transformers 4.35.
- We checked the inputs are the ones they trained with. Their data files, code-word files and LightGCN files are byte-identical to their first commit (24 September 2024, the same day the model files were saved), and the prompts give the same tokens.
- The test used history 100, as in the paper.

The paper's test, history 100. HR@10 / HR@20 / NDCG@10 / NDCG@20:

| Dataset | Paper's table | Authors' released model | Our rerun of the original method |
|---|---|---|---|
| LastFM | 0.0532 / 0.0936 / 0.0247 / 0.0348 | 0.0624 / 0.1028 / 0.0306 / 0.0409 | 0.0495 / 0.0872 / 0.0241 / 0.0335 |
| ML1M | 0.1008 / 0.1677 / 0.0528 / 0.0697 | 0.1325 / 0.2013 / 0.0694 / 0.0868 | 0.0967 / 0.1472 / 0.0512 / 0.0639 |
| Beauty | 0.0407 / 0.0615 / 0.0222 / 0.0276 | 0.0429 / 0.0672 / 0.0231 / 0.0292 | 0.0314 / 0.0518 / 0.0162 / 0.0214 |
| Clothing | 0.0171 / 0.0240 / 0.0108 / 0.0112 | 0.0150 / 0.0241 / 0.0076 / 0.0099 | 0.0114 / 0.0197 / 0.0054 / 0.0075 |

What this shows:
- **The released models match or beat the paper's table**, except Clothing's HR@10 and NDCG. They are also the epochs that scored best on the test set; their numbers are close to the best epochs in the authors' own training logs. For example, LastFM's log peaks at HR@10 0.0633 in epoch 65, and the released model scores 0.0615.
- **Our rerun of the original method scores lower.** It differs from the authors' training in three ways: history 50 instead of 100, batch 128 instead of 48, and the last epoch instead of the best epoch on the test set. Section 8.4 looks at which of these matters.

### 7.2 Main result: our method against the paper

The paper's test, history 100, HR@20 / NDCG@20:

| Dataset | Paper's table | Ours, no distillation | vs paper | Ours, with distillation | vs paper |
|---|---|---|---|---|---|
| LastFM, trained at history 100 (1 seed) | 0.0936 / 0.0348 | 0.1606 / 0.0660 | +72% / +90% | 0.1679 / 0.0746 | +79% / +114% |
| LastFM, trained at history 50 (mean of 3 seeds) | 0.0936 / 0.0348 | 0.1355 / 0.0577 | +45% / +66% | 0.1523 / 0.0674 | +63% / +94% |
| ML1M (1 seed) | 0.1677 / 0.0697 | 0.2045 / 0.0872 | +22% / +25% | 0.1997 / 0.0808 | +19% / +16% |
| Beauty (mean of 3 seeds) | 0.0615 / 0.0276 | 0.0896 / 0.0393 | +46% / +42% | 0.0923 / 0.0406 | +50% / +47% |
| Clothing (mean of 3 seeds) | 0.0240 / 0.0112 | 0.0373 / 0.0153 | +55% / +37% | 0.0388 / 0.0169 | +62% / +51% |

The paper publishes only averages, so these gains can't be tested for significance against the table itself. Section 7.3 tests them against the released models, which score at or above the table.

In the charts below, "Ours" for LastFM is the history-100 run, and for the other datasets the runs trained at history 50 (3-seed means for Beauty and Clothing).

```text
HR@20, paper's test, history 100 (bars scaled per dataset)

LastFM    Paper's table       0.0936  ██████████████████████
          Authors' released   0.1028  ████████████████████████
          Our rerun           0.0872  █████████████████████
          Ours, no distil.    0.1606  ██████████████████████████████████████
          Ours, distillation  0.1679  ████████████████████████████████████████

ML1M      Paper's table       0.1677  █████████████████████████████████
          Authors' released   0.2013  ███████████████████████████████████████
          Our rerun           0.1472  █████████████████████████████
          Ours, no distil.    0.2045  ████████████████████████████████████████
          Ours, distillation  0.1997  ███████████████████████████████████████

Beauty    Paper's table       0.0615  ███████████████████████████
          Authors' released   0.0672  █████████████████████████████
          Our rerun           0.0518  ██████████████████████
          Ours, no distil.    0.0896  ███████████████████████████████████████
          Ours, distillation  0.0923  ████████████████████████████████████████

Clothing  Paper's table       0.0240  █████████████████████████
          Authors' released   0.0241  █████████████████████████
          Our rerun           0.0197  ████████████████████
          Ours, no distil.    0.0373  ██████████████████████████████████████
          Ours, distillation  0.0388  ████████████████████████████████████████
```

```text
NDCG@20, paper's test, history 100 (bars scaled per dataset)

LastFM    Paper's table       0.0348  ███████████████████
          Authors' released   0.0409  ██████████████████████
          Our rerun           0.0335  ██████████████████
          Ours, no distil.    0.0660  ███████████████████████████████████
          Ours, distillation  0.0746  ████████████████████████████████████████

ML1M      Paper's table       0.0697  ████████████████████████████████
          Authors' released   0.0868  ████████████████████████████████████████
          Our rerun           0.0639  █████████████████████████████
          Ours, no distil.    0.0872  ████████████████████████████████████████
          Ours, distillation  0.0808  █████████████████████████████████████

Beauty    Paper's table       0.0276  ███████████████████████████
          Authors' released   0.0292  █████████████████████████████
          Our rerun           0.0214  █████████████████████
          Ours, no distil.    0.0393  ███████████████████████████████████████
          Ours, distillation  0.0406  ████████████████████████████████████████

Clothing  Paper's table       0.0112  ███████████████████████████
          Authors' released   0.0099  ███████████████████████
          Our rerun           0.0075  ██████████████████
          Ours, no distil.    0.0153  ████████████████████████████████████
          Ours, distillation  0.0169  ████████████████████████████████████████
```

### 7.3 Against the authors' released models

Ours minus the authors' released model, paper's test, history 100. Intervals are 95% paired bootstrap intervals.

| Dataset | Our model | HR@20 difference | NDCG@20 difference |
|---|---|---|---|
| LastFM | distillation, trained at history 100 | +0.0651 [+0.0440, +0.0872]* | +0.0337 [+0.0233, +0.0446]* |
| LastFM | distillation, history 50, seed 2024 | +0.0440 [+0.0220, +0.0661]* | +0.0251 [+0.0141, +0.0354]* |
| LastFM | distillation, history 50, seed 2025 | +0.0541 [+0.0321, +0.0771]* | +0.0286 [+0.0177, +0.0396]* |
| LastFM | distillation, history 50, seed 2026 | +0.0505 [+0.0284, +0.0725]* | +0.0258 [+0.0145, +0.0366]* |
| ML1M | no distillation | +0.0031 [−0.0083, +0.0147] | +0.0004 [−0.0050, +0.0062] |
| ML1M | distillation | −0.0017 [−0.0141, +0.0109] | −0.0060 [−0.0117, +0.0001] |
| Beauty | distillation, seed 2024 | +0.0246 [+0.0209, +0.0283]* | +0.0111 [+0.0093, +0.0128]* |
| Beauty | distillation, seed 2025 | +0.0265 [+0.0224, +0.0301]* | +0.0119 [+0.0101, +0.0136]* |
| Beauty | distillation, seed 2026 | +0.0241 [+0.0203, +0.0277]* | +0.0111 [+0.0092, +0.0128]* |
| Clothing | distillation, seed 2024 | +0.0145 [+0.0126, +0.0165]* | +0.0068 [+0.0058, +0.0078]* |
| Clothing | distillation, seed 2025 | +0.0150 [+0.0130, +0.0170]* | +0.0071 [+0.0062, +0.0082]* |
| Clothing | distillation, seed 2026 | +0.0146 [+0.0126, +0.0165]* | +0.0071 [+0.0061, +0.0081]* |

On the clean test the ML1M picture changes:
- Without distillation: +0.0389 [+0.0295, +0.0479]* HR@20 and +0.0170 [+0.0127, +0.0213]* NDCG@20.
- With distillation: +0.0320 [+0.0222, +0.0416]* and +0.0108 [+0.0061, +0.0152]*.

On LastFM, the history-100 distillation run is also ahead on the clean test: +0.0550 [+0.0358, +0.0743]* and +0.0290 [+0.0193, +0.0388]*.

Remember that the released models were chosen on the test set and ours were not, so this comparison favours the released models.

### 7.4 The clean test

The real last item is the target and every earlier item is excluded (Section 2.4). Prompts hold up to 100 items. HR@20 / NDCG@20:

| Dataset | Authors' released | Our rerun of the original | Ours, no distillation | Ours, with distillation | LightGCN alone | BSPM alone |
|---|---|---|---|---|---|---|
| LastFM, history-100 runs | 0.0771 / 0.0318 | 0.0798 / 0.0304 | 0.1239 / 0.0503 | 0.1321 / 0.0608 | 0.1486 / 0.0651 | 0.1422 / 0.0682 |
| LastFM, history-50 runs (3-seed mean) | | | 0.1183 / 0.0509 | 0.1294 / 0.0593 | | |
| ML1M | 0.1210 / 0.0522 | 0.1187 / 0.0515 | 0.1599 / 0.0692 | 0.1530 / 0.0629 | 0.1571 / 0.0617 | 0.1392 / 0.0542 |
| Beauty (3-seed mean) | 0.0670 / 0.0292 | 0.0516 / 0.0213 | 0.0895 / 0.0393 | 0.0921 / 0.0405 | 0.0910 / 0.0389 | 0.0903 / 0.0429 |
| Clothing (3-seed mean) | 0.0241 / 0.0099 | 0.0197 / 0.0075 | 0.0373 / 0.0153 | 0.0388 / 0.0169 | 0.0539 / 0.0240 | 0.0509 / 0.0221 |

On Beauty and Clothing the clean test and the paper's test give almost the same numbers, because almost no user there has more than 101 items. On ML1M they differ a lot. For example, our model without distillation scores 0.2045 on the paper's test and 0.1599 on the clean test.

### 7.5 Where the gain comes from: the LastFM ablation

An ablation adds one change at a time to see what each contributes. LastFM, seed 2024, trained at history 50, clean test with 50-item prompts:

| Step | HR@20 | NDCG@20 | Compared with the row above: HR@20 / NDCG@20 |
|---|---|---|---|
| 0. Original method | 0.0716 | 0.0284 | |
| 1. + real LightGCN vectors | 0.1073 | 0.0473 | +0.0358 [+0.0193, +0.0523]* / +0.0189 [+0.0107, +0.0278]* |
| 2. + softmax loss | 0.1055 | 0.0431 | −0.0018 [−0.0174, +0.0129] / −0.0042 [−0.0112, +0.0029] |
| 3. + known items masked | 0.1138 | 0.0496 | +0.0083 [−0.0046, +0.0211] / +0.0065 [+0.0012, +0.0121]* |
| 4. + BSPM distillation | 0.1239 | 0.0578 | +0.0101 [−0.0055, +0.0257] / +0.0082 [+0.0002, +0.0159]* |
| Side run: original + softmax loss only | 0.0807 | 0.0341 | compared with row 0: +0.0092 [−0.0037, +0.0220] / +0.0057 [+0.0003, +0.0111]* |
| LightGCN alone | 0.1486 | 0.0651 | |
| BSPM alone | 0.1422 | 0.0682 | |

```text
LastFM, clean test, HR@20 (seed 2024, trained and tested at history 50)

Original method       0.0716  ███████████████████
Side: softmax only    0.0807  ██████████████████████
+ real vectors (1)    0.1073  █████████████████████████████
+ softmax loss (2)    0.1055  ████████████████████████████
+ known masked (3)    0.1138  ███████████████████████████████
+ distillation (4)    0.1239  █████████████████████████████████
LightGCN alone        0.1486  ████████████████████████████████████████
BSPM alone            0.1422  ██████████████████████████████████████

LastFM, clean test, NDCG@20 (same runs)

Original method       0.0284  █████████████████
Side: softmax only    0.0341  ████████████████████
+ real vectors (1)    0.0473  ████████████████████████████
+ softmax loss (2)    0.0431  █████████████████████████
+ known masked (3)    0.0496  █████████████████████████████
+ distillation (4)    0.0578  ██████████████████████████████████
LightGCN alone        0.0651  ██████████████████████████████████████
BSPM alone            0.0682  ████████████████████████████████████████
```

What this shows:
- **Change 1 is the big step.** It accounts for most of the distance between the original method and ours.
- **Changes 2 and 3 together end level with Change 1 alone.** Row 3 minus row 1 is a tie: −0.0064 [−0.0229, +0.0101] HR@20 and −0.0023 [−0.0092, +0.0047] NDCG@20, written as row 1 minus row 3. Their value is that they make distillation possible.
- **Distillation adds NDCG.** Against row 1, it adds +0.0105 [+0.0033, +0.0186]* NDCG@20 and +0.0165 [+0.0000, +0.0321] HR@20, which just touches zero.
- This step-by-step breakdown was run only on LastFM.

### 7.6 Distillation, seed by seed

Clean test, prompts of up to 100 items. Each row compares runs with the same seed, without and with BSPM distillation.

| Dataset | Seed | Without → with distillation, HR@20 / NDCG@20 | HR@20 change | NDCG@20 change | NDCG@20 change in % |
|---|---|---|---|---|---|
| LastFM | 2024 | 0.1147 / 0.0498 → 0.1266 / 0.0587 | +0.0119 [−0.0046, +0.0284] | +0.0089 [+0.0011, +0.0166]* | +17.9% |
| LastFM | 2025 | 0.1156 / 0.0525 → 0.1321 / 0.0606 | +0.0165 [+0.0009, +0.0312]* | +0.0081 [+0.0003, +0.0157]* | +15.4% |
| LastFM | 2026 | 0.1248 / 0.0503 → 0.1294 / 0.0586 | +0.0046 [−0.0119, +0.0211] | +0.0083 [+0.0010, +0.0154]* | +16.5% |
| LastFM, trained at history 100 | 2024 | 0.1239 / 0.0503 → 0.1321 / 0.0608 | +0.0083 [−0.0083, +0.0248] | +0.0105 [+0.0030, +0.0183]* | +20.9% |
| Beauty | 2024 | 0.0887 / 0.0388 → 0.0916 / 0.0402 | +0.0029 [+0.0001, +0.0057]* | +0.0015 [+0.0002, +0.0028]* | +3.6% |
| Beauty | 2025 | 0.0896 / 0.0393 → 0.0935 / 0.0411 | +0.0039 [+0.0011, +0.0067]* | +0.0018 [+0.0005, +0.0031]* | +4.6% |
| Beauty | 2026 | 0.0901 / 0.0397 → 0.0912 / 0.0402 | +0.0011 [−0.0016, +0.0035] | +0.0005 [−0.0008, +0.0017] | +1.3% |
| Clothing | 2024 | 0.0374 / 0.0153 → 0.0386 / 0.0167 | +0.0012 [−0.0004, +0.0029] | +0.0014 [+0.0006, +0.0022]* | +9.2% |
| Clothing | 2025 | 0.0368 / 0.0151 → 0.0391 / 0.0170 | +0.0022 [+0.0005, +0.0039]* | +0.0019 [+0.0011, +0.0027]* | +12.6% |
| Clothing | 2026 | 0.0376 / 0.0155 → 0.0387 / 0.0170 | +0.0011 [−0.0006, +0.0027] | +0.0015 [+0.0008, +0.0024]* | +9.7% |
| ML1M | 2024 | 0.1599 / 0.0692 → 0.1530 / 0.0629 | −0.0070 [−0.0147, +0.0013] | −0.0063 [−0.0101, −0.0025]* | −9.1% |

In summary:
- **NDCG@20** goes up on every LastFM, Beauty and Clothing run: significantly on all 4 LastFM runs, 2 of 3 Beauty seeds and all 3 Clothing seeds. On ML1M it goes down significantly.
- **HR@20** goes up on every LastFM, Beauty and Clothing run too, but significantly on only 4 of the 10.
- So distillation mainly improves how high the right item is ranked, more than whether it makes the top 20.

### 7.7 Which teacher: BSPM or LightGCN?

LastFM, both teachers with Changes 1 to 3, trained at history 50. Clean test, HR@20 / NDCG@20:

| Seed | BSPM teacher | LightGCN teacher | BSPM minus LightGCN, HR@20 / NDCG@20 |
|---|---|---|---|
| 2024 | 0.1266 / 0.0587 | 0.1294 / 0.0570 | −0.0028 [−0.0165, +0.0119] / +0.0017 [−0.0047, +0.0080] |
| 2025 | 0.1321 / 0.0606 | 0.1367 / 0.0621 | −0.0046 [−0.0193, +0.0092] / −0.0015 [−0.0082, +0.0054] |
| 2026 | 0.1294 / 0.0586 | 0.1284 / 0.0563 | +0.0009 [−0.0138, +0.0156] / +0.0023 [−0.0043, +0.0086] |
| Mean | 0.1294 / 0.0593 | 0.1315 / 0.0585 | |

On the paper's test the means are also level: 0.1523 / 0.0674 for BSPM and 0.1517 / 0.0668 for LightGCN. The LightGCN teacher's temperature is 0.5, set by the same top-50 rule.

So what matters is learning from a strong graph-based recommender, not which one. The earlier choice of BSPM, which looked at LastFM's test set, doesn't affect the conclusions.

### 7.8 Training at the paper's history of 100 (LastFM)

Seed 2024. HR@20 / NDCG@20:

| Model | Paper's test | Clean test |
|---|---|---|
| No distillation, trained at history 50 | 0.1303 / 0.0557 | 0.1147 / 0.0498 |
| No distillation, trained at history 100 | 0.1606 / 0.0660 | 0.1239 / 0.0503 |
| Distillation, trained at history 50 | 0.1468 / 0.0660 | 0.1266 / 0.0587 |
| Distillation, trained at history 100 | 0.1679 / 0.0746 | 0.1321 / 0.0608 |

History 100 minus history 50:

| | Paper's test, HR@20 / NDCG@20 | Clean test, HR@20 / NDCG@20 |
|---|---|---|
| No distillation | +0.0303 [+0.0110, +0.0495]* / +0.0102 [+0.0027, +0.0181]* | +0.0092 [−0.0073, +0.0257] / +0.0005 [−0.0058, +0.0066] |
| Distillation | +0.0211 [+0.0055, +0.0376]* / +0.0086 [+0.0025, +0.0153]* | +0.0055 [−0.0083, +0.0184] / +0.0021 [−0.0035, +0.0078] |

Training at history 100 helps significantly on the paper's test but not on the clean test. Section 8.3 explains why: most of the gain is on users whose paper's-test target is a training item.

### 7.9 ML1M

#### 7.9.1 The finished runs (trained at history 50)

HR@20 / NDCG@20, prompts of up to 100 items:

| Model | Paper's test | Clean test |
|---|---|---|
| Paper's table | 0.1677 / 0.0697 | (not published) |
| Authors' released | 0.2013 / 0.0868 | 0.1210 / 0.0522 |
| Our rerun of the original | 0.1472 / 0.0639 | 0.1187 / 0.0515 |
| Ours, no distillation | 0.2045 / 0.0872 | 0.1599 / 0.0692 |
| Ours, with distillation | 0.1997 / 0.0808 | 0.1530 / 0.0629 |
| LightGCN alone | 0.2079 / 0.0810 | 0.1571 / 0.0617 |
| BSPM alone | 0.2000 / 0.0790 | 0.1392 / 0.0542 |

- On the paper's test, our models tie the released model (Section 7.3).
- On the clean test, both of ours are 26% to 32% ahead on HR@20, and the gaps are significant.
- Distillation lowers NDCG@20 on both tests: −0.0064 [−0.0110, −0.0018]* on the paper's test and −0.0063 [−0.0101, −0.0025]* on the clean test.
- Our rerun of the original method is far below the released model on the paper's test, but level with it on the clean test: −0.0023 [−0.0103, +0.0058] HR@20. Section 8.4 explains this.

#### 7.9.2 The runs trained at history 100 crashed

Both ML1M runs at history 100, with and without distillation, used up their 3 attempts each:

| Run | Attempt | Ended | Epochs done (of 100) | Cause |
|---|---|---|---|---|
| With distillation | 1 | Tue 17 Nov, 22:36 | 53 | out of GPU memory: other jobs left 981 MiB free |
| With distillation | 2 | Thu 19 Nov, 22:49 | 30 | out of GPU memory: 677 MiB free |
| With distillation | 3 | Fri 20 Nov, 18:40 | 13 | killed from outside our code |
| Without distillation | 1 | Mon 16 Nov, 03:42 | 18 | out of GPU memory: 529 MiB free |
| Without distillation | 2 | Thu 19 Nov, 17:08 | 64 | out of GPU memory, probably a brief spike by another job |
| Without distillation | 3 | Fri 20 Nov, 18:41 | 19 | killed from outside our code |

- All four memory crashes happened at the same step: our run was using 7.7 GiB and asked for 1 GiB more, inside its 10 GiB cap. The GPU itself was full of other people's jobs.
- The two kills on 20 November also stopped our queues and our tmux sessions, with no error in the logs. The server did not reboot.
- In total 197 epochs, about 11 GPU-days, were lost, because the code saves the model only at the end.
- If restarted, the runs need a resume point saved after every epoch, more retries, and queues started outside tmux. This has not been decided yet.

### 7.10 Against simple baselines

Clean test, HR@20 / NDCG@20. "Ours" is our best run per dataset: the history-100 distillation run for LastFM, no distillation for ML1M, and distillation with seed 2024 for Beauty and Clothing.

| Dataset | Ours | LightGCN alone | BSPM alone | Ours minus LightGCN, HR@20 / NDCG@20 |
|---|---|---|---|---|
| LastFM | 0.1321 / 0.0608 | 0.1486 / 0.0651 | 0.1422 / 0.0682 | −0.0165 [−0.0358, +0.0037] / −0.0043 [−0.0121, +0.0042] |
| ML1M | 0.1599 / 0.0692 | 0.1571 / 0.0617 | 0.1392 / 0.0542 | +0.0028 [−0.0071, +0.0124] / +0.0075 [+0.0024, +0.0125]* |
| Beauty | 0.0916 / 0.0402 | 0.0910 / 0.0389 | 0.0903 / 0.0429 | +0.0006 [−0.0025, +0.0041] / +0.0013 [−0.0002, +0.0029] |
| Clothing | 0.0386 / 0.0167 | 0.0539 / 0.0240 | 0.0509 / 0.0221 | −0.0153 [−0.0174, −0.0131]* / −0.0073 [−0.0083, −0.0063]* |

- **LastFM:** a tie with LightGCN for the history-100 run. The history-50 distillation runs are significantly behind LightGCN on HR@20 for seeds 2024 and 2026.
- **ML1M:** our model without distillation is ahead of LightGCN on NDCG@20, and ahead of BSPM on both scores.
- **Beauty:** a tie with LightGCN on all three seeds, except seed 2025, which is significantly ahead on NDCG@20. BSPM alone is significantly better than our model on NDCG@20.
- **Clothing:** LightGCN and BSPM are both clearly better, on every seed.

Appendix B also lists MF and GF-CF, two more simple models we scored on LastFM.

---

## 8. Analysis: why the results look like this

### 8.1 Why fixing the vectors gives the biggest gain

TokenRec's language model is trained to point at items in LightGCN's vector space, and its recommendations are the items closest to where it points. So the quality of that space sets a ceiling on everything the language model can do.

- As a recommender on its own, the layer-0 space finds LastFM's hidden item less than half as often as LightGCN's real output: clean HR@20 0.0688 against 0.1486.
- Swapping in the real output, with no other change, raises TokenRec on LastFM from 0.0716 to 0.1073.
- On the other datasets, going from the original method to ours without distillation (Changes 1 to 3 together) gives, on the clean test: Beauty 0.0516 to 0.0895 HR@20 (+73%), Clothing 0.0197 to 0.0373 (+89%) and ML1M 0.1187 to 0.1599 (+35%). We did not run the step-by-step ablation on these datasets, so we can't split these gains between the three changes. On LastFM, Change 1 carried almost all of it.

### 8.2 Why distillation helps on three datasets and hurts on ML1M

Distillation pulls the student towards the teacher's ranking. That helps only if the teacher ranks better than the student does on its own.

| Dataset | BSPM alone, clean HR@20 / NDCG@20 | Ours without distillation, clean | Is the teacher ahead? | Distillation's effect on NDCG@20 |
|---|---|---|---|---|
| LastFM | 0.1422 / 0.0682 | 0.1183 / 0.0509 (3-seed mean) | yes, on both | +16.5% |
| Clothing | 0.0509 / 0.0221 | 0.0373 / 0.0153 (3-seed mean) | yes, on both | +10.5% |
| Beauty | 0.0903 / 0.0429 | 0.0895 / 0.0393 (3-seed mean) | on NDCG only, and only a little | +3.1% |
| ML1M | 0.1392 / 0.0542 | 0.1599 / 0.0692 | no, behind on both | −9.1% |

- On ML1M our student beats both BSPM and LightGCN on its own, so a graph-based teacher can only pull it down. We tested only BSPM as a teacher there.
- On Beauty the teacher is barely ahead, and the gain is small and not significant on every seed.
- A practical rule follows: compare the teacher with the student on a fair validation split before distilling, and skip distillation where the teacher is weaker. A fair split for this comparison would need each user's last training item removed from the graph and from the student's training (Section 4.5 explains why the current held-out item isn't fair). We have not built it.

### 8.3 Why the paper's test and the clean test disagree

On the paper's test, the target of every user with more than 101 items is their 101st item, which is a training item (Section 2.4).

- **These targets are easy.** The item is in LightGCN's graph, in the teacher's input, and in the model's training data.
- **How often it happens depends on the dataset.** At history 100 it affects 12.8% of LastFM users and 47.8% of ML1M users, but almost nobody on Beauty and Clothing. That is why Beauty and Clothing give the same numbers on both tests, while ML1M's differ a lot (0.2045 against 0.1599 for our model).
- **History 50 makes it worse.** It affects about 24% of LastFM users and 69% of ML1M users. ML1M's released model goes from 0.2013 to 0.2760 HR@20 when tested at history 50, and ours from 0.2045 to 0.3886. Our rerun of the original method on LastFM scores 0.1156 / 0.0443 at history 50, 23% and 27% above the paper's table, without any improvement at all. We first made this mistake ourselves (Section 10).
- **Training at history 100 helps mostly with these items.** It trains the model on targets up to the 100th item, right before the paper's-test target. That is why it helps on the paper's test (+0.0211 HR@20, significant) but not on the clean test (+0.0055, a tie).

The conclusion: compare with the paper only on its test at history 100, and treat the clean test as the real measure of predicting the next item.

### 8.4 Why our rerun of the original method scores below the released models

The authors trained at history 100 with batch 48 and kept the best epoch on the test set. Our rerun trained at history 50 with batch 128, kept the last epoch, and used today's code.

- **ML1M: the history explains the gap.** Tested at history 50, our rerun ties the released model on the paper's test (0.2778 against 0.2760, difference +0.0018 [−0.0080, +0.0118]). It also ties on the clean test. The released model learned items up to the 100th during training, and our rerun only up to the 50th, so only the released model gets the shortcut at history 100.
- **LastFM: a tie on the clean test** (0.0798 against 0.0771, difference +0.0028 [−0.0119, +0.0165]).
- **Beauty and Clothing: the released models are better on both tests.** On the clean test they are ahead by +0.0153 [+0.0127, +0.0181]* on Beauty and +0.0044 [+0.0030, +0.0058]* on Clothing. The history can't explain this, because almost no users there have long histories. So the smaller batch, the choice of the best epoch on the test set, or other code differences must. We did not test which.

### 8.5 Why the language model only ties LightGCN

- **LightGCN is the natural target.** TokenRec's guess is compared with LightGCN's item vectors. If the model predicted each user's own LightGCN vector exactly, it would reproduce LightGCN's ranking, apart from the small difference between cosine similarity and the dot product. To beat LightGCN, the model needs information LightGCN doesn't have.
- **Where extra information can come from.** The teacher adds BSPM's view of the user, and the model reads the user's history directly. ML1M shows it can work: our model beats LightGCN on NDCG@20 there.
- **Clothing is the hardest case.** It has the shortest histories (6 items for the median user) and the largest catalogue (23,033 items). A possible reason is that a 6-item prompt gives the language model too little to work with. We have not tested this.
- **What a reviewer will ask.** Why use a language model at all? The paper also claims that TokenRec can recommend to users it never saw in training, through their code-words. That may be its real advantage over LightGCN, but we did not test it.

### 8.6 How sure are we?

- **Test-set size sets the interval width.** For HR@20 differences the 95% interval is about ±0.02 wide on LastFM (1,090 test users), ±0.01 on ML1M (6,040), ±0.003 on Beauty (22,363) and ±0.002 on Clothing (39,387). A LastFM gain must be large to count as significant.
- **Seed-to-seed spread** of clean HR@20, without and with distillation:
  - LastFM: 0.1147 to 0.1248, and 0.1266 to 0.1321.
  - Beauty: 0.0887 to 0.0901, and 0.0912 to 0.0935.
  - Clothing: 0.0368 to 0.0376, and 0.0386 to 0.0391.
- **Solid:** beating the paper's table and the released models on LastFM, Beauty and Clothing; the size of Change 1; distillation's NDCG gain on LastFM and Clothing.
- **Less certain:** distillation on Beauty (small, significant on 2 of 3 seeds); everything on ML1M (one seed); the LastFM history-100 runs (one seed).

---

## 9. Limitations and open questions

1. **LastFM's test set was used during development.** We built the method step by step on LastFM and looked at its test results along the way, including the rule that picked BSPM as the teacher. Beauty, Clothing and ML1M ran the finished method once, without changes, so they are the cleaner evidence.
2. **ML1M is thin.** It has one seed per setup, distillation hurts there, and the history-100 runs crashed.
3. **The LastFM history-100 runs have one seed each.**
4. **Plain LightGCN ties or beats us on three datasets** (Section 7.10). This needs an answer before a paper submission.
5. **Nothing was tuned.** The softmax temperature (0.1), the distillation weight (1.0) and the 100 epochs were not tuned, for our method or for the rerun of the original. Tuning on a fair validation split might change the numbers in either direction.
6. **Not tested:**
   - the paper's claim about users never seen in training
   - larger language models
   - other teachers, such as GF-CF
   - a teacher on ML1M that is stronger than the student
   - the step-by-step ablation on datasets other than LastFM
7. **The paper's other baselines are not compared yet.** For example, its own LightGCN numbers might be much lower than ours, which would mean its baseline was weak.
8. **Our rerun of the original method uses our evaluation settings** (bf16, last epoch, batch 128). It is close to, but not exactly, the authors' setup.

---

## 10. Side findings: problems in the paper and the released code

These came up while auditing the paper and the repository. Change 1 fixes the first one; the rest are reported, not fixed.

1. **LightGCN's layer-0 weights are used as its output.** The released code loads the starting weights and skips LightGCN's graph averaging. As a recommender on its own, the layer-0 space scores clean HR@20 0.0688 on LastFM against 0.1486 for the real output.
2. **The final model is chosen on the test set.** `main.py` builds the validation set from the test rows, and `train.py` saves the best epoch on it.
3. **The released models are those best epochs.** The model files are dated 24 September 2024, the day of the first commit. Their scores are close to the best epochs in the authors' training logs:

   | Dataset | Best epoch in the authors' log | Log's HR@10 / NDCG@10 | Released model's HR@10 / NDCG@10 |
   |---|---|---|---|
   | LastFM | 65 | 0.0633 / 0.0323 | 0.0615 / 0.0304 |
   | ML1M | 16 (of 20) | 0.1310 / 0.0686 | 0.1323 / 0.0691 |
   | Beauty | 92 | 0.0436 / 0.0233 | 0.0429 / 0.0231 |
   | Clothing | 96 | 0.0152 / 0.0077 | 0.0149 / 0.0076 |

4. **The history cap in the code doesn't match the paper.** The paper's Table I interaction counts equal every history capped at 100, and the code that produced the released models used 100. The code was changed to 50 on 9 May 2025 (commit 7669f69). Anyone running today's code and comparing with the paper compares different settings.
5. **The paper's test target is often a training item** (Sections 2.4 and 8.3): for 12.8% of LastFM users and 47.8% of ML1M users at history 100.
6. **Table I swaps Clothing's user and item counts.** The data has 39,387 users and 23,033 items.
7. **The Clothing row of the results table is internally inconsistent.** Going from NDCG@10 to NDCG@20 adds the hits at ranks 11 to 20, and each such hit adds at least 1 / log2(21) = 0.228 to NDCG. So NDCG@20 − NDCG@10 must be at least 0.228 × (HR@20 − HR@10).
   - Clothing: HR@20 − HR@10 = 0.0240 − 0.0171 = 0.0069, so the NDCG gap must be at least 0.0016. The table shows 0.0112 − 0.0108 = 0.0004, which is impossible.
   - The other three rows pass this check. For LastFM, for example, the gap must be between 0.0092 and 0.0113, and the table shows 0.0101.
8. **The released model files need a specific library version.** The tokenizer loads only with transformers 4.35. Version 4.28 fails with "Non-consecutive added token '<extra_id_99>'". The Beauty and Clothing files were also saved on a second GPU, so loading them needs `map_location`.
9. **The released tokenizer files don't match today's tokenizer code.** They load only into the older design: one shared encoder with residual codebooks.
   - They reproduce the shipped code-words for LastFM (items 100%, users 99.2%) and ML1M (items 100%, users 98.4%).
   - They reproduce 0% of the code-words for Beauty and Clothing, and Clothing's user tokenizer is missing.
   - This doesn't affect any result here, because every model is trained and tested on the shipped code-word files.
10. **The first commit added the test rows to the training data.** Its `main.py` appended them, marked "# delete!", and the lines were removed 44 minutes later. This did not leak the test answers, because training never uses a row's last item as a target.
11. **The code changed on 9 May 2025.** A three-part prompt prefix was added and removed the same day, and the tokenizer's commitment loss was commented out. By the current version, the default batch size had also changed from 48 to 128.
12. **The test sets the prompt items' scores to 0 instead of removing them.** Items with negative similarity rank below them, but the top 20 have positive scores in practice, so this is harmless.
13. **The repository's only GitHub issue ("load checkpoint issue") has no reply.**

Our own mistakes, and how we caught them:
- **We first compared history-50 numbers with the paper.** That made our rerun of the original method look about 24% above the paper on LastFM. After reading the paper's Table I we retested everything at history 100.
- **The teacher rule looked at LastFM's test set.** We checked it later with matching LightGCN-teacher runs on 3 seeds; the teachers tie.
- **The held-out training item is unfair for graph models.** LightGCN alone scores HR@10 = 0.83 on it, so we never use it to choose a model.

---

## 11. Reproducing the work

### 11.1 Where everything is on the GPU server

```text
~/tokenrec_project/
  activate.sh               sets $P, the Python environment and the caches; run it first
  env/                      Python 3.9, PyTorch 2.5.1 (CUDA 12.4), transformers 4.28.0
  env435/                   the same, but with transformers 4.35.0, for the authors' released models
  TokenRec/                 the authors' repository with our changes
    code/                   training and test code: main.py, train.py, test.py, dataset.py, parse.py, vq.py
    data/<dataset>/         train.txt, test.txt and the code-word files
    src/lgn/                the authors' LightGCN files (layer-0 weights)
    src/lgnprop/            LightGCN's real output, made by make_cf_embeddings.py
    src/teacher/            teacher files, made by make_teacher.py
    checkpoints/backbone/   trained models, one folder per dataset and run name
  authors_ckpt/             the authors' released models, linked as checkpoints/backbone/<dataset>_authors
  experiments/              our scripts and job files
    results/                comparison logs and JSON files
  logs/                     one log per training run, plus one per queue
```

### 11.2 The steps, for one dataset

```bash
source ~/tokenrec_project/activate.sh

# 1. LightGCN's real output vectors -> TokenRec/src/lgnprop/
cd $P/experiments
python make_cf_embeddings.py Beauty

# 2. BSPM settings, tuned on each user's last training item -> results/bspm_best_Beauty.json
python tune_bspm.py Beauty

# 3. The teacher file -> TokenRec/src/teacher/bspm-Beauty.pt
python make_teacher.py Beauty bspm

# 4. Train and test (the command from Section 5.6, with the seed and run name you want)
cd $P/TokenRec/code
CUDA_VISIBLE_DEVICES=0 python -u main.py --dataset Beauty --n_token 512 \
  --cf_model lgnprop --loss softmax --tau 0.1 --mask_known \
  --kd_teacher ../src/teacher/bspm-Beauty.pt --kd_weight 1.0 \
  --fast --valid_mode holdout --valid_every 10 --save_last --eval_clean \
  --epochs 100 --batch 128 --grad_ckpt --gpu_mem_gib 6 --seed 2024 --run_name _kd_bspm

# 5. Compare runs on both tests, with paired bootstrap, at the paper's history of 100
cd $P/experiments
CUDA_VISIBLE_DEVICES=0 ITEM_LIMIT=100 $P/env435/bin/python compare_runs.py Beauty \
  _authors:lgn:slow _baseline:lgn _maskknown _kd_bspm
```

Notes on `compare_runs.py`:
- Each argument is a run name. `:lgn` marks runs that use the layer-0 vectors (the original method and the authors' models). `:slow` loads the authors' tokenizer the way their own test code does.
- Without `ITEM_LIMIT=100` it tests at history 50.
- It needs `env435` whenever `_authors` is included.
- It also scores LightGCN alone and BSPM alone, and prints the bootstrap for every pair of models.

For LastFM, step 2 is replaced by the first analysis (`step1_LastFM`), whose BSPM setting is built into `cfscore.py`. For ML1M and LastFM, use `--n_token 256` instead of 512.

### 11.3 Our scripts

| Script (in `experiments/`) | What it does |
|---|---|
| `make_cf_embeddings.py` | LightGCN's real output from the shipped weights and the training graph |
| `cfscore.py` | LightGCN and BSPM scorers shared by the other scripts |
| `tune_bspm.py` | tunes BSPM on each user's last training item |
| `make_teacher.py` | the teacher file: scores, per-user z-scores and the temperature rule |
| `compare_runs.py` | scores models on both tests and runs the paired bootstrap |
| `authors_ckpt_check.py`, `authors_vq_codes.py` | checks of the authors' released files |
| `fusion_check.py` | the score-mixing diagnostic from Section 4.7 |
| `launch_queue.sh`, `launch_queue_x.sh` | run queues; the second one can skip chosen GPUs |
| `make_phase3_jobs.sh`, `make_phase4_jobs.sh`, `make_phase5_jobs.sh` | write the job files, with a check that the template reproduces an earlier run's settings |

### 11.4 The result files behind this document

| File (in `experiments/results/`) | Used in |
|---|---|
| `authors_checkpoints.md` | Section 7.1 |
| `cmp_lastfm_ablation.log` | Section 7.5 |
| `cmp_lastfm_teachers_cap100.log`, `cmp_lastfm_teachers_cap50.log` | Sections 7.3, 7.6, 7.7 |
| `cmp_lastfm_p5_cap100.log`, `cmp_lastfm_p5_cap50.log` | Sections 7.2, 7.8, 7.10 |
| `cmp_ml1m_final_cap100.log`, `cmp_ml1m_final_cap50.log` | Sections 7.2, 7.3, 7.9 |
| `cmp_beauty_3seeds_cap100.log`, `cmp_beauty_3seeds_cap50.log` | Sections 7.2, 7.3, 7.6, 7.10 |
| `cmp_clothing_3seeds_cap100.log`, `cmp_clothing_3seeds_cap50.log` | Sections 7.2, 7.3, 7.6, 7.10 |
| `step1_LastFM.log` | Sections 4.1 and 4.4.5, Appendix B |
| `bspm_best_<dataset>.json`, `teacher_*_LastFM.log` | Appendix B |

Each `.log` file has a matching `.json` file with the same numbers.

---

## 12. Glossary

| Term | Meaning |
|---|---|
| Ablation | A set of runs that adds or removes one change at a time, to measure what each change contributes. |
| AdamW | The optimiser: the rule that updates the model's weights after each batch. |
| Batch | The group of training questions processed together in one update (128 here). |
| bf16 | A shorter number format that makes GPU arithmetic faster and lighter, with a small loss of precision. |
| BSPM | Blurring-Sharpening Process Model: a physics-inspired recommender that spreads a user's history over the item graph and then sharpens it. Our teacher. |
| Catalogue | All items a dataset has. |
| Checkpoint | A saved copy of a trained model. |
| Clean test | Our test: the target is the user's real last item, and every earlier item is excluded from the ranking. |
| Code-word | A special token standing for part of a user or an item, such as `<0-119>`. Every user and item has 3. |
| Codebook | A list of learned reference vectors; each code-word is one entry of one codebook. |
| Cosine similarity | How closely two vectors point the same way: 1 for the same direction, 0 unrelated, −1 opposite. |
| Cross-entropy | The loss for picking one right answer out of many: −log of the probability given to the right answer. |
| Dot product | A way to score two vectors: multiply them number by number and add up. LightGCN scores with it. |
| Dropout | Switching off random parts of a network during training, so it doesn't rely on any one part. |
| Encoder, decoder | The two halves of T5. The encoder reads the input; the decoder normally writes the output. |
| Epoch | One pass over all training questions. |
| GF-CF | Graph-filter collaborative filtering, another simple graph-based recommender (Appendix B). |
| Gradient checkpointing | Recomputing some values during training instead of storing them, to save GPU memory. |
| History | The items a user interacted with before the one being predicted. |
| History cap | The most history items the model reads: 100 in the paper, 50 by default in today's code. |
| Holdout validation | Scoring each user's last training item during training, to monitor progress. We don't use it to choose the model. |
| HR@K | Hit rate: the share of users whose hidden item is in their top K. |
| Interaction | One (user, item) pair: a listen, a rating or a purchase. |
| KL divergence | A measure of how different two probability lists are; 0 when they match. |
| Knowledge distillation | Training a student model to copy a teacher model's full predictions. |
| Layer-0 weights | The starting numbers that LightGCN learns; its output comes only after averaging them over the graph. |
| LightGCN | A graph-based recommender that averages user and item vectors over the user-item graph. |
| Loss | The number training tries to push down; it measures how wrong the model is. |
| MF | Matrix factorisation, a classic recommender that gives users and items vectors and scores them by dot product. |
| Model selection | Choosing which saved epoch becomes the final model. |
| MQ-Tokenizer | TokenRec's masked vector-quantized tokenizer, which turns a vector into 3 code-words. |
| NDCG@K | A hit rate in which a hit at rank r counts 1 / log2(r + 1). |
| ODE solver | A method that steps an equation forward in time, such as Euler (simple steps) or RK4 (more accurate steps). |
| Paired bootstrap | Resampling the test users many times to see whether a difference between two models is more than chance. |
| Paper's test | The test in the released code: keep the first 101 items and predict item 101. |
| Projection head | The small network that turns T5's output into a 64-number guess. |
| Prompt | The text the language model reads. |
| Seed | The number that fixes a run's random choices. |
| Significant (*) | The 95% bootstrap interval of a difference excludes 0. |
| Softmax | Turns a list of scores into probabilities that add up to 1. |
| Student, teacher | In distillation, the model being trained and the model it learns from. |
| T5-small | A Google language model with about 60 million parameters, used as TokenRec's language model. |
| Temperature | A number the scores are divided by before the softmax. Smaller values make the top choices stand out more. |
| Token | A unit of text a language model reads. |
| Vector (embedding) | A list of numbers describing a user or an item. |
| z-score | A score minus the average, divided by the spread, so scores from different users are comparable. |

---

## Appendix A: Full result tables

Scores are HR@10 / HR@20 / NDCG@10 / NDCG@20. A dash means the number wasn't printed in our logs.

### A.1 LastFM, tested at history 100

| Model | Paper's test | Clean test |
|---|---|---|
| Authors' released | 0.0624 / 0.1028 / 0.0306 / 0.0409 | 0.0495 / 0.0771 / 0.0248 / 0.0318 |
| Original method, rerun (`_baseline`) | 0.0495 / 0.0872 / 0.0241 / 0.0335 | 0.0431 / 0.0798 / 0.0212 / 0.0304 |
| Ours, no distillation, seed 2024 | 0.0780 / 0.1303 / 0.0426 / 0.0557 | 0.0697 / 0.1147 / 0.0384 / 0.0498 |
| Ours, no distillation, seed 2025 | 0.0872 / 0.1330 / 0.0478 / 0.0592 | 0.0725 / 0.1156 / 0.0417 / 0.0525 |
| Ours, no distillation, seed 2026 | 0.0862 / 0.1431 / 0.0439 / 0.0581 | 0.0734 / 0.1248 / 0.0374 / 0.0503 |
| Ours, BSPM teacher, seed 2024 | 0.0853 / 0.1468 / 0.0505 / 0.0660 | 0.0780 / 0.1266 / 0.0465 / 0.0587 |
| Ours, BSPM teacher, seed 2025 | 0.0972 / 0.1569 / 0.0546 / 0.0695 | 0.0844 / 0.1321 / 0.0487 / 0.0606 |
| Ours, BSPM teacher, seed 2026 | 0.0945 / 0.1532 / 0.0520 / 0.0666 | 0.0780 / 0.1294 / 0.0457 / 0.0586 |
| Ours, LightGCN teacher, seed 2024 | 0.0936 / 0.1468 / 0.0501 / 0.0635 | 0.0844 / 0.1294 / 0.0456 / 0.0570 |
| Ours, LightGCN teacher, seed 2025 | 0.1046 / 0.1596 / 0.0561 / 0.0698 | 0.0890 / 0.1367 / 0.0503 / 0.0621 |
| Ours, LightGCN teacher, seed 2026 | 0.1037 / 0.1486 / 0.0556 / 0.0670 | 0.0853 / 0.1284 / 0.0454 / 0.0563 |
| Early LightGCN-teacher run, no masking (`_kd_lgn`) | 0.0963 / 0.1468 / 0.0513 / 0.0639 | 0.0844 / 0.1275 / 0.0461 / 0.0569 |
| Ours, no distillation, trained at history 100 | 0.0963 / 0.1606 / 0.0499 / 0.0660 | 0.0697 / 0.1239 / 0.0369 / 0.0503 |
| Ours, BSPM teacher, trained at history 100 | 0.1156 / 0.1679 / 0.0613 / 0.0746 | 0.0890 / 0.1321 / 0.0500 / 0.0608 |
| LightGCN alone | 0.1193 / 0.1752 / 0.0618 / 0.0758 | 0.1009 / 0.1486 / 0.0532 / 0.0651 |
| BSPM alone | 0.1284 / 0.1890 / 0.0744 / 0.0896 | 0.0963 / 0.1422 / 0.0567 / 0.0682 |

### A.2 LastFM, tested at history 50

| Model | Paper's test | Clean test |
|---|---|---|
| Authors' released | 0.0982 / 0.1385 / 0.0478 / 0.0580 | 0.0486 / 0.0771 / 0.0247 / 0.0319 |
| Original method, rerun | 0.0651 / 0.1156 / 0.0314 / 0.0443 | 0.0413 / 0.0716 / 0.0207 / 0.0284 |
| + real vectors only (`_vectors_only`) | – | – / 0.1073 / – / 0.0473 |
| Original + softmax loss only (`_loss_only`) | – | – / 0.0807 / – / 0.0341 |
| Changes 1 and 2 (`_improved`) | – | – / 0.1055 / – / 0.0431 |
| Ours, no distillation, seed 2024 | 0.1018 / 0.1642 / 0.0542 / 0.0698 | 0.0697 / 0.1138 / 0.0386 / 0.0496 |
| Ours, BSPM teacher, seed 2024 | 0.1083 / 0.1752 / 0.0619 / 0.0787 | 0.0752 / 0.1239 / 0.0456 / 0.0578 |
| Early LightGCN-teacher run, no masking | – | – / 0.1229 / – / 0.0555 |
| Ours, no distillation, trained at history 100 | 0.1266 / 0.2073 / 0.0639 / 0.0841 | 0.0716 / 0.1257 / 0.0376 / 0.0510 |
| Ours, BSPM teacher, trained at history 100 | 0.1385 / 0.1991 / 0.0748 / 0.0900 | 0.0872 / 0.1312 / 0.0493 / 0.0604 |
| LightGCN alone | 0.1468 / 0.2193 / 0.0707 / 0.0888 | 0.1009 / 0.1486 / 0.0532 / 0.0651 |
| BSPM alone | 0.1569 / 0.2312 / 0.0888 / 0.1073 | 0.0963 / 0.1422 / 0.0567 / 0.0682 |

3-seed means at history 50, HR@20 / NDCG@20:

| Model | Paper's test | Clean test |
|---|---|---|
| Ours, no distillation | 0.1648 / 0.0706 | 0.1183 / 0.0510 |
| Ours, BSPM teacher | 0.1768 / 0.0789 | 0.1278 / 0.0586 |
| Ours, LightGCN teacher | 0.1783 / 0.0749 | 0.1315 / 0.0584 |

### A.3 ML1M

Tested at history 100:

| Model | Paper's test | Clean test |
|---|---|---|
| Authors' released | 0.1325 / 0.2013 / 0.0694 / 0.0868 | 0.0785 / 0.1210 / 0.0414 / 0.0522 |
| Original method, rerun | 0.0967 / 0.1472 / 0.0512 / 0.0639 | 0.0780 / 0.1187 / 0.0412 / 0.0515 |
| Ours, no distillation | 0.1344 / 0.2045 / 0.0695 / 0.0872 | 0.1079 / 0.1599 / 0.0561 / 0.0692 |
| Ours, BSPM teacher | 0.1263 / 0.1997 / 0.0624 / 0.0808 | 0.0993 / 0.1530 / 0.0495 / 0.0629 |
| LightGCN alone | 0.1209 / 0.2079 / 0.0592 / 0.0810 | 0.0925 / 0.1571 / 0.0456 / 0.0617 |
| BSPM alone | 0.1179 / 0.2000 / 0.0585 / 0.0790 | 0.0803 / 0.1392 / 0.0395 / 0.0542 |

Tested at history 50:

| Model | Paper's test | Clean test |
|---|---|---|
| Authors' released | 0.1791 / 0.2760 / 0.0935 / 0.1179 | 0.0661 / 0.1002 / 0.0349 / 0.0435 |
| Original method, rerun | 0.1863 / 0.2778 / 0.0997 / 0.1228 | 0.0702 / 0.1076 / 0.0371 / 0.0465 |
| Ours, no distillation | 0.2581 / 0.3886 / 0.1353 / 0.1682 | 0.0965 / 0.1525 / 0.0496 / 0.0637 |
| Ours, BSPM teacher | 0.2339 / 0.3627 / 0.1175 / 0.1498 | 0.0942 / 0.1464 / 0.0462 / 0.0593 |
| LightGCN alone | 0.1598 / 0.2677 / 0.0776 / 0.1046 | 0.0925 / 0.1571 / 0.0456 / 0.0617 |
| BSPM alone | 0.1765 / 0.2901 / 0.0880 / 0.1165 | 0.0803 / 0.1392 / 0.0395 / 0.0542 |

### A.4 Beauty, tested at history 100

| Model | Paper's test | Clean test |
|---|---|---|
| Authors' released | 0.0429 / 0.0672 / 0.0231 / 0.0292 | 0.0427 / 0.0670 / 0.0231 / 0.0292 |
| Original method, rerun | 0.0314 / 0.0518 / 0.0162 / 0.0214 | 0.0313 / 0.0516 / 0.0162 / 0.0213 |
| Ours, no distillation, seed 2024 | 0.0589 / 0.0888 / 0.0313 / 0.0388 | 0.0588 / 0.0887 / 0.0313 / 0.0388 |
| Ours, no distillation, seed 2025 | 0.0603 / 0.0896 / 0.0320 / 0.0394 | 0.0602 / 0.0896 / 0.0319 / 0.0393 |
| Ours, no distillation, seed 2026 | – / 0.0903 / – / 0.0398 | – / 0.0901 / – / 0.0397 |
| Ours, BSPM teacher, seed 2024 | 0.0624 / 0.0918 / 0.0330 / 0.0404 | 0.0623 / 0.0916 / 0.0329 / 0.0402 |
| Ours, BSPM teacher, seed 2025 | 0.0634 / 0.0937 / 0.0336 / 0.0412 | 0.0633 / 0.0935 / 0.0335 / 0.0411 |
| Ours, BSPM teacher, seed 2026 | – / 0.0913 / – / 0.0403 | – / 0.0912 / – / 0.0402 |
| LightGCN alone | 0.0600 / 0.0911 / 0.0312 / 0.0390 | 0.0599 / 0.0910 / 0.0312 / 0.0389 |
| BSPM alone | 0.0631 / 0.0906 / 0.0361 / 0.0430 | 0.0629 / 0.0903 / 0.0360 / 0.0429 |

### A.5 Clothing, tested at history 100

The paper's test and the clean test give the same numbers on Clothing (only one user has more than 101 items).

| Model | Both tests |
|---|---|
| Authors' released | 0.0150 / 0.0241 / 0.0076 / 0.0099 |
| Original method, rerun | 0.0114 / 0.0197 / 0.0054 / 0.0075 |
| Ours, no distillation, seed 2024 | 0.0239 / 0.0374 / 0.0119 / 0.0153 |
| Ours, no distillation, seed 2025 | – / 0.0368 / – / 0.0151 |
| Ours, no distillation, seed 2026 | – / 0.0376 / – / 0.0155 |
| Ours, BSPM teacher, seed 2024 | 0.0249 / 0.0386 / 0.0132 / 0.0167 |
| Ours, BSPM teacher, seed 2025 | – / 0.0391 / – / 0.0170 |
| Ours, BSPM teacher, seed 2026 | – / 0.0387 / – / 0.0170 |
| LightGCN alone | 0.0373 / 0.0539 / 0.0198 / 0.0240 |
| BSPM alone | 0.0333 / 0.0509 / 0.0177 / 0.0221 |

---

## Appendix B: BSPM settings, teacher temperatures and simple baselines

### B.1 BSPM settings, tuned on each user's last training item

| Dataset | ODE solver | Sharpening steps | Sharpening time T_s | Blurring |
|---|---|---|---|---|
| LastFM | RK4 | 1 | 1.0 | one Euler step |
| ML1M | Euler | 1 | 1.0 | one Euler step |
| Beauty | RK4 | 1 | 3.0 | one Euler step |
| Clothing | RK4 | 1 | 5.0 | one Euler step |

None of the settings uses BSPM's extra low-pass filter term.

### B.2 Teacher temperatures, set by the top-50 rule

| Dataset | BSPM teacher | LightGCN teacher |
|---|---|---|
| LastFM | 1.5 | 0.5 |
| ML1M | 1.0 | 0.5 |
| Beauty | 2.0 | 0.6 |
| Clothing | 1.5 | 0.5 |

For each teacher, the rule tries a range of temperatures and keeps the one at which the top 50 items hold closest to half of the probability, on average over users. It never looks at any answer.

### B.3 Simple baselines on LastFM (the first analysis)

Each model is used on its own, with no language model. Tested at history 50. HR@10 / HR@20 / NDCG@10 / NDCG@20:

| Model | Paper's test | Clean test |
|---|---|---|
| MF, the authors' shipped file | 0.0624 / 0.1156 / 0.0274 / 0.0408 | 0.0248 / 0.0495 / 0.0113 / 0.0175 |
| LightGCN layer-0 weights (TokenRec's input) | 0.0890 / 0.1413 / 0.0466 / 0.0595 | 0.0385 / 0.0688 / 0.0191 / 0.0265 |
| LightGCN, real output | 0.1468 / 0.2193 / 0.0707 / 0.0888 | 0.1009 / 0.1486 / 0.0532 / 0.0651 |
| GF-CF, tuned on the held-out training item | 0.1450 / 0.2294 / 0.0827 / 0.1038 | 0.0872 / 0.1431 / 0.0522 / 0.0663 |
| BSPM, tuned on the held-out training item | 0.1569 / 0.2312 / 0.0888 / 0.1073 | 0.0963 / 0.1422 / 0.0567 / 0.0682 |

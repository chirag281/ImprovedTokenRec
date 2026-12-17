import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Go TokenRec")
    
    # ----------------- t5 ----------------
    parser.add_argument('--item_limit', type=int, default=50,
                        help="the maximum number of item list")
    parser.add_argument('--k', type=int, default=10,
                        help="the number of top k setting")
    parser.add_argument('--kernel', type=int, default=32,
                        help="the kernel size of average pooling")
    parser.add_argument('--lr', type=float,default=5e-5,
                        help="the learning rate")
    parser.add_argument('--decay', type=float, default=1e-2,
                        help="the weight decay for optimizer")
    parser.add_argument('--dropout', type=int, default=0,
                        help="using the dropout or not")
    parser.add_argument('--batch', type=int, default=128,
                        help="the batch size of training and test")
    parser.add_argument('--valid_batch', type=int, default=24,
                        help="the batch size of valid set")
    parser.add_argument('--no_data_augment', action='store_true', default=False,
                        help="whether apply the data augmentation process or not")
    parser.add_argument('--no_shuffle', action='store_true', default=False,
                        help="if shuffle the item list of each sample or not. Default=False.")
    parser.add_argument('--train_from_checkpoint', action='store_true', default=False,
                        help="if training from the checkpoint: True or False (default).")
    parser.add_argument('--source_length', type=int, default=512,
                        help="the maximum length of input tokens") 
    parser.add_argument('--similarity', type=str, default='cos',
                        help="the similarity metric. available: [cos, MSE]")
    parser.add_argument('--target_length', type=int, default=20,
                        help="the maximum length of output tokens")
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--no_train', action='store_true', default=False)
    parser.add_argument('--is_unseen', action='store_true', default=False)   
    parser.add_argument('--decoder_prepend', type=str, default="The interaction history shows that the user preference could be")

    # ---------------- vq -----------------------
    parser.add_argument('--n_token', type=int, default=256,
                        help="the token number of each codebook")
    parser.add_argument('--n_book', type=int, default=3,
                        help="the number of codebooks")
    parser.add_argument('--vq', action='store_true', default=False,
                        help="if run vq: True or False (default).")
    parser.add_argument('--train_vq', action='store_true', default=False,
                        help="if training the VQ checkpoint: True or False (default).")
    parser.add_argument('--vq_model', type=str, default='MQ',
                        help="available indexing model: [RQ, MQ]")
        
    # --------------- general --------------------
    parser.add_argument('--cuda', type=int, default=0,
                        help="the used cuda")
    parser.add_argument('--seed', type=int, default=2024, help='random seed')
    parser.add_argument('--dataset', type=str, default='LastFM',
                        help="available datasets: [Beauty, LastFM, ML1M, Clothing]")

    # --------------- experiments (the defaults keep the original behaviour) --------------------
    parser.add_argument('--cf_model', type=str, default='lgn',
                        help="CF embeddings in ../src/<cf_model>/<cf_model>-<dataset>-64.pth.tar: lgn (shipped layer-0 weights) or lgnprop (propagated)")
    parser.add_argument('--cb_tag', type=str, default='',
                        help="codebook file suffix: train_codebook<cb_tag>.txt and test_codebook<cb_tag>.txt")
    parser.add_argument('--run_name', type=str, default='',
                        help="suffix for the checkpoint and results folders")
    parser.add_argument('--loss', type=str, default='cosine',
                        help="cosine (paper: 1 random negative) or softmax (over all items)")
    parser.add_argument('--tau', type=float, default=0.1,
                        help="temperature of the softmax loss")
    parser.add_argument('--fast', action='store_true', default=False,
                        help="no anomaly detection, pad prompts to the longest in the batch, bf16 autocast, seeded")
    parser.add_argument('--valid_mode', type=str, default='test',
                        help="test (paper: validate on the test split) or holdout (each user's last train item)")
    parser.add_argument('--valid_every', type=int, default=10,
                        help="validate every N epochs")
    parser.add_argument('--eval_clean', action='store_true', default=False,
                        help="also test with each user's true last item as the target and all earlier items masked")
    parser.add_argument('--max_batches', type=int, default=0,
                        help="debug: stop each epoch after N batches (0 = all)")
    parser.add_argument('--mask_known', action='store_true', default=False,
                        help="softmax loss: leave every item of the user's training history out, not only the prompt items")
    parser.add_argument('--kd_teacher', type=str, default='',
                        help="teacher file from experiments/make_teacher.py, used when --kd_weight > 0")
    parser.add_argument('--kd_weight', type=float, default=0.0,
                        help="weight of the distillation term (0 = off)")
    parser.add_argument('--kd_tau', type=float, default=0.0,
                        help="teacher softmax temperature (0 = the value stored in the teacher file)")
    parser.add_argument('--kd_trust', type=str, default='',
                        help="per-user teacher weights from experiments/make_trust.py, multiplied into the distillation term")
    parser.add_argument('--resume', action='store_true', default=False,
                        help="save a resume point after every epoch and continue from it when the run is restarted")
    parser.add_argument('--no_user', action='store_true', default=False,
                        help="leave the user code-words out of every prompt (they come from LightGCN user vectors fitted on every training item)")
    parser.add_argument('--holdout_last', action='store_true', default=False,
                        help="treat each user's last train item as unseen in training (not masked), for a clean validation; use with --cf_model lgnho and a -ho teacher")
    parser.add_argument('--recent', action='store_true', default=False,
                        help="train on every position with its most recent item_limit items, and prompt the holdout and clean tests with the most recent item_limit items; add --no_shuffle to keep their real order")
    parser.add_argument('--save_last', action='store_true', default=False,
                        help="save the final epoch's checkpoint whatever the validation says")
    parser.add_argument('--grad_ckpt', action='store_true', default=False,
                        help="gradient checkpointing: recompute T5 activations in the backward pass to save GPU memory")
    parser.add_argument('--gpu_mem_gib', type=float, default=0.0,
                        help="cap this process's GPU memory (GiB); PyTorch frees its cache before going over (0 = no cap)")
    parser.add_argument('--slow_tokenizer', action='store_true', default=False,
                        help="test with T5Tokenizer as the released test.py does (needs sentencepiece)")

    return parser.parse_args()

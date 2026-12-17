import random
import torch
import numpy as np
import pandas as pd
import sys
import train
from tqdm import tqdm
import dataset
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
import utils
import test
from parse import parse_args
import vq


# hype-params
args = parse_args()
torch.autograd.set_detect_anomaly(not args.fast)  # anomaly detection is a debugging aid and slows training a lot
if args.fast:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

# pipeline: phase 1: vq, phase 2: llm
data_name = args.dataset
print('TokenRec is working on', data_name)

use_cuda = True
device = torch.device("cuda:" + str(args.cuda) if use_cuda and torch.cuda.is_available() else "cpu")
if args.gpu_mem_gib > 0 and device.type == 'cuda':  # shared GPUs: keep our footprint bounded
    total_gib = torch.cuda.get_device_properties(device).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_gib / total_gib), device)
    print('GPU memory capped at %.1f GiB of %.1f GiB' % (args.gpu_mem_gib, total_gib))

if args.vq is True:
    print(device)
    vq.learning(args)

# --------------------- read data -----------------------
lgn_dim = 64
model_name = args.cf_model  # lgn (original), lgnprop or mf
checkpoint_name = model_name + '-'+ data_name + '-' + str(lgn_dim)
user_emb, item_emb = utils.read_cf_embeddings(model_name, checkpoint_name)
train_data, test_data, train_codebook_data, test_codebook_data, item_num, user_num = dataset.read_data(data_name, args.cb_tag)
train_raw, train_codebook_raw, test_raw, test_codebook_raw = train_data, train_codebook_data, test_data, test_codebook_data


valid_data, valid_codebook_data = utils.data_construction(test_data, test_codebook_data, args.item_limit)
test_data, test_codebook_data = utils.data_construction(test_data, test_codebook_data, args.item_limit)  # list

if args.recent:  # every position, each with its most recent item_limit items
    train_data, train_codebook_data = utils.data_recent(train_data, train_codebook_data, item_limit=args.item_limit)
elif args.no_data_augment is False:
    train_data, train_codebook_data = utils.data_augment(train_data, train_codebook_data, item_limit=args.item_limit)  # list
elif args.no_data_augment is True:
    train_data, train_codebook_data = utils.data_construction(train_data, train_codebook_data, args.item_limit)  # list
else:
    NotImplementedError

train_rec_dataset = dataset.LLM4RecTrainDataset(train_data, train_codebook_data, args.no_shuffle)
train_rec_loader = DataLoader(train_rec_dataset, batch_size=args.batch, shuffle=True, drop_last=False)
if args.valid_mode == 'holdout':  # each user's last train item; the test item is never used for model selection
    valid_rec_dataset = dataset.HeldOutDataset(train_raw, train_codebook_raw, args.item_limit, args.no_shuffle,
                                               recent=args.recent)
else:
    valid_rec_dataset = dataset.LLM4RecDataset(valid_data, valid_codebook_data, args.no_shuffle)
valid_rec_loader = DataLoader(valid_rec_dataset, batch_size=args.batch, shuffle=False, drop_last=False)
test_rec_dataset = dataset.LLM4RecDataset(test_data, test_codebook_data, no_shuffle=True)
test_rec_loader = DataLoader(test_rec_dataset, batch_size=args.batch, shuffle=False, drop_last=False)
test_loaders = {'paper': test_rec_loader}
if args.eval_clean:  # target = true last item, every earlier item masked
    clean_dataset = dataset.HeldOutDataset(test_raw, test_codebook_raw, args.item_limit, no_shuffle=True,
                                           recent=args.recent)
    test_loaders['clean'] = DataLoader(clean_dataset, batch_size=args.batch, shuffle=False, drop_last=False)
print('train samples =', len(train_rec_dataset))
print('item number =', item_num)
print('user number =', user_emb.shape[0])

if args.no_train == False:
    train.backbone(data_name, train_rec_loader, valid_rec_loader, user_emb.to(device), item_emb.to(device), item_num, args, device)
test.backbone(data_name, test_loaders, user_emb.to(device), item_emb.to(device), item_num, args, device)


        
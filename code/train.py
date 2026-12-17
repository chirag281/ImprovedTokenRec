import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from kmeans_pytorch import kmeans
from transformers import T5Tokenizer, AutoModelForSeq2SeqLM, T5EncoderModel, T5ForConditionalGeneration, T5Model, AutoTokenizer
import pandas as pd
import model
import sys
from tqdm import tqdm
import dataset
import myevaluate
import utils


def vqvae(model, model_name, device, co_emb, n_embedding, kmean_epoch=50, m_book=3, valid_ratio=0.2, batch_size=512, lr=1e-3, n_epochs=1000, l_w_embedding=1, l_w_commitment=0.25):
    # random sampling
    idx = torch.rand_like(co_emb[:, 0])
    sh = torch.quantile(idx, valid_ratio)
    valid_emb = []
    train_emb = []
    for n in range(co_emb.shape[0]):
        if idx[n] <= sh:
            valid_emb.append(co_emb[n])
        else:
            train_emb.append(co_emb[n])
    valid_emb = torch.stack(valid_emb, dim=0)
    train_emb = torch.stack(train_emb, dim=0)
    train_dataset = dataset.VQDataset(train_emb)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    valid_dataset = dataset.VQDataset(valid_emb)
    valid_dataloader = DataLoader(valid_dataset, batch_size=valid_emb.shape[0], shuffle=True)
    model.to(device)
    # print(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    mse_loss = nn.MSELoss()
    tic = time.time()
    valid_loss = 10
    for e in range(n_epochs):
        total_loss = 0
        model.train()
        for i, x in enumerate(train_dataloader):
            current_batch_size = x.shape[0]
            x = x.to(device)
            x_hat, res_dict, ce_dict = model(x)
            # codebook kmeans initialization
            if e % kmean_epoch == 0 and i == 0:
            # if e in [0, 10, 20] and i == 0:
                for m in range(m_book):
                    ids, centers = kmeans(res_dict[m], n_embedding, distance='euclidean', device=device)
                    model.codebooks[m].weight.data = centers.to(device)
            l_reconstruct = mse_loss(x_hat, x)  # reconstruction_loss / data_variance?
            loss = l_reconstruct
            for m in range(m_book):
                l_embedding = mse_loss(res_dict[m].detach(), ce_dict[m])
                # l_commitment = F.mse_loss(res_dict[m], ce_dict[m].detach())
                loss += l_w_embedding * l_embedding # + l_w_commitment * l_commitment
                
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * current_batch_size
        total_loss /= len(train_dataloader.dataset)

        model.eval()
        epoch_loss = 0
        for x in valid_dataloader:
            current_batch_size = x.shape[0]
            x = x.to(device)
            x_hat, res_dict, ce_dict = model.valid(x)
            l_reconstruct = mse_loss(x_hat, x)
            loss = l_reconstruct
            for m in range(m_book):
                l_embedding = mse_loss(res_dict[m], ce_dict[m])
                l_commitment = mse_loss(res_dict[m], ce_dict[m])
                loss += l_w_embedding * l_embedding + l_w_commitment * l_commitment
            epoch_loss += loss.item() * current_batch_size
        epoch_loss /= len(valid_dataloader.dataset)

        if epoch_loss < valid_loss:
            # print('Pass the validation, Save the MQ model.')
            valid_loss = epoch_loss
            torch.save(model.state_dict(), '../checkpoints/vq/' + model_name + '.pth')
            
        toc = time.time()
        if e % 10 == 0:
            print(f'VQ: epoch {e} train_loss: {total_loss} valid_loss: {valid_loss} elapsed {(toc - tic):.2f}s')


def softmax_loss(predicts, item_emb, target_id, input_item_id, tau, known=None, mask_known=False,
                 teacher=None, kd_weight=0.0, kd_tau=1.0, kd_w=None):
    """Cross-entropy over all items with cosine logits.
    Left out of the softmax as positives: the sample's input items, or with mask_known every item in the user's
    training history (known), the target excepted. With a teacher, a KL term also pulls the student's
    distribution over the items the user has NOT interacted with towards the teacher's."""
    logits = F.normalize(predicts, dim=-1) @ F.normalize(item_emb, dim=-1).t() / tau
    if mask_known:
        mask = known.clone()
    else:
        rows, cols = [], []
        for r, s in enumerate(input_item_id):
            if s:
                ids = s.split(" ")
                rows.extend([r] * len(ids))
                cols.extend(int(x) for x in ids)
        mask = torch.zeros_like(logits, dtype=torch.bool)
        if rows:
            mask[torch.tensor(rows, device=logits.device), torch.tensor(cols, device=logits.device)] = True
    mask[torch.arange(len(target_id), device=logits.device), target_id] = False
    loss = F.cross_entropy(logits.masked_fill(mask, float('-inf')), target_id)
    if teacher is not None and kd_weight > 0:
        # -1e4 rather than -inf keeps the masked terms at exactly 0 instead of nan
        log_t = F.log_softmax((teacher.float() / kd_tau).masked_fill(known, -1e4), dim=-1)
        log_s = F.log_softmax(logits.masked_fill(known, -1e4), dim=-1)
        kl = (log_t.exp() * (log_t - log_s)).sum(-1)
        if kd_w is not None:  # per-user trust in the teacher (mean 1 over users)
            kl = kl * kd_w
        loss = loss + kd_weight * kl.mean()
    return loss


def backbone(data_name, train_rec_loader, valid_rec_loader, user_emb, item_emb, item_num, args, device):
    ckpt_dir = '../checkpoints/backbone/' + data_name + args.run_name
    res_dir = '../results/' + data_name + args.run_name
    os.makedirs(res_dir, exist_ok=True)
    src_pad = 'longest' if args.fast else 'max_length'  # T5 masks padding, so the outputs are the same
    if args.kd_weight > 0 and (args.loss != 'softmax' or not args.kd_teacher):
        raise SystemExit('--kd_weight needs --loss softmax and --kd_teacher')
    n_items = item_emb.shape[0]
    known_idx, teacher, kd_tau = None, None, args.kd_tau
    if args.mask_known or args.kd_weight > 0:  # every user's training history, by user id
        known_idx = {}
        with open('../data/' + data_name + '/train.txt') as f:
            for line in f:
                ids = [int(x) for x in line.split()]
                if ids:
                    # with --holdout_last the last train item (the validation target) is an ordinary unseen item
                    known_idx[ids[0]] = torch.tensor(ids[1:-1] if args.holdout_last else ids[1:], dtype=torch.long)
    if args.kd_weight > 0:
        teacher_file = torch.load(args.kd_teacher, map_location='cpu')
        teacher = teacher_file['z']  # fp16 [n_users, n_items] z-scores over each user's non-interacted items
        assert teacher.shape == (len(known_idx), n_items), 'teacher shape does not match the data'
        kd_tau = args.kd_tau if args.kd_tau > 0 else teacher_file['tau']
        print('distillation: teacher =', teacher_file.get('teacher'), 'kd_tau =', kd_tau, 'kd_weight =', args.kd_weight)
    trust = None
    if args.kd_trust:
        trust = torch.load(args.kd_trust, map_location='cpu')['w'].float()
        assert teacher is not None and trust.shape == (len(known_idx),), 'trust file does not match the data'
        print('distillation trust:', args.kd_trust, 'mean = %.3f min = %.3f max = %.3f' % (trust.mean(), trust.min(), trust.max()))
    # read checkpoints
    if args.train_from_checkpoint is True:
        linear_projection = model.projection(input_dim=512, output_dim=item_emb.shape[1], target_length=args.target_length)
        t5 = T5Model.from_pretrained('../checkpoints/backbone/' + data_name)
        tokenizer = AutoTokenizer.from_pretrained("../checkpoints/backbone/" + data_name, legacy=False)
        linear_projection.load_state_dict(torch.load('../checkpoints/backbone/' + data_name +'/projection.pt'))
        grouped_params = utils.group_model_params(t5, linear_projection, decay=args.decay)
    # read pretrained llms
    else:
        linear_projection = model.projection(input_dim=512, output_dim=item_emb.shape[1], target_length=args.target_length)
        tokenizer = AutoTokenizer.from_pretrained("../src/t5-small", legacy=False, local_files_only=True)
        t5 = T5Model.from_pretrained("../src/t5-small", local_files_only=True)
        add_tokens = utils.codebook_tokens(args.n_book, args.n_token)
        num_added_toks = tokenizer.add_tokens(add_tokens)  # add tne tokens to the tokenizer vocabulary
        t5.resize_token_embeddings(len(tokenizer))  # add new, random embeddings for the new tokens
        print('added token number =', num_added_toks)
        grouped_params = utils.group_model_params(t5, linear_projection, decay=args.decay)

    if args.grad_ckpt:  # recompute activations in the backward pass: same math, much less memory, slower
        t5.gradient_checkpointing_enable()
        t5.config.use_cache = False
    optimizer = torch.optim.AdamW(grouped_params, lr=args.lr)
    # loss_func = torch.nn.NLLLoss(weight=None, size_average=None, ignore_index=-100, reduce=None, reduction='mean')
    # loss_func = torch.nn.MSELoss()
    loss_func = torch.nn.CosineEmbeddingLoss()
    t5.to(device)
    linear_projection.to(device)

    # ------------------------ training --------------------------------
    max_epoch = args.epochs
    global_metric = 0
    loss_list = []
    metric_list = []
    start_epoch = 0
    resume_path = ckpt_dir + '/resume.pt'
    if args.resume and os.path.exists(resume_path):
        r = torch.load(resume_path, map_location='cpu')
        t5.load_state_dict(r['t5'])
        linear_projection.load_state_dict(r['proj'])
        optimizer.load_state_dict(r['opt'])  # moves the optimizer state to the parameters' device
        global_metric, loss_list = r['global_metric'], r['loss_list']
        metric_list = [m.to(device) for m in r['metric_list']]
        random.setstate(r['py_rng'])
        np.random.set_state(r['np_rng'])
        torch.set_rng_state(r['torch_rng'])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(r['cuda_rng'])
        start_epoch = r['epoch'] + 1
        print('resuming from', resume_path, 'at epoch', start_epoch, flush=True)
    for epoch in range(start_epoch, max_epoch):
        t5.train()
        linear_projection.train()
        loss_record = 0
        batch_record = 0
        epoch_tic = time.time()
        for i, sample in enumerate(train_rec_loader):
            if args.max_batches and i >= args.max_batches:
                break
            # train
            user_id, train_target_id, valid_target_id, user_cb_id, train_item_cb_id, train_target_cb_id, valid_item_cb_id, valid_target_cb_id, train_item_id = sample  # tuple text sequence [batch]
            train_batch = len(train_item_cb_id)
            input_sentences = utils.prompt(utils.user_words(user_cb_id, args.no_user), train_item_cb_id)
            if epoch == start_epoch and i == 0:
                print('example prompt:', input_sentences[0][:300], flush=True)
            if len(input_sentences) == 0:  # if the list is empty, skip the batch
                continue
            targets = utils.get_target_emb(item_emb, train_target_id)
            input_encoding = tokenizer(input_sentences, return_tensors='pt', max_length=args.source_length, padding=src_pad, truncation=True)  # padding to max model input length
            input_ids, attention_mask = input_encoding.input_ids, input_encoding.attention_mask
            decoder_input_encoding = tokenizer([args.decoder_prepend for _ in range(len(train_target_cb_id))], return_tensors="pt", max_length=args.target_length, padding="max_length", truncation=True)
            decoder_input_ids, decoder_attention_mask = decoder_input_encoding.input_ids, decoder_input_encoding.attention_mask
            decoder_input_ids = t5._shift_right(decoder_input_ids)

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=args.fast):
                outputs = t5(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device), decoder_input_ids=decoder_input_ids.to(device))
                last_hidden_states = outputs.last_hidden_state  # shape = [batch, max_source_length, embedding]
                predicts = linear_projection(last_hidden_states)  # predicts = [batch, emb],
            predicts = predicts.float()

            if args.loss == 'softmax':
                known = None
                if known_idx is not None:
                    uids = user_id.tolist()
                    rows = torch.cat([torch.full((len(known_idx[u]),), j, dtype=torch.long) for j, u in enumerate(uids)])
                    known = torch.zeros(len(uids), n_items, dtype=torch.bool, device=device)
                    known[rows.to(device), torch.cat([known_idx[u] for u in uids]).to(device)] = True
                loss = softmax_loss(predicts, item_emb, train_target_id.to(device), train_item_id, args.tau,
                                    known=known, mask_known=args.mask_known,
                                    teacher=teacher[user_id].to(device) if teacher is not None else None,
                                    kd_weight=args.kd_weight, kd_tau=kd_tau,
                                    kd_w=trust[user_id].to(device) if trust is not None else None)
            else:
                # negative sampling, 1:1
                current_batch = predicts.shape[0]
                neg_idx = torch.randint(0, item_num, (current_batch, ))
                neg_sample = item_emb[neg_idx, :]

                # concat
                predicts = torch.cat((predicts, predicts), 0)
                samples = torch.cat((targets, neg_sample), 0)
                labels = torch.ones([2*current_batch])
                labels[current_batch:] = -1
                loss = loss_func(predicts, samples.to(device), labels.to(device))  # targets = [batch, embedding]

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            loss_record += loss.item()*train_batch
            batch_record += train_batch
            # score = utils.similarity_score(predicts, item_emb)
            if i % 100 == 0:
                print('epoch =', epoch, 'batch =', i, 'train_loss =', loss.item())
        
        loss_list.append(loss_record/batch_record)
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        print('epoch =', epoch, 'mean_train_loss =', loss_record/batch_record, 'seconds = %.0f' % (time.time() - epoch_tic),
              'peak_gpu_gib = %.2f' % peak, flush=True)

        
        # ----------------- validation -----------------------------------
        if epoch % args.valid_every == 0 or (args.fast and epoch == max_epoch - 1):
            metrics = torch.zeros([2]).to(device)
            n_batch = 0
            t5.eval()
            linear_projection.eval()
            for i, sample in enumerate(tqdm(valid_rec_loader)):
                user_id, item_id, target_id, user_cb_id, item_cb_id, target_cb_id = sample
                input_sentences = utils.prompt(utils.user_words(user_cb_id, args.no_user), item_cb_id)
                targets = utils.get_target_emb(item_emb, target_id)
                input_encoding = tokenizer(input_sentences, return_tensors='pt', max_length=args.source_length, padding=src_pad, truncation=True)
                input_ids, attention_mask = input_encoding.input_ids, input_encoding.attention_mask
                decoder_input_encoding = tokenizer([args.decoder_prepend for _ in range(len(target_cb_id))], return_tensors="pt", max_length=args.target_length, padding="max_length", truncation=True)
                decoder_input_ids, decoder_attention_mask = decoder_input_encoding.input_ids, decoder_input_encoding.attention_mask
                decoder_input_ids = t5._shift_right(decoder_input_ids)

                with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=args.fast):
                    outputs = t5(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device), decoder_input_ids=decoder_input_ids.to(device))
                    last_hidden_states = outputs.last_hidden_state  # shape = [batch, max_source_length, embedding]
                    predicts = linear_projection(last_hidden_states)  # shape = [batch, emb]
                predicts = predicts.float()
                if args.similarity == 'cos':  # default
                    scores = utils.similarity_score(predicts, item_emb, item_id)  # the bigger the better
                    results = torch.argsort(scores, dim=1, descending=True)
                elif args.similarity == 'MSE':
                    scores = utils.MSE_distance(predicts, item_emb) # the less the better  
                    results = torch.argsort(scores, dim=1, descending=False) 
                else:
                    NotImplementedError

                metr, batch = myevaluate.get_metrics(target_id, results, device, args.k)
                metrics += metr
                n_batch += batch
                # valid_loss += loss.item() * batch

            # valid_loss = valid_loss / n_batch
            print(data_name, 'valid_hit@%s =' % args.k, metrics[0].item()/n_batch, 'valid_ndcg@%s =' %  args.k, metrics[1].item()/n_batch)
            
            metric_list.append(metrics/n_batch)
            # save checkpoints
            if torch.mean(metrics/n_batch) > global_metric:
                global_metric = torch.mean(metrics/n_batch)
                print('Pass the validation, save checkpoints ...')
                t5.save_pretrained(ckpt_dir)
                tokenizer.save_pretrained(ckpt_dir)
                torch.save(linear_projection.state_dict(), ckpt_dir + '/projection.pt')

            metric_output = torch.stack(metric_list, dim=0)
            metric_save = pd.DataFrame(metric_output.detach().cpu().numpy(), columns=['hit@%s' % args.k, 'ncdg@%s' % args.k])
            metric_save.to_csv(res_dir + '/valid_metric_record.csv', index=False)
            loss_output = pd.DataFrame(loss_list, columns=['loss'])
            loss_output.to_csv(res_dir + '/train_loss_record.csv', index=False)

        if args.resume:  # written to a temp file first, so a kill mid-save keeps the previous resume point
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save({'epoch': epoch, 't5': t5.state_dict(), 'proj': linear_projection.state_dict(),
                        'opt': optimizer.state_dict(), 'global_metric': global_metric, 'loss_list': loss_list,
                        'metric_list': [m.cpu() for m in metric_list], 'py_rng': random.getstate(),
                        'np_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state(),
                        'cuda_rng': torch.cuda.get_rng_state() if torch.cuda.is_available() else None},
                       resume_path + '.tmp')
            os.replace(resume_path + '.tmp', resume_path)

    if args.save_last:  # keep the final epoch, whatever the validation says
        print('Saving the final-epoch checkpoint ...')
        t5.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)
        torch.save(linear_projection.state_dict(), ckpt_dir + '/projection.pt')
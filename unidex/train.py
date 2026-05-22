import os
import sys
import torch
import time
import numpy as np
from os import listdir
from random import shuffle
from datetime import datetime
from os.path import isfile, join

import torch.distributed as dist
from torch.cuda.amp import autocast

from utils.configure import Config
from utils.optimization import get_linear_schedule_with_warmup, AdamW
from utils.logger import Logger
from loss.unidex_loss import UniDexLoss, UniDexLossWithNegPush

DataLoader   = None
Dataset      = None 
Model        = None 
JsonConfig   = None

import argparse

CONFIG_FILE = "configs/trainer_config/xx.yaml"

LOSS_REGISTRY = {
    "standard": UniDexLoss,
    "with_neg_push": UniDexLossWithNegPush,  # no use
}

def get_ngram_tensor(tokens, n=2):
    """
    Generate n-gram tensor from a token sequence.

    Args:
        tokens: LongTensor (..., seq_len)
        n:      n-gram size

    Returns:
        ngrams: LongTensor (..., seq_len - n + 1, n)
    """
    seq_len = tokens.size(-1)
    if seq_len < n:
        shape = list(tokens.shape[:-1]) + [0, n]
        return tokens.new_empty(shape).long()
    ngrams = [tokens[..., i:i + seq_len - n + 1].unsqueeze(-1) for i in range(n)]
    return torch.cat(ngrams, dim=-1)


def build_ngram_label_matrix(query_token_ids, doc_token_ids, n=2, padding_idx=0):
    """
    Build a binary (B, L) label matrix: 1 if query n-grams appear in the doc.
    """
    batch, q_len = query_token_ids.shape
    _, list_size, d_len = doc_token_ids.shape
    device = query_token_ids.device

    labels = []
    for b in range(batch):
        valid_q_len = (query_token_ids[b] != padding_idx).sum().item()
        actual_n = min(n, valid_q_len)

        if actual_n == 0:
            labels.append(torch.zeros(list_size, device=device, dtype=torch.float32))
            continue

        q_ngrams = get_ngram_tensor(query_token_ids[b:b+1], n=actual_n)[0]
        d_ngrams = get_ngram_tensor(doc_token_ids[b], n=actual_n)

        if q_ngrams.size(0) == 0 or d_ngrams.size(1) == 0:
            labels.append(torch.zeros(list_size, device=device, dtype=torch.float32))
            continue

        q_exp = q_ngrams.unsqueeze(0).unsqueeze(2)
        d_exp = d_ngrams.unsqueeze(1)
        match = (q_exp == d_exp).all(dim=-1)

        q_pad = (q_ngrams == padding_idx).any(dim=-1).unsqueeze(0).unsqueeze(2)
        d_pad = (d_ngrams == padding_idx).any(dim=-1).unsqueeze(1)
        match = match & ~(q_pad | d_pad)

        labels.append(match.any(dim=2).any(dim=1).float())

    return torch.stack(labels, dim=0)

class ModelCriterion(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.loss_fn = LOSS_REGISTRY[config.loss_type]()

    def forward(self, doc_level, relevance_label, doc_mask,
                query_block_embedding, doc_block_embedding,
                query_block_embedding_int, doc_block_embedding_int,
                query_block_embedding_mask, doc_block_embedding_mask,
                all_ctr, ngram_label):
        return self.loss_fn(
            doc_level=doc_level,
            relevance_label=relevance_label,
            doc_mask=doc_mask,
            query_block_embedding=query_block_embedding,
            doc_block_embedding=doc_block_embedding,
            query_block_embedding_int=query_block_embedding_int,
            doc_block_embedding_int=doc_block_embedding_int,
            query_block_embedding_mask=query_block_embedding_mask,
            doc_block_embedding_mask=doc_block_embedding_mask,
            all_ctr=all_ctr,
            ngram_label=ngram_label,
        )

    def format_input(self, data):
        """Unpack a data batch and compute n-gram labels."""
        (query_ids, query_mask, query_seg, query_pos,
         doc_ids, doc_mask, doc_seg, doc_pos,
         label, relevance_label, valid,
         d_static_fea, d_wide_fea, all_ctr) = data

        cur_batch_size = query_ids.shape[0]
        query_ids  = query_ids.view(-1,  query_ids.size(-1))
        query_mask = query_mask.view(-1, query_mask.size(-1))
        query_seg  = query_seg.view(-1,  query_seg.size(-1))
        query_pos  = query_pos.view(-1,  query_pos.size(-1))

        ngram_label = build_ngram_label_matrix(query_ids, doc_ids, n=3)

        doc_ids  = doc_ids.view(-1,  doc_ids.size(-1))
        doc_mask = doc_mask.view(-1, doc_mask.size(-1))
        doc_seg  = doc_seg.view(-1,  doc_seg.size(-1))
        doc_pos  = doc_pos.view(-1,  doc_pos.size(-1))

        return (query_ids, query_mask, query_seg, query_pos,
                doc_ids, doc_mask, doc_seg, doc_pos,
                label, relevance_label, valid, cur_batch_size,
                d_static_fea, d_wide_fea, all_ctr, ngram_label)

def get_distributed_info():
    """Return (rank, world_size) from your preferred launcher (MPI / torchrun)."""
    # Example for torchrun:
    rank       = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    return rank, world_size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--master_addr", type=str, default="127.0.0.1")
    parser.add_argument("--master_port", type=str, default="29500")
    args = parser.parse_args()

    rank, world_size = get_distributed_info()

    config = Config(yaml_file=CONFIG_FILE)
    config.build()
    config.world_size  = world_size
    config.rank        = rank
    config.local_rank  = rank % config.gpu_num

    os.environ["MASTER_ADDR"] = args.master_addr
    os.environ["MASTER_PORT"] = args.master_port

    dist.init_process_group(backend="nccl", init_method="env://",
                            world_size=world_size, rank=rank)
    dist.barrier()

    do_train(config)


def do_train(config):
    gpu  = config.local_rank
    rank = config.rank
    torch.cuda.set_device(gpu)

    # Logging
    log_path = os.path.join(config.save_path,
                            "train.log_" + time.strftime("%Y_%m_%d_%H_%M_%S"))
    sys.stdout = Logger(log_path, only_file=True)

    scaler = torch.cuda.amp.GradScaler()
    torch.manual_seed(config.random_seed)

    # ------------------------------------------------------------------ model
    encoder_config = JsonConfig(config.bert_config)
    fusion_config  = JsonConfig(config.bert_config_fusion)
    model = Model(encoder_config, fusion_config, config, gpu)

    if config.resume_params:
        if not config.continue_training:
            model.load_model(config.checkpoint_file, config.ckpt_fusion,
                             config.continue_training, rank)
        else:
            ckpt = torch.load(config.continue_train_checkoutpoint,
                              map_location="cpu")
            state = {k.replace("module.", ""): v
                     for k, v in ckpt["model_state_dict"].items()}
            model.load_state_dict(state, strict=True)

    model.to(gpu)
    find_unused = not getattr(config, "gradient_checkpointing", False)
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[gpu], output_device=gpu,
        find_unused_parameters=find_unused)

    criterion = ModelCriterion(config)
    criterion.to(gpu)

    # --------------------------------------------------------------- optimizer
    no_decay = ["bias", "LayerNorm.weight"]
    param_groups = [
        {"params": [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)],
         "weight_decay": config.weight_decay},
        {"params": [p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
        {"params": list(criterion.parameters()),
         "weight_decay": config.weight_decay},
    ]
    optimizer = AdamW(param_groups, lr=config.learning_rate,
                      eps=float(config.adam_epsilon))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(config.warmup_steps),
        num_training_steps=config.max_steps,
    )

    last_step = 0
    if config.continue_training:
        ckpt = torch.load(config.continue_train_checkoutpoint, map_location="cpu")
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        last_step = scheduler.last_epoch

    model.zero_grad()
    criterion.zero_grad()
    step_cnt = 0
    recent_ckpts = []

    # ---------------------------------------------------------------- data
    all_train_files = []
    for path in config.input_file_staytime.strip().split(","):
        files = [join(path, f) for f in listdir(path) if isfile(join(path, f))]
        shuffle(files)
        all_train_files.extend(files)
    shuffle(all_train_files)

    # ----------------------------------------------------------------- loop
    LOG_EVERY  = 10
    sum_loss   = sum_list = sum_pos = sum_neg = sum_vae_mse = sum_vae_aux = 0.0

    for epoch in range(config.epoch_num):
        shuffle(all_train_files)

        for i, fpath in enumerate(all_train_files):
            if i % config.world_size != rank:
                continue

            dataset = Dataset(input_file_staytime=fpath,
                              global_rank=rank, local_rank=gpu,
                              rank_num=config.gpu_num)
            loader  = DataLoader(dataset=dataset, batch_size=config.batch_size,
                                 num_workers=0, pin_memory=False)

            for data in loader:
                if last_step > 0:
                    last_step -= 1
                    step_cnt  += 1
                    continue

                model.train()
                criterion.train()
                data = [t.to(gpu) for t in data if t is not None]

                (query_ids, query_mask, query_seg, query_pos,
                 doc_ids, doc_mask, doc_seg, doc_pos,
                 label, rel_label, valid, batch_size,
                 d_static, d_wide, all_ctr, ngram_label) = criterion.format_input(data)

                with autocast():
                    query_block, doc_block, vae_losses = model(
                        q_input_ids=query_ids, q_token_type_ids=query_seg,
                        q_attention_mask=query_mask, q_position_ids=query_pos,
                        d_input_ids=doc_ids, d_token_type_ids=doc_seg,
                        d_attention_mask=doc_mask, d_position_ids=doc_pos,
                        d_static_fea=d_static, d_wide_fea=d_wide,
                    )

                    q_emb     = query_block[0]
                    q_emb_int = query_block[1]
                    d_emb     = doc_block[0]
                    d_emb_int = doc_block[1]
                    q_mask    = query_mask[:, 1:4]

                    (loss, aux_loss, l_infonce,
                     l_match, neg_push,
                     _, count) = criterion(
                        doc_level=label, relevance_label=rel_label,
                        doc_mask=valid,
                        query_block_embedding=q_emb,
                        doc_block_embedding=d_emb,
                        query_block_embedding_int=q_emb_int,
                        doc_block_embedding_int=d_emb_int,
                        query_block_embedding_mask=q_mask,
                        doc_block_embedding_mask=doc_mask,
                        all_ctr=all_ctr, ngram_label=ngram_label,
                    )

                    vae_mse = vae_aux = torch.tensor(0.)
                    if vae_losses is not None:
                        vae_mse, vae_aux, _, _ = vae_losses

                    sum_loss    += loss.item()
                    sum_list    += l_infonce.item()
                    sum_pos     += l_match.item()
                    sum_neg     += neg_push.item()
                    sum_vae_mse += vae_mse.item()
                    sum_vae_aux += vae_aux.item()

                    if rank == 0 and step_cnt % LOG_EVERY == 0:
                        lr = optimizer.param_groups[0]["lr"]
                        print(
                            f"epoch:{epoch} step:{step_cnt} "
                            f"files:{i}/{len(all_train_files)} "
                            f"loss:{sum_loss/LOG_EVERY:.4f} "
                            f"l_infonce:{sum_list/LOG_EVERY:.4f} "
                            f"l_match:{sum_pos/LOG_EVERY:.4f} "
                            f"neg_push:{sum_neg/LOG_EVERY:.4f} "
                            f"vae_mse:{sum_vae_mse/LOG_EVERY:.4f} "
                            f"lr:{lr:.2e} "
                            f"time:{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                        )
                        sum_loss = sum_list = sum_pos = sum_neg = sum_vae_mse = sum_vae_aux = 0.0

                total = loss + vae_mse + vae_aux
                scaler.scale(total).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),     config.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(criterion.parameters(), config.max_grad_norm)
                scheduler.step()
                scaler.step(optimizer)
                scaler.update()
                model.zero_grad()
                criterion.zero_grad()

                # Periodic checkpoint save
                if step_cnt % int(config.save_ckpt_steps) == 0 and rank == 0:
                    ts   = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
                    path = join(config.save_path, f"{ts}_step_{step_cnt}.ckpt")
                    torch.save({
                        "epoch": epoch,
                        "model_state_dict":     model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "criterion_state_dict": criterion.state_dict(),
                    }, path)
                    recent_ckpts.append(path)
                    if len(recent_ckpts) > 50:
                        try:
                            os.remove(recent_ckpts.pop(0))
                        except OSError:
                            pass

                step_cnt += 1

        # End-of-epoch checkpoint
        if rank == 0 and (epoch + 1) % config.save_per_n_epoch == 0 and last_step <= 0:
            ts   = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
            path = join(config.save_path, f"{ts}_epoch_{epoch+1}_step_{step_cnt}.ckpt")
            torch.save({
                "epoch": epoch,
                "model_state_dict":     model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "criterion_state_dict": criterion.state_dict(),
            }, path)

    # Final checkpoint
    if rank == 0:
        ts   = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        path = join(config.save_path, f"final_{ts}.ckpt")
        torch.save({
            "epoch": epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "criterion_state_dict": criterion.state_dict(),
        }, path)


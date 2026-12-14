import os
import argparse
import torch
import numpy as np
import numpy.typing as npt
import csv
import json
import time

from cs336_basics.transformer_lm import TransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.training_lm import cross_entropy
from cs336_basics.utils import learning_rate_schedule, gradient_clipping, save_checkpoint, load_checkpoint
from cs336_basics.data_loader import data_loader, get_memmap_dataset

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

class ExperimentLogger:
    def __init__(self, log_dir: str, experiment_name: str, use_wandb: bool = False):
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        self.use_wandb = use_wandb and HAS_WANDB
        os.makedirs(log_dir, exist_ok=True)

        self.csv_path = os.path.join(log_dir, f"{experiment_name}.csv")
        self.csv_file = open(self.csv_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            "iteration", "wallclock_time", "train_loss", "val_loss", "val_ppl", "grad_norm", "lr"
        ])

        if self.use_wandb:
            wandb.init(project="cs336-assignment1", name=experiment_name)
    
    def log(self, iteration, wallclock_time, train_loss=None, val_loss=None, 
        val_ppl=None, grad_norm=None, lr=None):

        self.csv_writer.writerow([
            iteration, f"{wallclock_time:.2f}",
            f"{train_loss:.4f}" if train_loss is not None else "",
            f"{val_loss:.4f}" if val_loss is not None else "",
            f"{val_ppl:.2f}" if val_ppl is not None else "",
            f"{grad_norm:.4f}" if grad_norm is not None else "",
            f"{lr:.2e}" if lr is not None else "",
        ])
        self.csv_file.flush()

        if self.use_wandb:
            log_dict = {"iteration": iteration, "wallclock_time": wallclock_time}
            if train_loss is not None:
                log_dict["train_loss"] = train_loss
            if val_loss is not None:
                log_dict["val_loss"] = val_loss
            if val_ppl is not None:
                log_dict["val_ppl"] = val_ppl
            if grad_norm is not None:
                log_dict["grad_norm"] = grad_norm
            if lr is not None:
                log_dict["lr"] = lr
            wandb.log(log_dict)
        
    def close(self):
        self.csv_file.close()
        if self.use_wandb:
            wandb.finish()

@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: str,
    max_eval_batches: int = 100,
) -> tuple[float, float]:
    model.eval()

    total_loss = 0.0
    n_batches = 0
    for _ in range(max_eval_batches):
        input_ids, targets = data_loader(
            dataset=dataset,
            batch_size=batch_size,
            context_length=context_length,
            device=device,
        )

        logits = model(input_ids)
        loss = cross_entropy(logits, targets)
        total_loss += loss.item()
        n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)
    perplexity = float(np.exp(avg_loss))
    model.train()
    return avg_loss, perplexity
    

def train(args):

    device = args.device if torch.cuda.is_available() else "cpu"

    logger = ExperimentLogger(
        log_dir=args.log_dir,
        experiment_name=args.experiment_name,
        use_wandb=args.use_wandb,
    )

    model = TransformerLM(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        context_length=args.context_length,
        rope_theta=args.rope_theta,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params / 1e6:.2f}M")

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr_max,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    train_tokens = get_memmap_dataset(args.train_data_path, np.int64)
    if train_tokens.ndim > 1:
        train_tokens = train_tokens.flatten()
    print(f"Dataset size: {len(train_tokens)} tokens")

    val_tokens = None
    if args.val_data is not None:
        val_tokens = get_memmap_dataset(args.val_data, np.int64)
        if val_tokens.ndim > 1:
            val_tokens = val_tokens.flatten()
        print(f"Validation dataset size: {len(val_tokens)} tokens")


    start_iteration = 0
    best_val_loss = float("inf")
    if args.resume_from is not None:
        start_iteration = load_checkpoint(args.resume_from, model, optimizer)
        print(f"Resumed from iteration {start_iteration}")
        model = model.to(device)

    model.train()
    train_start_time = time.time()
    total_token_processed = 0

    for iteration in range(start_iteration, args.total_iterations):
        iter_start = time.time()
        lr = learning_rate_schedule(
            t=iteration,
            T=args.total_iterations,
            T_w=args.warmup_iterations,
            eta_max=args.lr_max,
            eta_min=args.lr_min,
        )
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        input_ids, targets = data_loader(
            dataset=train_tokens,
            batch_size=args.batch_size,
            context_length=args.context_length,
            device=device,
        )
        total_token_processed += args.batch_size * args.context_length

        logits = model(input_ids)
        loss = cross_entropy(logits=logits, targets=targets)

        optimizer.zero_grad()
        loss.backward()

        grad_norm = gradient_clipping(model.parameters(), max_norm=args.max_grad_norm)

        optimizer.step()

        iter_time = time.time() - iter_start
        wallclock_time = time.time() - train_start_time

        if iteration % args.log_every == 0:
            logger.log(
                iteration=iteration,
                wallclock_time=wallclock_time,
                train_loss=loss.item(),
                grad_norm=grad_norm,
                lr=lr
            )
            print(f"iter {iteration}/{args.total_iterations} | loss {loss.item():.4f} | grad_norm {grad_norm:.4f} | lr {lr:.2e} | time {wallclock_time:.1f}s")

        if val_tokens is not None and iteration % args.eval_every == 0 and iteration > 0:
            val_loss, val_ppl = evaluate(
                model=model,
                dataset=val_tokens,
                batch_size=args.batch_size,
                context_length=args.context_length,
                device=device,
                max_eval_batches=args.max_eval_batches,
            )
            logger.log(
                iteration=iteration,
                wallclock_time=wallclock_time,
                val_loss=val_loss,
                val_ppl=val_ppl
            )
            print(f"iter {iteration}/{args.total_iterations} | val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = os.path.join(args.checkpoint_dir, "best_ckpt.pt")
                os.makedirs(args.checkpoint_dir, exist_ok=True)
                save_checkpoint(model, optimizer, iteration, best_path)
                print(f"New best model saved to {best_path}")

        if iteration > 0 and iteration % args.save_every == 0:
            os.makedirs(args.checkpoint_dir, exist_ok=True)
            ckpt_path = os.path.join(args.checkpoint_dir, f"ckpt_{iteration}.pt")
            save_checkpoint(model, optimizer, iteration, ckpt_path)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    final_path = os.path.join(args.checkpoint_dir, f"ckpt_{args.total_iterations}.pt")
    save_checkpoint(model, optimizer, args.total_iterations, final_path)

    if val_tokens is not None:
        final_val_loss, final_val_ppl = evaluate(
            model=model,
            dataset=val_tokens,
            batch_size=args.batch_size,
            context_length=args.context_length,
            device=device,
            max_eval_batches=args.max_eval_batches,
        )
        print(f"Final val_loss {final_val_loss:.4f} | val_ppl {final_val_ppl:.2f}")

    total_token_target = args.batch_size * args.total_iterations * args.context_length
    print(f"Total token processed: {total_token_processed} (target - {total_token_target})")

    logger.close()
    print("Training completed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CS336 Assignment 1 Training LLM")

    parser.add_argument("--train_data_path", type=str, required=True,
                        help="Path to the training dataset.")
    parser.add_argument("--val_data", type=str, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints",
                        help="Directory to save checkpoints.")
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Path to resume from.")

    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument("--experiment_name", type=str, default="experiment")
    parser.add_argument("--use_wandb", action="store_true")
    
    parser.add_argument("--vocab_size", type=int, default=10000,
                        help="Size of the vocabulary.")
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=1344)
    parser.add_argument("--context_length", type=int, default=256)

    parser.add_argument("--rope_theta", type=float, default=10000,
                        help="Theta for the RoPE.")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--total_iterations", type=int, default=100000,
                        help="Total number of iterations to train.")
    parser.add_argument("--warmup_iterations", type=int, default=1000,
                        help="Number of warmup iterations.")
    parser.add_argument("--lr_max", type=float, default=3e-4,
                        help="Maximum learning rate.")
    parser.add_argument("--lr_min", type=float, default=3e-5,
                        help="Minimum learning rate.")
    parser.add_argument("--beta1", type=float, default=0.9,
                        help="Beta1 for AdamW optimizer.")
    parser.add_argument("--beta2", type=float, default=0.999,
                        help="Beta2 for AdamW optimizer.")
    parser.add_argument("--eps", type=float, default=1e-8,
                        help="Epsilon for AdamW optimizer.")
    parser.add_argument("--weight_decay", type=float, default=0,
                        help="Weight decay for AdamW optimizer.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0,
                        help="Maximum gradient norm for clipping.")

    parser.add_argument("--log_every", type=int, default=100,
                        help="Number of iterations to log.")
    parser.add_argument("--save_every", type=int, default=10000,
                        help="Number of iterations to save a checkpoint.")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use for training.")
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--max_eval_batches", type=int, default=100)

    args = parser.parse_args()
    train(args)

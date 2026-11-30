import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from src.encoders import ConvEncoder
from src.losses import VICRegLoss
from src.models import JEPA
from src.predictors import ConvPredictor
from src.training import Trainer


class SyntheticWindows(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index)
        context = torch.randn(11, 4, 32, 32, generator=generator)
        return {
            "context": context,
            "target": context + 0.01,
            "physical_params": torch.zeros(2),
            "id": f"synthetic:{index}:0",
        }


def test_one_training_epoch_and_checkpoint(tmp_path):
    encoder = ConvEncoder(
        in_channels=11,
        dims=[4, 8, 16, 32, 32],
        num_res_blocks=[1, 1, 1, 1, 1],
        num_frames=4,
    )
    model = JEPA(encoder, ConvPredictor(encoder.output_dim))
    loader = DataLoader(SyntheticWindows(), batch_size=1)
    config = OmegaConf.create(
        {
            "train": {
                "lr": 1e-3,
                "weight_decay": 0.05,
                "batch_size": 1,
                "target_global_batch_size": 2,
                "num_epochs": 1,
                "max_steps": 1,
                "max_val_steps": 1,
                "lr_scheduler_warmup_epochs": 0,
                "min_lr": 1e-6,
                "save_every": 1,
                "run_name": "test",
            },
            "out_path": str(tmp_path),
        }
    )
    trainer = Trainer(
        model=model,
        objective=VICRegLoss(num_chunks=1),
        train_loader=loader,
        val_loader=loader,
        config=config,
        device="cpu",
    )

    history = trainer.fit()

    assert len(history) == 1
    assert trainer.global_step == 1
    assert torch.isfinite(torch.tensor(history[0]["train/loss"]))
    checkpoint = tmp_path / "test" / "best.pt"
    assert checkpoint.is_file()
    assert not list((tmp_path / "test").glob("epoch-*.pt"))

    resumed_encoder = ConvEncoder(
        in_channels=11,
        dims=[4, 8, 16, 32, 32],
        num_res_blocks=[1, 1, 1, 1, 1],
        num_frames=4,
    )
    resumed = Trainer(
        model=JEPA(resumed_encoder, ConvPredictor(resumed_encoder.output_dim)),
        objective=VICRegLoss(num_chunks=1),
        train_loader=loader,
        val_loader=loader,
        config=config,
        device="cpu",
        resume_from=checkpoint,
    )
    assert resumed.start_epoch == 1
    assert resumed.global_step == 1
    assert torch.isfinite(torch.tensor(resumed.best_val_loss))


def test_periodic_checkpoint_option_is_preserved(tmp_path):
    encoder = ConvEncoder(
        in_channels=11,
        dims=[4, 8, 16, 32, 32],
        num_res_blocks=[1, 1, 1, 1, 1],
        num_frames=4,
    )
    loader = DataLoader(SyntheticWindows(), batch_size=1)
    config = OmegaConf.create(
        {
            "train": {
                "lr": 1e-3,
                "weight_decay": 0.05,
                "batch_size": 1,
                "target_global_batch_size": 2,
                "num_epochs": 1,
                "max_steps": 1,
                "max_val_steps": 1,
                "lr_scheduler_warmup_epochs": 0,
                "min_lr": 1e-6,
                "save_best_only": False,
                "save_every": 1,
                "run_name": "periodic",
            },
            "out_path": str(tmp_path),
        }
    )
    trainer = Trainer(
        model=JEPA(encoder, ConvPredictor(encoder.output_dim)),
        objective=VICRegLoss(num_chunks=1),
        train_loader=loader,
        val_loader=loader,
        config=config,
        device="cpu",
    )

    trainer.fit()

    assert (tmp_path / "periodic" / "epoch-0001.pt").is_file()
    assert not (tmp_path / "periodic" / "best.pt").exists()

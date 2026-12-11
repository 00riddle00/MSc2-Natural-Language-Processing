# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Task 3, additional task: fine-tune the pretrained YourTTS model on Lithuanian.

Starts from the released YourTTS checkpoint and continues training on the EMO
dataset prepared by prepare_dataset.py (one speaker, one emotion). The
architecture, the character set and the audio settings of the released model
are kept, so that its weights load unchanged:

* Lithuanian letters missing from the YourTTS character set (č ė į š ų ž) are
  written with unused characters of that set (column 3 of the metadata, see
  prepare_dataset.py); the model learns their pronunciation during training.
* The recordings are resampled to 16 kHz, the sampling rate of the model.
* The language embedding of English is used, as in the zero-shot experiment,
  because the language table of the released model has no Lithuanian entry.

Usage:
    uv run python finetune.py               # full run (see EPOCHS)
    uv run python finetune.py --epochs 300  # e.g. overnight; Ctrl+C stops early
    uv run python finetune.py --continue    # resume a stopped run
    uv run python finetune.py --epochs 1    # quick smoke test

Outputs: training/<run>/ (checkpoints, config, TensorBoard logs),
         outputs/finetune.json (data and training parameters, run directory)
"""

import argparse
import json
import os
import shutil
from pathlib import Path

# Less fragmentation of GPU memory; must be set before torch is imported.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import librosa
import soundfile as sf
import torch
from trainer import Trainer, TrainerArgs
from TTS.bin.compute_embeddings import compute_embeddings
from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.models.vits import Vits
from TTS.utils.manage import ModelManager

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_NAME = "tts_models/multilingual/multi-dataset/your_tts"
SR = 16000  # sampling rate of YourTTS
LANGUAGE = "en"  # language embedding used for Lithuanian (no "lt" entry)

EPOCHS = 100
BATCH_SIZE = 12  # 16 ran out of memory on a 12 GB RTX 3060 shared with the desktop
LEARNING_RATE = 1e-4  # half of the original 2e-4: small data, pretrained weights
MAX_AUDIO_S = 12  # longer recordings are skipped by the data loader
CHECKPOINT_EVERY_EPOCHS = 3  # each checkpoint is ~1 GB (weights + optimizer state)

DATASET = Path("dataset")
DATASET_16K = Path("dataset_16k")
TRAINING = Path("training")
OUT = Path("outputs")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def resample_dataset():
    """Copy dataset/ to dataset_16k/ with all recordings resampled to 16 kHz."""
    (DATASET_16K / "wavs").mkdir(parents=True, exist_ok=True)
    for src in sorted((DATASET / "wavs").glob("*.wav")):
        dst = DATASET_16K / "wavs" / src.name
        if not dst.exists():
            y, _ = librosa.load(src, sr=SR, mono=True)
            sf.write(dst, y, SR, subtype="PCM_16")
    for meta in ("metadata_train.csv", "metadata_val.csv"):
        shutil.copy(DATASET / meta, DATASET_16K / meta)


def dataset_config():
    return BaseDatasetConfig(
        formatter="ljspeech",
        dataset_name="emo",
        path=str(DATASET_16K),
        meta_file_train="metadata_train.csv",
        meta_file_val="metadata_val.csv",
        language=LANGUAGE,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--continue",
        dest="resume",
        action="store_true",
        help="resume the run in outputs/finetune.json from its last checkpoint",
    )
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    model_path, config_path, _ = ModelManager().download_model(MODEL_NAME)
    model_dir = Path(config_path).parent
    se_model, se_config = model_dir / "model_se.pth", model_dir / "config_se.json"

    resample_dataset()

    # Speaker embeddings (d-vectors) of the training speaker, from the speaker
    # encoder of the released model.
    d_vectors = DATASET_16K / "speakers.pth"
    if not d_vectors.exists():
        ds = dataset_config()
        compute_embeddings(
            str(se_model),
            str(se_config),
            str(d_vectors),
            formatter_name=ds.formatter,
            dataset_name=ds.dataset_name,
            dataset_path=ds.path,
            meta_file_train=ds.meta_file_train,
            meta_file_val=ds.meta_file_val,
            disable_cuda=DEVICE == "cpu",
        )

    # Configuration of the released model, with the data and training settings
    # of this experiment.
    config = VitsConfig()
    config.load_json(str(config_path))
    config.output_path = str(TRAINING)
    config.run_name = "yourtts-lt-finetune"
    config.datasets = [dataset_config()]
    config.epochs = args.epochs
    config.batch_size = args.batch_size
    config.eval_batch_size = args.batch_size
    config.batch_group_size = 0
    config.lr_gen = LEARNING_RATE
    config.lr_disc = LEARNING_RATE
    config.num_loader_workers = 4
    config.num_eval_loader_workers = 2
    config.max_audio_len = SR * MAX_AUDIO_S
    config.mixed_precision = False
    config.use_weighted_sampler = False
    config.print_step = 25
    config.plot_step = 1000
    # A checkpoint every few epochs (only the latest is kept), so that a stopped
    # run can be resumed with --continue; the best model is saved separately.
    steps_per_epoch = -(
        -len(load_tts_samples(config, eval_split=True)[0]) // args.batch_size
    )
    config.save_step = CHECKPOINT_EVERY_EPOCHS * steps_per_epoch
    config.save_best_after = 0
    config.save_n_checkpoints = 1
    config.run_eval = True
    config.test_delay_epochs = 0
    config.dashboard_logger = "tensorboard"
    # No test sentences during training: with a single d-vector speaker, Coqui
    # TTS 0.28 looks up a speaker ID instead of the d-vector and fails. The
    # test sentence is synthesised after training by compare_finetuned.py.
    config.test_sentences = []

    for target in (config, config.model_args):
        target.d_vector_file = [str(d_vectors)]
        target.use_d_vector_file = True
        target.speakers_file = None
        target.language_ids_file = str(model_dir / "language_ids.json")
    config.model_args.speaker_encoder_model_path = str(se_model)
    config.model_args.speaker_encoder_config_path = str(se_config)

    train_samples, eval_samples = load_tts_samples(config, eval_split=True)
    model = Vits.init_from_config(config)  # also loads the speaker encoder

    if args.resume:
        run_dir = json.loads((OUT / "finetune.json").read_text())["run_dir"]
        trainer_args = TrainerArgs(continue_path=run_dir)
    else:
        trainer_args = TrainerArgs(restore_path=str(model_path))
    trainer = Trainer(
        trainer_args,
        config,
        output_path=str(TRAINING),
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
        parse_command_line_args=False,  # the options above are this script's own
    )
    # Written before training, so that compare_finetuned.py also works when the
    # run is stopped early with Ctrl+C (the best checkpoint is kept). The
    # number of completed epochs and the training time are read from the
    # TensorBoard log by compare_finetuned.py.
    previous = json.loads((OUT / "finetune.json").read_text()) if args.resume else {}
    info = {
        "train_samples": len(train_samples),
        "val_samples": len(eval_samples),
        "epochs_planned": trainer.config.epochs,
        "batch_size": args.batch_size,
        "learning_rate": LEARNING_RATE,
        "language_embedding": LANGUAGE,
        "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
        "run_dir": str(trainer.output_path),
        # Global step of the checkpoint each --continue resumed from; one entry
        # per resume, in the order of the run's TensorBoard event files.
        "resumed_from_steps": (
            previous.get("resumed_from_steps", [])
            + ([trainer.total_steps_done - 1] if args.resume else [])
        ),
    }
    (OUT / "finetune.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    trainer.fit()


if __name__ == "__main__":
    main()

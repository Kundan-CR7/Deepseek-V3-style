from config.config import Config


class PretrainConfig(Config):
    """The same 249.59M model, with a separate FineWeb-Edu training run."""

    def __init__(self):
        super().__init__()
        self.dataset_name = "HuggingFaceFW/fineweb-edu"
        self.dataset_config = "sample-10BT"
        self.data_dir = "data/fineweb_edu_gpt2_5b"
        self.output_dir = "runs/deepseek_250m_fineweb_5b_v1"

        # FineWeb-Edu has one source split. prepare_fineweb.py separates
        # documents into training/validation BEFORE making token sequences.
        self.train_split = "train"
        self.validation_split = "content_hash_holdout"
        self.validation_hash_modulus = 1000  # About 0.1% of documents.

        self.training_token_budget = 5_000_000_000
        tokens_per_update = (
            self.n_gpus * self.batch_size
            * self.gradient_accumulation_steps * self.max_seq_len
        )  # 2 GPUs * 1 sequence * 8 accumulation passes * 1024 = 16,384.
        self.max_steps = (
            self.training_token_budget + tokens_per_update - 1
        ) // tokens_per_update  # ceil(5B / 16,384) = 305,176 updates.

        # Round to complete updates, plus one token for the shifted target.
        # This provides a full first epoch without repeating the pilot data.
        self.train_token_limit = self.max_steps * tokens_per_update + 1
        self.validation_token_limit = 1_048_577  # 1024 full validation sequences.

        # One GLOBAL schedule across all sessions. Resume never restarts it.
        self.warmup_steps = 2000  # 32.77M tokens of warmup; an initial setting.
        self.learning_rate = 3e-4
        self.min_learning_rate = 3e-5
        self.log_every = 20
        self.eval_every = 1000
        self.eval_batches = 128  # 256 fixed sequences across the two GPUs.
        self.save_every = 500

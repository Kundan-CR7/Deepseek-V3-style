class Config:
    #Settings for 249,589,504-parameter next token language model
    def __init__(self):
        self.tokenizer_name = "openai-community/gpt2"
        self.vocab_size = 50_257
        self.dataset_name = "roneneldan/TinyStories"
        self.train_split = "train"
        self.validation_split = "validation"
        self.text_column = "text"
        self.data_dir = "data/tinystories_gpt2"
        
        #First pilot run only (testing if everythings works good):
        self.train_token_limit = 20_000_000
        self.validation_token_limit = 100_000
        
        #Model width and depth: 1 dense block followed by 8 MoE blocks
        self.d = 1024
        self.n_layers = 9
        self.n_dense_layers = 1
        self.max_seq_len = 1024   #RoPE adds no learned position parameters
        
        #MLA dimensions, using our existing notation
        self.n_h = 16
        self.d_h = 64            # n_h*d_h = d
        self.d_h_rope = 32
        self.d_c = 256           # Compressed KV width
        self.d_c_prime = 512     # Compressed query width
        self.rope_base = 10_000.0
        self.eps = 1e-6
        
        #MoE: each token uses 2 routed experts and 1 shared expert
        self.n_routed_experts = 8
        self.top_k = 2
        self.n_shared_experts = 1
        self.d_ff_moe = 512
        self.d_ff_dense = (self.top_k + self.n_shared_experts) * self.d_ff_moe
        self.route_scale = 1.0
        
        #Separate controls: alpha weights a loss; gamma updates router bias
        self.balance_alpha = 1e-4
        self.bias_update_speed = 1e-3
        
        #Requested GPU count; the future DDP trainer must verify it
        self.n_gpus = 2
        
        #Batch size is PER GPU, per forward/backward pass
        self.batch_size = 1
        self.gradient_accumulation_steps = 8
        
        #Initial pilot: count successful updates, not individual batches
        self.max_steps = 1_000
        self.warmup_steps = 50
        self.learning_rate = 3e-4
        self.min_learning_rate = 3e-5
        #Linear warmup, then cosine decay; implemented in the trainer
        
        #AdamW optimizer settings
        self.betas = (0.9, 0.95)
        self.weight_decay = 0.1
        self.grad_clip = 1.0        #Maximum gradient norm after unscaling 
        
        #CUDA FP16 will use autocast AND GradScaler in the training loop
        self.device = "cuda"
        self.precision = "fp16"
        self.seed = 42
        self.num_workers = 0
        
        #Intervals below are measured in successful optimizer updates
        self.log_every = 10
        self.eval_every = 100
        self.eval_batches = 32
        self.save_every = 100
        self.output_dir = "runs/deepseek_250m_d1024_v1"
        
    def model_arguments(self):
        #Return only the named arguments accepted by DeepSeekModel
        return {
            "vocab_size": self.vocab_size,
            "d": self.d,
            "n_layers": self.n_layers,
            "n_dense_layers": self.n_dense_layers,
            "d_c": self.d_c,
            "d_c_prime": self.d_c_prime,
            "n_h": self.n_h,
            "d_h": self.d_h,
            "d_h_rope": self.d_h_rope,
            "d_ff_dense": self.d_ff_dense,
            "d_ff_moe": self.d_ff_moe,
            "n_routed_experts": self.n_routed_experts,
            "top_k": self.top_k,
            "n_shared_experts": self.n_shared_experts,
            "route_scale": self.route_scale,
            "rope_base": self.rope_base,
            "eps": self.eps,
            "max_seq_len": self.max_seq_len,
        }
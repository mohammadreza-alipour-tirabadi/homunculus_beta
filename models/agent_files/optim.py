import torch
import inspect
class agent_optim:
   
    @torch.no_grad()
    def update_ema(self):
        model_state = self.wm.state_dict()
        #print(self.shadow)
        for name, param in model_state.items():
            if name in self.shadow:
                if self.shadow[name].device != param.device:
                    self.shadow[name] = self.shadow[name].to(param.device)
                
                (self.shadow[name].to(torch.float)).mul_(self.decay).add_(param.data, alpha=1 - self.decay)
    def configure_optimizers(self, weight_decay=0.01, learning_rate=1e-4, betas=(0.9,0.95), device_type="cuda",
                              lr_a=None, lr_b=None):

        lr_a = lr_a if lr_a is not None else 1e-4
        lr_b = lr_b if lr_b is not None else 1e-4
    
        param_dict = {}
        for prefix, model in (('a', self.wm), ('b', self.action_gen)):
            for pn, p in model.named_parameters():
                param_dict[f"{prefix}.{pn}"] = p
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
    
        decay_a   = [p for n, p in param_dict.items() if n.startswith('a.') and p.dim() >= 2]
        nodecay_a = [p for n, p in param_dict.items() if n.startswith('a.') and p.dim() < 2]
        decay_b   = [p for n, p in param_dict.items() if n.startswith('b.') and p.dim() >= 2]
        nodecay_b = [p for n, p in param_dict.items() if n.startswith('b.') and p.dim() < 2]
    
        optim_groups = [
            {'params': decay_a,   'weight_decay': weight_decay, 'lr': lr_a},
            {'params': nodecay_a, 'weight_decay': 0.0,          'lr': lr_a},
            {'params': decay_b,   'weight_decay': weight_decay, 'lr': lr_b},
            {'params': nodecay_b, 'weight_decay': 0.0,          'lr': lr_b},
        ]
    
        for name, params in zip(
            ['decay(A)', 'nodecay(A)', 'decay(B)', 'nodecay(B)'],
            [decay_a, nodecay_a, decay_b, nodecay_b]
        ):
            n_params = sum(p.numel() for p in params)
            print(f"{name}: {len(params)} tensors, {n_params:,} parameters")
    
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
    
        self.optimizer = torch.optim.AdamW(optim_groups, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")
        import math

        total_steps = self.total_step_count

        # Group A: linear decay to plateau, then hold
        wm_initial_lr = lr_a
        wm_plateau_lr = 8e-5
        wm_plateau_steps = max(1, int(total_steps * 0.15))
        
        wm_plateau_factor = wm_plateau_lr / wm_initial_lr
        
        def lr_lambda_a(step):
            if step < wm_plateau_steps:
                progress = step / max(1, wm_plateau_steps - 1)
                return 1.0 - (1.0 - wm_plateau_factor) * progress
            return wm_plateau_factor
        
        
        # Group B: cosine decay from 2e-4 to 8e-5
        action_initial_lr = lr_b
        action_min_lr = 8e-5
        action_min_factor = action_min_lr / action_initial_lr
        
        def lr_lambda_b(step):
            progress = min(step / total_steps, 1.0)
            return action_min_factor + (1.0 - action_min_factor) * (
                1.0 + math.cos(math.pi * progress)
            ) / 2.0
        
        
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=[
                lr_lambda_a,
                lr_lambda_a,
                lr_lambda_b,
                lr_lambda_b,
            ],
        )
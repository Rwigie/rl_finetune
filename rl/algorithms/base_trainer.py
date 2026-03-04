from abc import ABC, abstractmethod

class BaseTrainer(ABC):
    def __init__(
            self, 
            env, 
            policies:dict,
            eval_env=None,
            value_fn=None,
            optimizer=None,
            scheduler=None,
            value_optimizer=None,
            config=None,
            device='cpu',

        ):
        self.env = env
        self.eval_env = eval_env
        self.policies = policies
        self.value_fn = value_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.value_optimizer = value_optimizer
        self.config = config
        self.device = device

        self.global_step = 0
        self.global_iter = 0

    @abstractmethod
    def collect_rollouts(self):
        raise NotImplementedError
    
    @abstractmethod
    def update(self):
        raise NotImplementedError
    
    def train(self):
        num_iterations = self.config.num_iterations

        for iteration in range(num_iterations):
            self.global_iter = iteration
            rollout_info = self.collect_rollouts()
            update_info = self.update()
            if getattr(self.config, "log", False):
                log_interval = getattr(self.config, "log_interval", 1)
                if iteration % log_interval == 0:
                    self.log(rollout_info, update_info)
                
    def log(self, rollout_info, update_info):
        pass

    def save_checkpoint(self, filepath):
        pass

    def load_checkpoint(self, filepath):
        pass
    
    def evaluate(self):
        pass
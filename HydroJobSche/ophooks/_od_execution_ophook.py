import torch
from . import BaseOpHook
import time

class ExecutionOpHook(BaseOpHook):
    def __init__(self):
        super().__init__()
        self.state = 1

    def sleep_while_paused(self):
        while self.state == 0:
            time.sleep(0.001)

    def pre_fwd_exec(self, module: torch.nn.Module, *args):
        self.sleep_while_paused()
        # print(f'FWD PRE {module.__class__.__name__}')

    def post_fwd_exec(self, module: torch.nn.Module, *args):
        self.sleep_while_paused()
        # print(f'FWD POST {module.__class__.__name__}')

    def pre_bwd_exec(self, module: torch.nn.Module, input, output):
        self.sleep_while_paused()
        # print(f'BWD PRE {module.__class__.__name__}')

    def post_bwd_exec(self, module: torch.nn.Module, input):
        self.sleep_while_paused()
        # print(f'BWD POST {module.__class__.__name__}')
    
    def pre_iter(self):
        pass

    def post_iter(self):
        print(f'post_iter')

    def pause(self):
        print("ExecutionOpHook: pause")
        self.state = 0
    
    def resume(self):
        print("ExecutionOpHook: resume")
        self.state = 1

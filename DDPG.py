import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import random
import rl_utils
import tool_functions

# 三层全连接网络
class TwoLayerFC(torch.nn.Module):
    def __init__(self, num_in, num_out, hidden_dim):
        super().__init__()
        self.fc1 = torch.nn.Linear(num_in, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = torch.nn.Linear(hidden_dim, num_out)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class DDPG:
    ''' DDPG算法 '''

    def __init__(self, state_dim, action_dim, critic_input_dim, hidden_dim,
                 actor_lr, critic_lr, device, flag, agt_i):
        # 训练使用
        if flag:
            self.actor = TwoLayerFC(state_dim, action_dim, hidden_dim).to(device)
            self.target_actor = TwoLayerFC(state_dim, action_dim, hidden_dim).to(device)

            self.critic = TwoLayerFC(critic_input_dim, 1, hidden_dim).to(device)
            self.target_critic = TwoLayerFC(critic_input_dim, 1, hidden_dim).to(device)

            self.target_critic.load_state_dict(self.critic.state_dict())
            self.target_actor.load_state_dict(self.actor.state_dict())

            self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
            self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        # 测试使用
        else:
            self.actor = TwoLayerFC(state_dim, action_dim, hidden_dim).to(device)
            self.critic = TwoLayerFC(critic_input_dim, 1, hidden_dim).to(device)
            self.actor.load_state_dict(torch.load('./model/agent49999_actor%d.pth' % agt_i))
            self.critic.load_state_dict(torch.load('./model/agent49999_critic%d.pth' % agt_i))

    # 做动作
    def take_action(self, state, explore=False):
        action = self.actor(state)
        # 采样
        if explore:
            action = tool_functions.gumbel_softmax(action)
        else:
            action = tool_functions.onehot_from_logits(action)
        return action.detach().cpu().numpy()[0]

    # 更新目标网络参数
    def soft_update(self, net, target_net, tau):
        for param_target, param in zip(target_net.parameters(), net.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - tau) + param.data * tau)

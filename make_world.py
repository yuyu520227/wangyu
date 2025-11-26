from environment import Agent, World, Entity, Target
import numpy as np
import math
import sympy
from multiagent.scenario import BaseScenario
"""创造实体存在的世界"""


class MakeWorld(BaseScenario):




    def make_world(self):
        world = World()
        # 智能体的数量
        num_agents = 6
        # 目标的数量
        num_targets = 1
        world.num_agents = num_agents
        world.num_targets = num_targets
        # 添加智能体
        world.agents = [Agent() for i in range(num_agents)]
        for i, agent in enumerate(world.agents):
            agent.name = "agent %d" % i
            agent.collide = True
            agent.size = 0.0110
            agent.color = []
            agent.movable = True
            # agent.em = np.random.uniform(0, 100, 2)
        # 添加目标
        world.targets = [Target() for i in range(num_targets)]
        for i, target in enumerate(world.targets):
            target.name = "target %d" % i
            target.size = 0.0110
            target.color = []
            target.movable = True
        self.rest_world(world)
        return world

    # 重置世界中智能体和目标的位置与速度
    def rest_world(self, world):
        for i in range(0, world.num_agents):
            world.agents[i].color = np.array([0.35, 0.35, 0.85])
        for i in range(0, world.num_targets):
            world.targets[i].color = np.array([0.85, 0.35, 0.35])
        # 设置跟踪目标
        goal = [world.targets]
        for agent in world.agents:
            agent.goal = goal
            # agent.state.p_pos = np.array([0.0,0.0])
            agent.state.p_pos = np.random.uniform(-0.5,-0.6,2)
            agent.state.p_vel = np.zeros(2)
            agent.state.p_w = np.zeros(1)

        for target in world.targets:
            target.state.p_pos = np.array([-0.5,-0.5])
            target.state.p_vel = np.array([0.01,0.01])
            target.state.p_w = np.zeros(1)

    def get_agents(self, world):
        return [agent for agent in range(world.agents)]

    def get_target(self, world):
        return [target for target in range(world.targets)]

    def agent_reward(self, agent, world):
        pass

    # 获取世界中智能体之间的相对位置:

    def observation(self, agent, world):
        # 记录他们之间的位置关系
        entity_pos = []
        for entity in world.targets:
            entity_pos.append(entity.state.p_pos - agent.state.p_pos)

        other_pos = []
        for other in world.agents:
            if other is agent:
                continue
            other_pos.append(other.state.p_pos - agent.state.p_pos)
        return np.concatenate(entity_pos + other_pos)

    def reward(self, agent,world):
        # 计算奖励
        d = []
        entity_pos = self.observation(agent,world)
        # agents = world.get_agents()
        d_target_min = 0.015
        d_auv_min = 0.015
        w = 2
        d.append(math.sqrt( entity_pos[0]**2 + entity_pos[1]**2))
        d.append(math.sqrt( entity_pos[2]**2 + entity_pos[3]**2))

        if d[0] > d_target_min:
            pos_rew = -d[0]
        else:
            pos_rew = w * d[0] - (w + 1) * d_target_min

        if d[1] < d_auv_min:
            col_rew = d[1] - d_auv_min
        else:
            col_rew = -d[1]

        return 0.8*pos_rew + 0.2*col_rew
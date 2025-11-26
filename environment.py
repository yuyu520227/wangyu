"""实现强化学习编程中的环境，实体"""
import numpy as np

"""实现实体类，包括移动和不可移动实体"""

class Entity(object):
    def __init__(self):
        self.name = ''
        # 实体大小
        self.size = 0.001
        # 实体是否可移动
        self.movable = False
        # 实体之间是否防止碰撞
        self.collide = True
        self.color = None
        # 设置实体间的速度和角速度
        self.max_speed = 0.02
        self.max_angular_speed = None
        self.state = EntityState()


"""实体的状态"""

class EntityState(object):
    def __init__(self):
        # 实体位置
        self.p_pos = None
        # 实体速度
        self.p_vel = None
        # 实体角速度
        self.p_w = None

"""定义可移动的智能体"""

class Agent(Entity):
    def __init__(self):
        super(Agent, self).__init__()
        #可移动但是不能交流
        self.movable = True
        self.silent = False
        #控制智能体的范围
        self.u_range = 10.0
        #智能体的状态
        self.state = AgentState()
        #智能体的动作
        self.action = Action()
        #每个智能体的回波强度
        self.em = None
        self.u_noise = None
        self.initial_mass = 1.0


    @property
    def mass(self):
        return self.initial_mass

"""定义可移动智能体的状态"""
class AgentState(EntityState):
    def __init__(self):
        super(AgentState, self).__init__()
        #智能体间是否可以通信
        self.p_com = False

"""定义智能体的动作"""

class Action(object):
    def __init__(self):
        #智能体间的物理动作
        self.act_u = None
        #智能体间的通信动作
        self.act_c = None

"""定义地标或障碍物"""
class Landmark(Entity):
    def __init__(self):
        super(Landmark, self).__init__()



"""定义目标"""
class Target(Entity):
    def __init__(self):
        super(Target, self).__init__()
        self.movable = True
        self.state = TargetState



class TargetState(EntityState):
    def __init__(self):
        super(TargetState, self).__init__()
        self.p_vel = None



"""定义多智能体世界"""
class World(object):
    def __init__(self):
        #世界中的智能体和障碍物
        self.agents = []
        self.landmarks = []
        self.targets = []
        #位置维度
        self.dim_p = 2
        #仿真步长
        self.dt = 0.1
        # 阻尼
        self.damping = 0.25
        # 通信参数
        self.contact_force = 1e+2
        self.contact_margin = 1e-3
    #返回所有实体
    @property
    def entities(self):
        return self.agents + self.landmarks +self.targets

    # 根据动作更新世界，主要体现在位置更新
    def step(self):

        p_force = [None] * len(self.agents)
        # 考虑噪声
        p_force = self.apply_action_force(p_force)
        # 环境因素
        p_force = self.apply_environment_force(p_force)
        # 更新位置
        self.integrate_state(p_force)
        # update agent state
        # for agent in self.agents:
        #     agent.em = np.random.uniform(0,100,2)

    # 噪声
    def apply_action_force(self, p_force):
        for i,agent in enumerate(self.agents):
            if agent.movable:
                noise = np.random.randn(*agent.action.u.shape) * agent.u_noise if agent.u_noise else 0.0
                p_force[i] = agent.action.u + noise
        return p_force

    # 离散动作的物理力
    def apply_environment_force(self, p_force):
        # 碰撞
        for a,entity_a in enumerate(self.agents):
            for b,entity_b in enumerate(self.agents):
                if(b <= a): continue
                [f_a, f_b] = self.get_collision_force(entity_a, entity_b)
                if(f_a is not None):
                    if(p_force[a] is None): p_force[a] = 0.0
                    p_force[a] = f_a + p_force[a]
                if(f_b is not None):
                    if(p_force[b] is None): p_force[b] = 0.0
                    p_force[b] = f_b + p_force[b]
        return p_force

    # 更新状态
    def integrate_state(self, p_force):
        for i,entity in enumerate(self.agents):
            if not entity.movable: continue
            entity.state.p_vel = entity.state.p_vel * (1 - self.damping)
            if p_force[i] is not None:
                entity.state.p_vel += (p_force[i] / entity.mass) * self.dt
            if entity.max_speed is not None:
                speed = np.sqrt(np.square(entity.state.p_vel[0]) + np.square(entity.state.p_vel[1]))
                if speed > entity.max_speed:
                    entity.state.p_vel = entity.state.p_vel / np.sqrt(np.square(entity.state.p_vel[0]) +
                                                                  np.square(entity.state.p_vel[1])) * entity.max_speed
            entity.state.p_pos += entity.state.p_vel * self.dt
        self.targets[0].state.p_pos +=self.targets[0].state.p_vel * self.dt

    # 考虑实体间的碰撞
    def get_collision_force(self, entity_a, entity_b):
        if (not entity_a.collide) or (not entity_b.collide):
            return [None, None] # not a collider
        if (entity_a is entity_b):
            return [None, None] # don't collide against itself
        # compute actual distance between entities
        delta_pos = entity_a.state.p_pos - entity_b.state.p_pos
        dist = np.sqrt(np.sum(np.square(delta_pos)))
        # minimum allowable distance
        dist_min = entity_a.size + entity_b.size
        # softmax penetration
        k = self.contact_margin
        penetration = np.logaddexp(0, -(dist - dist_min)/k)*k
        force = self.contact_force * delta_pos / dist * penetration
        force_a = +force if entity_a.movable else None
        force_b = -force if entity_b.movable else None
        return [force_a, force_b]
#!/usr/bin/env python3
"""
minimal_memrl_runner.py v2
修复 Q 值不增长问题：
- 提高学习率 alpha=0.5
- epsilon 随训练衰减（从 0.5 → 0.05）
- 奖励缩放：终局 reward 放大到标准 [-1, +1]
- 增加学习过程打印，肉眼可见 Q 值在涨
"""

import json
import random
from collections import defaultdict


class SimpleMemRLAgent:
    def __init__(self, agent_id: int, epsilon: float = 0.5, alpha: float = 0.5, gamma: float = 0.9):
        self.agent_id = agent_id
        self.epsilon_start = epsilon
        self.epsilon = epsilon
        self.alpha = alpha          # 学习率提高：0.1 → 0.5
        self.gamma = gamma
        self.q_table = defaultdict(float)
        self.short_term_memory = []

    def update_epsilon(self, episode: int, total: int):
        """epsilon 衰减：前期多探索，后期多利用"""
        self.epsilon = max(0.05, self.epsilon_start * (1 - episode / total))

    def choose_action(self, state: str, legal_actions: dict) -> int:
        if not legal_actions:
            raise ValueError("没有合法动作")

        action_ids = list(legal_actions.keys())

        if random.random() < self.epsilon:
            return random.choice(action_ids)

        # 选 Q 值最高的动作
        best_action = max(action_ids, key=lambda a: self.q_table[(state, a)])
        # 如果全是 0（没见过），随机选
        return best_action if self.q_table[(state, best_action)] != 0.0 else random.choice(action_ids)

    def learn(self, state: str, action: int, reward: float, next_state: str,
              next_legal_actions: dict, done: bool, u_soc: float = 0.0):
        """
        Q-learning + 社会效用加权
        关键修复：奖励缩放，让非零 reward 更明显
        """
        # 奖励缩放：把 TicTacToe 的微小 reward 放大到 [-1, +1] 范围
        scaled_reward = reward * 10.0  # 0.1 → 1.0

        # memRL：个体效用 + 社会效用加权
        ind_weight = 0.7
        soc_weight = 0.3
        combined_reward = ind_weight * scaled_reward + soc_weight * (u_soc * 10.0)

        current_q = self.q_table[(state, action)]

        if done or not next_legal_actions:
            target = combined_reward
        else:
            future_q = max(
                (self.q_table[(next_state, a)] for a in next_legal_actions),
                default=0.0
            )
            target = combined_reward + self.gamma * future_q

        new_q = current_q + self.alpha * (target - current_q)
        self.q_table[(state, action)] = new_q

        return new_q  # 返回更新后的 Q 值，用于打印


class MemRLBuffer:
    def __init__(self):
        self.experiences = []

    def add(self, exp: dict):
        self.experiences.append(exp)

    def save(self, filepath: str):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.experiences, f, ensure_ascii=False, indent=2)
        print(f"[Buffer] 已保存 {len(self.experiences)} 条经验到 {filepath}")

    def __len__(self):
        return len(self.experiences)


class MemRLRunner:
    def __init__(self, num_episodes: int = 100, seed: int = 42):
        self.num_episodes = num_episodes
        self.seed = seed
        self.buffer = MemRLBuffer()
        self.agent = SimpleMemRLAgent(agent_id=0, epsilon=0.5, alpha=0.5)
        random.seed(seed)

        self.wins = 0
        self.losses = 0
        self.draws = 0

    def run(self):
        from roll.agentic.env.tictactoe.env import TicTacToe

        for ep in range(self.num_episodes):
            env = TicTacToe()
            obs, _ = env.reset()
            current_player = env.current_player

            done = False
            step_count = 0
            episode_reward = 0.0
            episode_q_changes = []  # 记录本局 Q 值变化

            # 衰减 epsilon
            self.agent.update_epsilon(ep, self.num_episodes)

            while not done:
                legal_actions = obs.get('legal_actions', {})
                state = obs['observation']

                if current_player == self.agent.agent_id:
                    action_id = self.agent.choose_action(state, legal_actions)
                else:
                    action_id = random.choice(list(legal_actions.keys()))

                results = env.step(action_id)

                for result in results:
                    player = result['current_player']
                    reward = result['rewards'][player]
                    team_reward = sum(result['rewards'])
                    done_flag = result['done']

                    if player == self.agent.agent_id:
                        episode_reward += reward

                        next_state = result['observation']
                        next_legal = result.get('legal_actions', {})

                        # === 核心：把游戏反馈接上去 ===
                        new_q = self.agent.learn(
                            state=state,
                            action=action_id,
                            reward=reward,
                            next_state=next_state,
                            next_legal_actions=next_legal,
                            done=done_flag,
                            u_soc=team_reward
                        )
                        episode_q_changes.append(new_q)

                    exp = {
                        "episode": ep,
                        "step": step_count,
                        "state": result['observation'],
                        "action": result['action'],
                        "reward": reward,
                        "partner_id": 1 - player,
                        "team_reward": team_reward,
                        "u_ind": reward,
                        "u_soc": team_reward,
                        "current_player": player,
                        "done": done_flag,
                    }
                    self.buffer.add(exp)
                    step_count += 1

                    if done_flag:
                        done = True
                        if reward > 0:
                            self.wins += 1
                        elif reward < 0:
                            self.losses += 1
                        else:
                            self.draws += 1

                if not done and results:
                    last = results[-1]
                    obs = {
                        'observation': last['observation'],
                        'legal_actions': last.get('legal_actions', {}),
                    }
                    current_player = last.get('next_player', 0)

                if step_count > 1000:
                    done = True

            # 每 10 局打印详细学习进度
            if (ep + 1) % 10 == 0:
                avg_q = sum(episode_q_changes) / len(episode_q_changes) if episode_q_changes else 0
                max_q = max(episode_q_changes) if episode_q_changes else 0
                print(f"[Episode {ep + 1:3d}] ε={self.agent.epsilon:.2f} | "
                      f"胜:{self.wins} 负:{self.losses} 平:{self.draws} | "
                      f"本局平均Q:{avg_q:+.3f} 最大Q:{max_q:+.3f} | "
                      f"Q表:{len(self.agent.q_table)}")

        self.buffer.save("memrl_experiences.json")
        print(f"\n[Runner] 完成！{self.num_episodes} 局 | "
              f"最终胜率: {self.wins}/{self.num_episodes} | "
              f"Q表条目:{len(self.agent.q_table)} | 经验:{len(self.buffer)} 条")

        print("\n=== Agent 学到的 Top 10 高价值 (state, action) ===")
        top_q = sorted(self.agent.q_table.items(), key=lambda x: x[1], reverse=True)[:10]
        for (state, action), q in top_q:
            print(f"  Q={q:+.3f} | 局面: {state.replace(chr(10), '/')} | 动作: {action}")


if __name__ == "__main__":
    runner = MemRLRunner(num_episodes=100, seed=42)
    runner.run()
#!/usr/bin/env python3
"""
minimal_memrl_runner.py
简单 memRL 方式 + 社会效用显著性检验
维护 5 张 Q 表（全局 + partner + role + team + pop），
训练后做统计检验，验证记忆价值是否真的是社会性的。
"""

import json
import random
from collections import defaultdict
from scipy import stats


class SimpleMemRLAgent:
    def __init__(self, agent_id: int, epsilon: float = 0.5, alpha: float = 0.5, gamma: float = 0.9):
        self.agent_id = agent_id
        self.epsilon_start = epsilon
        self.epsilon = epsilon
        self.alpha = alpha          # 学习率 0.5，让 Q 值肉眼可见增长
        self.gamma = gamma

        # 5 张 Q 表
        self.q_global = defaultdict(float)   # (state, action)
        self.q_partner = defaultdict(float)  # (state, action, partner_type)
        self.q_role = defaultdict(float)     # (state, action, role)
        self.q_team = defaultdict(float)   # (state, action, team_size)
        self.q_pop = defaultdict(float)      # (state, action, pop_id)

    def update_epsilon(self, episode: int, total: int):
        """epsilon 衰减：前期多探索，后期多利用"""
        self.epsilon = max(0.05, self.epsilon_start * (1 - episode / total))

    def choose_action(self, state: str, legal_actions: dict) -> int:
        if not legal_actions:
            raise ValueError("没有合法动作")

        action_ids = list(legal_actions.keys())

        if random.random() < self.epsilon:
            return random.choice(action_ids)

        # 选全局 Q 值最高的动作（训练阶段用全局，测试阶段可切换条件表）
        best_action = None
        best_q = -float('inf')
        for a in action_ids:
            q = self.q_global.get((state, a), 0.0)
            if q > best_q:
                best_q = q
                best_action = a

        return best_action if best_q != 0.0 else random.choice(action_ids)

    def _update_q(self, q_table, key, reward, next_state, next_legal_actions, done, u_soc=0.0):
        """标准 Q-learning 更新，支持社会效用加权"""
        # 奖励缩放：TicTacToe 原始 reward 极小，放大 10 倍
        scaled_reward = reward * 10.0
        scaled_u_soc = u_soc * 10.0

        # memRL 核心：个体效用 + 社会效用加权
        ind_weight = 0.7
        soc_weight = 0.3
        combined_reward = ind_weight * scaled_reward + soc_weight * scaled_u_soc

        current_q = q_table[key]

        if done or not next_legal_actions:
            target = combined_reward
        else:
            future_q = max(
                (q_table.get((next_state, a), 0.0) for a in next_legal_actions),
                default=0.0
            )
            target = combined_reward + self.gamma * future_q

        new_q = current_q + self.alpha * (target - current_q)
        q_table[key] = new_q
        return new_q

    def learn(self, state, action, reward, next_state, next_legal_actions, done,
              partner_type=0, role=0, team_size=2, pop_id=0, u_soc=0.0):
        """同时更新 5 张 Q 表（全局 + 4 种社会条件）"""
        # 1. 全局更新（基线），并返回新 Q 值用于打印
        new_q = self._update_q(self.q_global, (state, action), reward, next_state, next_legal_actions, done, u_soc)

        # 2. 社会条件更新
        self._update_q(self.q_partner, (state, action, partner_type), reward, next_state, next_legal_actions, done, u_soc)
        self._update_q(self.q_role,    (state, action, role),        reward, next_state, next_legal_actions, done, u_soc)
        self._update_q(self.q_team,    (state, action, team_size),   reward, next_state, next_legal_actions, done, u_soc)
        self._update_q(self.q_pop,     (state, action, pop_id),       reward, next_state, next_legal_actions, done, u_soc)

        return new_q  # ← 加这一行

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
    def __init__(self, num_episodes: int = 200, seed: int = 42):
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

            # === TicTacToe 条件设置 ===
            # role: Agent 固定为 Player 0（先手 X），role=0
            # partner: 内置 opponent 固定为随机弱对手，partner_type=0
            # team_size: 2
            # pop_id: 前 100 局 pop=0（训练），后 100 局 pop=1（测试分布）
            role = 0
            partner_type = 0
            team_size = 2
            pop_id = 0 if ep < 100 else 1

            done = False
            step_count = 0
            episode_reward = 0.0
            episode_q_changes = []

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

                        # === 核心：把游戏反馈 + 社会条件接上去 ===
                        new_q = self.agent.learn(
                            state=state,
                            action=action_id,
                            reward=reward,
                            next_state=next_state,
                            next_legal_actions=next_legal,
                            done=done_flag,
                            partner_type=partner_type,
                            role=role,
                            team_size=team_size,
                            pop_id=pop_id,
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
                        "pop_id": pop_id,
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

            if (ep + 1) % 50 == 0:
                avg_q = sum(episode_q_changes) / len(episode_q_changes) if episode_q_changes else 0
                max_q = max(episode_q_changes) if episode_q_changes else 0
                print(f"[Episode {ep + 1:3d}] ε={self.agent.epsilon:.2f} | "
                      f"胜:{self.wins} 负:{self.losses} 平:{self.draws} | "
                      f"平均Q:{avg_q:+.3f} 最大Q:{max_q:+.3f} | "
                      f"全局Q:{len(self.agent.q_global)} 条件Q:{len(self.agent.q_partner)}")

        self.buffer.save("memrl_experiences.json")
        print(f"\n[Runner] 训练完成！{self.num_episodes} 局 | "
              f"胜:{self.wins} 负:{self.losses} 平:{self.draws} | "
              f"全局Q:{len(self.agent.q_global)} | 经验:{len(self.buffer)} 条")

        # === 统计检验 ===
        self._statistical_test()

    def _statistical_test(self):
        """检验：条件化 Q 表是否显著优于全局 Q 表"""
        print("\n" + "=" * 60)
        print("社会效用显著性检验")
        print("=" * 60)

        # 1. 找全局和 partner 条件中共享的 (state, action)
        shared_keys = []
        global_vals = []
        partner_vals = []

        for key, g_q in self.agent.q_global.items():
            state, action = key
            p_key = (state, action, 0)  # partner_type=0
            if p_key in self.agent.q_partner:
                shared_keys.append(key)
                global_vals.append(g_q)
                partner_vals.append(self.agent.q_partner[p_key])

        if len(shared_keys) < 10:
            print(f"共享记忆太少 ({len(shared_keys)} 条)，无法做显著性检验")
            print("建议：增加训练局数或切换到 Hanabi（社会交互更丰富）")
            print("=" * 60)
            return

        # 2. t-test：全局 Q vs Partner 条件 Q
        t_stat, p_value = stats.ttest_rel(global_vals, partner_vals)

        print(f"共享记忆数: {len(shared_keys)}")
        print(f"全局 Q 均值: {sum(global_vals)/len(global_vals):+.4f}")
        print(f"Partner Q 均值: {sum(partner_vals)/len(partner_vals):+.4f}")
        print(f"t-statistic: {t_stat:.4f}")
        print(f"p-value: {p_value:.4f}")

        if p_value < 0.05:
            print("✅ Partner-conditioned utility 显著存在 (p < 0.05)")
            print("   记忆价值确实是社会性的，不是单纯语义相似")
        else:
            print("❌ Partner-conditioned utility 不显著 (p >= 0.05)")
            print("   可能原因:")
            print("   1. TicTacToe 内置 opponent 行为单一，partner 差异不足")
            print("   2. 训练样本不够（建议增加到 500+ 局）")
            print("   3. 建议切换到 Hanabi 验证（多人协作，partner 差异更明显）")

        # 3. Population-conditioned 检验（pop=0 vs pop=1）
        pop0_qs = [self.agent.q_pop[(s, a, 0)] for (s, a) in shared_keys if (s, a, 0) in self.agent.q_pop]
        pop1_qs = [self.agent.q_pop[(s, a, 1)] for (s, a) in shared_keys if (s, a, 1) in self.agent.q_pop]

        if len(pop0_qs) > 5 and len(pop1_qs) > 5:
            t2, p2 = stats.ttest_ind(pop0_qs, pop1_qs)
            print(f"\nPopulation-conditioned:")
            print(f"  Train(pop=0) Q 均值: {sum(pop0_qs)/len(pop0_qs):+.4f}")
            print(f"  Test(pop=1) Q 均值: {sum(pop1_qs)/len(pop1_qs):+.4f}")
            print(f"  p-value: {p2:.4f}")
            if p2 < 0.05:
                print("  ✅ Population-conditioned utility 显著")
            else:
                print("  ❌ Population-conditioned utility 不显著")

        print("=" * 60)


if __name__ == "__main__":
    runner = MemRLRunner(num_episodes=200, seed=42)
    runner.run()
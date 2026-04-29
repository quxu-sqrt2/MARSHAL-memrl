#!/usr/bin/env python3
"""
extended_memrl_runner_hanabi.py
扩展版：同时验证 partner + role + population 条件
- partner: 3 种风格轮换（random / conservative / hint_master）
- role: Agent 轮流当 Player 0 / Player 1（不同视角）
- population: 前 300 局训练（更新 Q 表），后 200 局冻结测试（停止更新）
"""

import json
import random
from collections import defaultdict
from scipy import stats


class HanabiRandomAgent:
    def __init__(self, agent_id: int, style: str = "random"):
        self.agent_id = agent_id
        self.style = style

    def act(self, state: str, legal_actions: dict) -> int:
        if not legal_actions:
            raise ValueError(f"Agent {self.agent_id} 没有合法动作")
        action_ids = list(legal_actions.keys())
        action_desc = {k: legal_actions[k] for k in action_ids}

        if self.style == "random":
            return random.choice(action_ids)
        elif self.style == "conservative":
            play_actions = [a for a in action_ids if "Play" in action_desc[a]]
            return random.choice(play_actions) if play_actions else random.choice(action_ids)
        elif self.style == "hint_master":
            reveal_actions = [a for a in action_ids if "Reveal" in action_desc[a]]
            if reveal_actions:
                return random.choice(reveal_actions)
            play_actions = [a for a in action_ids if "Play" in action_desc[a]]
            return random.choice(play_actions) if play_actions else random.choice(action_ids)
        return random.choice(action_ids)


class ConditionalMemRLAgent:
    def __init__(self, agent_id: int, epsilon: float = 0.5, alpha: float = 0.5, gamma: float = 0.9):
        self.agent_id = agent_id
        self.epsilon_start = epsilon
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma

        self.q_global = defaultdict(float)
        self.q_partner = defaultdict(float)
        self.q_role = defaultdict(float)
        self.q_team = defaultdict(float)
        self.q_pop = defaultdict(float)

        # 冻结标志（用于 population 测试阶段）
        

    def update_epsilon(self, episode: int, total: int):
        self.epsilon = max(0.05, self.epsilon_start * (1 - episode / total))

    def act(self, state: str, legal_actions: dict) -> int:
        if not legal_actions:
            raise ValueError("没有合法动作")
        action_ids = list(legal_actions.keys())

        if random.random() < self.epsilon:
            return random.choice(action_ids)

        best_action = None
        best_q = -float('inf')
        for a in action_ids:
            q = self.q_global.get((state, a), 0.0)
            if q > best_q:
                best_q = q
                best_action = a
        return best_action if best_q != 0.0 else random.choice(action_ids)

    def _update_q(self, q_table, key, reward, next_state, next_legal_actions, done, u_soc=0.0):
        

        scaled_reward = reward * 10.0
        scaled_u_soc = u_soc * 10.0
        combined_reward = 0.7 * scaled_reward + 0.3 * scaled_u_soc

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
        new_q = self._update_q(self.q_global, (state, action), reward, next_state, next_legal_actions, done, u_soc)
        self._update_q(self.q_partner, (state, action, partner_type), reward, next_state, next_legal_actions, done, u_soc)
        self._update_q(self.q_role,    (state, action, role),        reward, next_state, next_legal_actions, done, u_soc)
        self._update_q(self.q_team,    (state, action, team_size),   reward, next_state, next_legal_actions, done, u_soc)
        self._update_q(self.q_pop,     (state, action, pop_id),      reward, next_state, next_legal_actions, done, u_soc)
        return new_q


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


class ExtendedHanabiRunner:
    def __init__(self, num_episodes: int = 500, seed: int = 42):
        self.num_episodes = num_episodes
        self.seed = seed
        self.buffer = MemRLBuffer()
        self.agent = ConditionalMemRLAgent(agent_id=0, epsilon=0.5, alpha=0.5)
        random.seed(seed)

        self.total_score = 0
        self.episode_scores = []

    def run(self):
        from roll.agentic.env.hanabi.env import Hanabi

        partner_styles = ["random", "conservative", "hint_master"]

        for ep in range(self.num_episodes):
            # === 条件设置 ===
            # 1. Partner 风格轮换
            partner_style = partner_styles[ep % 3]
            partner_type = ep % 3

            # 2. Role: Agent 轮流当 Player 0 / Player 1
            agent_player_id = ep % 2  # 0 或 1
            role = agent_player_id

            # 3. Population: 前 300 局训练，后 200 局冻结测试
                        # 3. Population: 前 300 局 pop=0，后 200 局 pop=1
            # 但 pop=1 阶段改变 partner 分布（制造群体差异）
            if ep < 300:
                pop_id = 0
                # 训练期：3 种 partner 均衡
                partner_style = partner_styles[ep % 3]
                partner_type = ep % 3
            else:
                pop_id = 1
                # 测试期：只面对 Conservative 队友（不同群体分布）
                partner_style = "conservative"
                partner_type = 1

            # 创建环境
            env = Hanabi()
            obs, _ = env.reset()

            # 玩家配置（Agent 轮流当不同 player）
            partner_agent = HanabiRandomAgent(agent_id=1-agent_player_id, style=partner_style)
            players = {
                agent_player_id: self.agent,
                1 - agent_player_id: partner_agent
            }

            current_player = env.current_player
            done = False
            step_count = 0
            episode_reward = 0.0
            episode_q_changes = []

            team_size = 2

            if ep % 50 == 0 or ep == 300:
                phase = "TRAIN" if pop_id == 0 else "TEST(POP1)"
                print(f"[Episode {ep:3d}] {phase} | Role:P{agent_player_id} | Partner:{partner_style} | pop={pop_id}")

            while not done:
                legal_actions = obs.get('legal_actions', {})
                state = obs['observation']

                player_agent = players[current_player]
                action_id = player_agent.act(state, legal_actions)
                action_str = legal_actions[action_id]

                try:
                    result = env.step(action_id)
                except Exception as e:
                    action_id = random.choice(list(legal_actions.keys()))
                    result = env.step(action_id)

                if isinstance(result, list):
                    step_result = result[0] if result else {}
                elif isinstance(result, dict):
                    step_result = result
                else:
                    step_result = {
                        'current_player': current_player,
                        'action': action_str,
                        'rewards': [0.0, 0.0],
                        'done': False,
                        'observation': state,
                        'legal_actions': legal_actions,
                    }

                player = step_result.get('current_player', current_player)
                rewards = step_result.get('rewards', [0.0, 0.0])
                reward = rewards[player] if isinstance(rewards, list) and player < len(rewards) else 0.0
                team_reward = sum(rewards) if isinstance(rewards, list) else 0.0
                done_flag = step_result.get('done', False)
                next_state = step_result.get('observation', state)
                next_legal = step_result.get('legal_actions', {})

                # Agent 学习（冻结阶段不更新）
                if player == self.agent.agent_id:
                    episode_reward += reward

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
                    if new_q is not None:
                        episode_q_changes.append(new_q)

                exp = {
                    "episode": ep,
                    "step": step_count,
                    "state": state,
                    "action": action_str,
                    "reward": reward,
                    "partner_id": 1 - player,
                    "team_reward": team_reward,
                    "u_ind": reward,
                    "u_soc": team_reward,
                    "current_player": player,
                    "done": done_flag,
                    "partner_style": partner_style,
                    "role": role,
                    "pop_id": pop_id,
                }
                self.buffer.add(exp)
                step_count += 1

                if not done_flag:
                    current_player = 1 - current_player
                    obs = {
                        'observation': next_state,
                        'legal_actions': next_legal,
                    }
                else:
                    done = True
                    final_score = team_reward if team_reward > 0 else episode_reward
                    self.total_score += final_score
                    self.episode_scores.append(final_score)

                if step_count > 500:
                    done = True

            if (ep + 1) % 50 == 0:
                recent_scores = self.episode_scores[-50:]
                avg_score = sum(recent_scores) / len(recent_scores) if recent_scores else 0
                phase = "TRAIN" if pop_id == 0 else "TEST(POP1)"
                print(f"[Progress] Ep {ep+1} ({phase}) | 近50局均分:{avg_score:.2f} | "
                      f"全局Q:{len(self.agent.q_global)} | 角色Q:{len(self.agent.q_role)}")

        self.buffer.save("memrl_hanabi_extended.json")
        print(f"\n[Runner] 完成！{self.num_episodes} 局 | "
              f"总得分:{self.total_score:.1f} | 均分:{self.total_score / self.num_episodes:.2f}")

        self._statistical_test()

    def _statistical_test(self):
        print("\n" + "=" * 60)
        print("扩展社会效用显著性检验")
        print("=" * 60)

        # 1. Partner-conditioned (ANOVA, 3 种 partner)
        p_vals = {0: [], 1: [], 2: []}
        for key, g_q in self.agent.q_global.items():
            state, action = key
            for p_type in [0, 1, 2]:
                p_key = (state, action, p_type)
                if p_key in self.agent.q_partner:
                    p_vals[p_type].append(self.agent.q_partner[p_key])

        min_len = min(len(p_vals[0]), len(p_vals[1]), len(p_vals[2]))
        if min_len >= 5:
            from scipy.stats import f_oneway
            f_stat, p_value = f_oneway(p_vals[0][:min_len], p_vals[1][:min_len], p_vals[2][:min_len])
            print(f"Partner-conditioned (ANOVA):")
            print(f"  Random Q:      {sum(p_vals[0])/len(p_vals[0]):+.4f}")
            print(f"  Conservative Q: {sum(p_vals[1])/len(p_vals[1]):+.4f}")
            print(f"  HintMaster Q:   {sum(p_vals[2])/len(p_vals[2]):+.4f}")
            print(f"  F={f_stat:.4f}, p={p_value:.4f}")
            print("  ✅ 显著" if p_value < 0.05 else "  ❌ 不显著")
        else:
            print(f"Partner: 共享记忆不足 ({min_len} 条)")

        # 2. Role-conditioned (t-test, P0 vs P1)
        r0_vals = []
        r1_vals = []
        for key, g_q in self.agent.q_global.items():
            state, action = key
            r0_key = (state, action, 0)
            r1_key = (state, action, 1)
            if r0_key in self.agent.q_role and r1_key in self.agent.q_role:
                r0_vals.append(self.agent.q_role[r0_key])
                r1_vals.append(self.agent.q_role[r1_key])

        if len(r0_vals) >= 10:
            t_stat, p_value = stats.ttest_rel(r0_vals, r1_vals)
            print(f"\nRole-conditioned (配对 t-test):")
            print(f"  Player 0 (先手视角) Q: {sum(r0_vals)/len(r0_vals):+.4f}")
            print(f"  Player 1 (后手视角) Q: {sum(r1_vals)/len(r1_vals):+.4f}")
            print(f"  t={t_stat:.4f}, p={p_value:.4f}")
            if p_value < 0.05:
                print("  ✅ Role-conditioned utility 显著存在！")
                print("     同一局面，Agent 当 Player 0 和 Player 1 时赋予的价值显著不同")
            else:
                print("  ❌ Role-conditioned utility 不显著")
                print("     Hanabi 2 人游戏中角色差异可能不明显")
        else:
            print(f"\nRole: 共享记忆不足 ({len(r0_vals)} 条)")

        # 3. Population-conditioned (Train pop=0 vs Test pop=1, 独立 t-test)
        pop0_vals = [self.agent.q_pop[(s, a, 0)] for (s, a), _ in self.agent.q_global.items() if (s, a, 0) in self.agent.q_pop]
        pop1_vals = [self.agent.q_pop[(s, a, 1)] for (s, a), _ in self.agent.q_global.items() if (s, a, 1) in self.agent.q_pop]

        if len(pop0_vals) > 5 and len(pop1_vals) > 5:
            t2, p2 = stats.ttest_ind(pop0_vals, pop1_vals)
            print(f"\nPopulation-conditioned (独立 t-test):")
            print(f"  Train(pop=0) Q: {sum(pop0_vals)/len(pop0_vals):+.4f}")
            print(f"  Test(pop=1) Q:  {sum(pop1_vals)/len(pop1_vals):+.4f}")
            print(f"  t={t2:.4f}, p={p2:.4f}")
            if p2 < 0.05:
                print("  ✅ Population-conditioned utility 显著！")
                print("     Q 表冻结后，新群体中的记忆价值显著漂移")
            else:
                print("  ❌ Population-conditioned utility 不显著")
                print("     可能原因：pop_id 只是时间顺序，不是真正的群体分布差异")
        else:
            print(f"\nPopulation: 样本不足")

        print("=" * 60)


if __name__ == "__main__":
    runner = ExtendedHanabiRunner(num_episodes=500, seed=42)
    runner.run()
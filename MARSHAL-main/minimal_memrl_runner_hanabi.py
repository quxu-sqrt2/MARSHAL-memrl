#!/usr/bin/env python3
"""
minimal_memrl_runner_hanabi.py
Hanabi 版 memRL runner：
- 无内置对手（built_in_opponent='none'），自己实现多玩家 Agent
- 支持换 partner 风格（随机 / 保守 / 提示狂）
- 验证 partner-conditioned / role-conditioned / team-conditioned 社会效用
"""

import json
import random
from collections import defaultdict
from scipy import stats


class HanabiRandomAgent:
    """随机策略 Hanabi Agent"""
    def __init__(self, agent_id: int, style: str = "random"):
        self.agent_id = agent_id
        self.style = style  # random / conservative / hint_master

    def act(self, state: str, legal_actions: dict) -> int:
        if not legal_actions:
            raise ValueError(f"Agent {self.agent_id} 没有合法动作")

        action_ids = list(legal_actions.keys())
        action_desc = {k: legal_actions[k] for k in action_ids}

        if self.style == "random":
            return random.choice(action_ids)

        elif self.style == "conservative":
            # 保守型：优先 Play 安全的牌（编号小的），避免 Discard
            play_actions = [a for a in action_ids if "Play" in action_desc[a]]
            if play_actions:
                return random.choice(play_actions)
            return random.choice(action_ids)

        elif self.style == "hint_master":
            # 提示狂：优先 Reveal 信息，其次 Play
            reveal_actions = [a for a in action_ids if "Reveal" in action_desc[a]]
            if reveal_actions:
                return random.choice(reveal_actions)
            play_actions = [a for a in action_ids if "Play" in action_desc[a]]
            if play_actions:
                return random.choice(play_actions)
            return random.choice(action_ids)

        return random.choice(action_ids)


class ConditionalMemRLAgent:
    """条件化 memRL Agent：维护 5 张 Q 表"""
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

    def update_epsilon(self, episode: int, total: int):
        self.epsilon = max(0.05, self.epsilon_start * (1 - episode / total))

    def choose_action(self, state: str, legal_actions: dict) -> int:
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
        new_q = self._update_q(self.q_global, (state, action), reward, next_state, next_legal_actions, done, u_soc)
        self._update_q(self.q_partner, (state, action, partner_type), reward, next_state, next_legal_actions, done, u_soc)
        self._update_q(self.q_role,    (state, action, role),        reward, next_state, next_legal_actions, done, u_soc)
        self._update_q(self.q_team,    (state, action, team_size),   reward, next_state, next_legal_actions, done, u_soc)
        self._update_q(self.q_pop,     (state, action, pop_id),      reward, next_state, next_legal_actions, done, u_soc)
        return new_q
    def act(self, state: str, legal_actions: dict) -> int:
        """统一接口，供 runner 调用"""
        return self.choose_action(state, legal_actions)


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


class HanabiMemRLRunner:
    def __init__(self, num_episodes: int = 200, seed: int = 42):
        self.num_episodes = num_episodes
        self.seed = seed
        self.buffer = MemRLBuffer()
        self.agent = ConditionalMemRLAgent(agent_id=0, epsilon=0.5, alpha=0.5)
        random.seed(seed)

        # 统计
        self.total_score = 0
        self.episode_scores = []

    def run(self):
        from roll.agentic.env.hanabi.env import Hanabi

        # === 定义 3 种 partner 风格，循环切换 ===
        partner_styles = ["random", "conservative", "hint_master"]

        for ep in range(self.num_episodes):
            # 轮换 partner 风格（制造社会条件差异）
            partner_style = partner_styles[ep % 3]
            partner_type = ep % 3  # 0=random, 1=conservative, 2=hint_master

            # 创建环境（2 人简化 Hanabi）
            env = Hanabi()
            obs, _ = env.reset()

            # 创建外置玩家 Agent（因为 built_in_opponent='none'）
            players = {
                0: self.agent,  # memRL Agent
                1: HanabiRandomAgent(agent_id=1, style=partner_style)
            }

            current_player = env.current_player
            done = False
            step_count = 0
            episode_reward = 0.0
            episode_q_changes = []

            # 条件参数
            role = 0  # Agent 固定为 Player 0
            team_size = 2
            pop_id = 0 if ep < 100 else 1

            print(f"\n[Episode {ep + 1}/{self.num_episodes}] Partner: {partner_style} | pop={pop_id}")

            while not done:
                legal_actions = obs.get('legal_actions', {})
                state = obs['observation']

                # 当前玩家选动作
                player_agent = players[current_player]
                action_id = player_agent.act(state, legal_actions)
                action_str = legal_actions[action_id]

                # 执行动作（Hanabi step 只推进当前玩家，返回单步结果）
                try:
                    result = env.step(action_id)
                except Exception as e:
                    print(f"  Step {step_count}: 动作 {action_id} 非法，跳过: {e}")
                    # 随机选一个合法动作兜底
                    action_id = random.choice(list(legal_actions.keys()))
                    result = env.step(action_id)

                # 解析 result（可能是 dict 或 list）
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

                # 提取字段（兼容不同格式）
                player = step_result.get('current_player', current_player)
                reward = step_result.get('rewards', [0.0, 0.0])[player] if isinstance(step_result.get('rewards'), list) else 0.0
                team_reward = sum(step_result.get('rewards', [0.0, 0.0])) if isinstance(step_result.get('rewards'), list) else 0.0
                done_flag = step_result.get('done', False)
                next_state = step_result.get('observation', state)
                next_legal = step_result.get('legal_actions', {})

                # memRL Agent 学习（只有 Player 0 学）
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

                # 存入经验池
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
                    "pop_id": pop_id,
                }
                self.buffer.add(exp)
                step_count += 1

                # 切换玩家（Hanabi 是回合制）
                if not done_flag:
                    current_player = 1 - current_player  # 2 人轮流
                    obs = {
                        'observation': next_state,
                        'legal_actions': next_legal,
                    }
                else:
                    done = True
                    # 终局得分
                    final_score = team_reward if team_reward > 0 else episode_reward
                    self.total_score += final_score
                    self.episode_scores.append(final_score)
                    print(f"  [结束] 步数:{step_count} 得分:{final_score:.1f} 累计:{self.total_score:.1f}")

                # 安全兜底
                if step_count > 500:
                    done = True
                    print(f"  [强制结束] 超过 500 步")

            # 每 20 局打印进度
            if (ep + 1) % 20 == 0:
                recent_scores = self.episode_scores[-20:]
                avg_score = sum(recent_scores) / len(recent_scores) if recent_scores else 0
                print(f"\n[Progress] Episode {ep + 1} | "
                      f"近20局均分:{avg_score:.2f} | "
                      f"总均分:{self.total_score / (ep + 1):.2f} | "
                      f"全局Q:{len(self.agent.q_global)} | "
                      f"PartnerQ:{len(self.agent.q_partner)}")

        # 保存经验
        self.buffer.save("memrl_hanabi_experiences.json")
        print(f"\n[Runner] 完成！{self.num_episodes} 局 | "
              f"总得分:{self.total_score:.1f} | 均分:{self.total_score / self.num_episodes:.2f} | "
              f"经验:{len(self.buffer)} 条")

        # === 统计检验 ===
        self._statistical_test()

    def _statistical_test(self):
        """检验社会效用是否真实存在"""
        print("\n" + "=" * 60)
        print("Hanabi 社会效用显著性检验")
        print("=" * 60)

        # 1. Partner-conditioned：同一个 (state, action) 在不同 partner 下的 Q 值
        shared_partner = []
        partner_0_vals = []
        partner_1_vals = []
        partner_2_vals = []

        for key, g_q in self.agent.q_global.items():
            state, action = key
            for p_type in [0, 1, 2]:
                p_key = (state, action, p_type)
                if p_key in self.agent.q_partner:
                    if p_type == 0:
                        partner_0_vals.append(self.agent.q_partner[p_key])
                    elif p_type == 1:
                        partner_1_vals.append(self.agent.q_partner[p_key])
                    else:
                        partner_2_vals.append(self.agent.q_partner[p_key])

        # 找三个 partner 都见过的记忆
        min_len = min(len(partner_0_vals), len(partner_1_vals), len(partner_2_vals))
        if min_len >= 5:
            # ANOVA 检验三个 partner 的 Q 值是否有显著差异
            from scipy.stats import f_oneway
            f_stat, p_value = f_oneway(partner_0_vals[:min_len], partner_1_vals[:min_len], partner_2_vals[:min_len])
            print(f"Partner-conditioned (ANOVA):")
            print(f"  Random Q 均值: {sum(partner_0_vals)/len(partner_0_vals):+.4f}")
            print(f"  Conservative Q 均值: {sum(partner_1_vals)/len(partner_1_vals):+.4f}")
            print(f"  HintMaster Q 均值: {sum(partner_2_vals)/len(partner_2_vals):+.4f}")
            print(f"  F-statistic: {f_stat:.4f}")
            print(f"  p-value: {p_value:.4f}")
            if p_value < 0.05:
                print("  ✅ Partner-conditioned utility 显著存在！")
            else:
                print("  ❌ Partner-conditioned utility 不显著")
        else:
            print(f"Partner-conditioned: 共享记忆不足 ({min_len} 条)，跳过检验")

        # 2. Population-conditioned
        pop0_qs = [self.agent.q_pop[(s, a, 0)] for (s, a), _ in self.agent.q_global.items() if (s, a, 0) in self.agent.q_pop]
        pop1_qs = [self.agent.q_pop[(s, a, 1)] for (s, a), _ in self.agent.q_global.items() if (s, a, 1) in self.agent.q_pop]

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
    runner = HanabiMemRLRunner(num_episodes=1000, seed=42)
    runner.run()
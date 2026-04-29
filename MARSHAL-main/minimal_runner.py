#!/usr/bin/env python3
"""
minimal_runner.py
适配 MARSHAL TicTacToe 实际 API：
- reset() 返回 (obs_dict, [])
- step(action_id) 返回 [step1, step2, ...]
- current_player 是只读 property，用本地变量维护
"""

import json
import random


class MemRLBuffer:
    def __init__(self):
        self.experiences = []

    def add(self, exp):
        self.experiences.append(exp)

    def save(self, filepath):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.experiences, f, ensure_ascii=False, indent=2)
        print(f"[Buffer] 已保存 {len(self.experiences)} 条经验到 {filepath}")
    def __len__(self):          # ← 加这一行
        return len(self.experiences)

class MinimalRunner:
    def __init__(self, num_episodes=10, seed=42):
        self.num_episodes = num_episodes
        self.seed = seed
        self.buffer = MemRLBuffer()
        random.seed(seed)

    def run(self):
        from roll.agentic.env.tictactoe.env import TicTacToe

        for ep in range(self.num_episodes):
            env = TicTacToe()
            obs, _ = env.reset()

            # 从环境读取初始玩家（只读一次，之后本地维护）
            current_player = env.current_player

            done = False
            step_count = 0
            episode_rewards = {0: 0.0, 1: 0.0}

            print(f"\n[Episode {ep + 1}/{self.num_episodes}] 开始")
            print(f"初始棋盘:\n{obs['observation']}")

            while not done:
                legal_actions = obs.get('legal_actions', {})

                if not legal_actions:
                    print(f"[Episode {ep + 1}] 无合法动作，结束")
                    break

                action_id = random.choice(list(legal_actions.keys()))
                action_str = legal_actions[action_id]
                print(f"  Step {step_count}: Player {current_player} 选择 {action_str}")

                # 执行（环境自动处理内置对手）
                results = env.step(action_id)

                # 处理每一步结果（通常 2 步：当前玩家 + 内置对手）
                for result in results:
                    player = result['current_player']
                    reward = result['rewards'][player]
                    episode_rewards[player] += reward

                    exp = {
                        "episode": ep,
                        "step": step_count,
                        "state": result['observation'],
                        "action": result['action'],
                        "reward": reward,
                        "partner_id": 1 - player,
                        "team_reward": sum(result['rewards']),
                        "u_ind": reward,
                        "u_soc": sum(result['rewards']),
                        "current_player": player,
                        "done": result['done'],
                    }
                    self.buffer.add(exp)
                    step_count += 1

                    if result['done']:
                        done = True
                        print(f"[Episode {ep + 1}] 结束 | 总步数: {step_count} | 奖励: {episode_rewards}")
                        break

                # 准备下一轮：用最后一步的 next_player 和 observation
                if not done and results:
                    last = results[-1]
                    obs = {
                        'observation': last['observation'],
                        'legal_actions': last.get('legal_actions', {}),
                    }
                    current_player = last.get('next_player', 0)

                # 安全兜底
                if step_count > 1000:
                    print(f"[Episode {ep + 1}] 强制结束")
                    done = True

        self.buffer.save("memrl_experiences.json")
        print(f"\n[Runner] 完成！共 {self.num_episodes} 局，采集 {len(self.buffer)} 条经验。")


if __name__ == "__main__":
    runner = MinimalRunner(num_episodes=10, seed=42)
    runner.run()
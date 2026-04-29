#!/usr/bin/env python3
"""
debug_env.py
打印 TicTacToe 环境的所有 API，精确定位问题。
"""

from roll.agentic.env.tictactoe.env import TicTacToe

env = TicTacToe()

print("=== 1. 环境所有属性和方法 ===")
print([x for x in dir(env) if not x.startswith('_')])
print()

print("=== 2. reset() 返回值 ===")
obs = env.reset()
print(f"obs type: {type(obs)} | value: {obs}")
print()

print("=== 3. current_player ===")
if hasattr(env, 'current_player'):
    print(f"current_player: {env.current_player}")
if hasattr(env, '_current_player'):
    print(f"_current_player: {env._current_player}")
if hasattr(env, 'player_id'):
    print(f"player_id: {env.player_id}")
print()

print("=== 4. get_all_actions() ===")
actions = env.get_all_actions()
print(f"type: {type(actions)} | value: {actions}")
print()

print("=== 5. step(0) 返回值 ===")
result = env.step(0)
print(f"type: {type(result)} | value: {result}")
print()

print("=== 6. 再次 current_player ===")
if hasattr(env, 'current_player'):
    print(f"current_player: {env.current_player}")
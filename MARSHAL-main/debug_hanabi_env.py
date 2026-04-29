#!/usr/bin/env python3
"""
debug_hanabi_env.py
探明 MARSHAL Hanabi 环境的实际 API，为后续 runner 适配做准备。
"""

from roll.agentic.env.hanabi.env import Hanabi

env = Hanabi()

print("=== 1. 环境所有属性和方法 ===")
print([x for x in dir(env) if not x.startswith('_')])
print()

print("=== 2. reset() 返回值 ===")
try:
    obs = env.reset()
    print(f"type: {type(obs)} | value: {obs}")
except Exception as e:
    print(f"reset() 报错: {e}")
    try:
        obs = env.reset(seed=42)
        print(f"reset(seed=42) type: {type(obs)} | value: {obs}")
    except Exception as e2:
        print(f"reset(seed=42) 也报错: {e2}")
print()

print("=== 3. current_player / num_players ===")
for attr in ['current_player', '_current_player', 'player_id', 'num_players']:
    if hasattr(env, attr):
        print(f"{attr}: {getattr(env, attr)}")
print()

print("=== 4. get_all_actions() ===")
try:
    actions = env.get_all_actions()
    print(f"type: {type(actions)} | value: {actions}")
except AttributeError as e:
    print(f"get_all_actions() 报错: {e}")
    for method_name in ['legal_actions', 'get_legal_actions', 'all_actions', 'action_space']:
        if hasattr(env, method_name):
            try:
                result = getattr(env, method_name)()
                print(f"{method_name}() -> type: {type(result)} | value: {result}")
            except Exception as e2:
                print(f"{method_name}() 报错: {e2}")
print()

print("=== 5. step(0) 返回值 ===")
try:
    result = env.step(0)
    print(f"type: {type(result)} | value: {result}")
except Exception as e:
    print(f"step(0) 报错: {e}")
print()

print("=== 6. 再次 current_player ===")
if hasattr(env, 'current_player'):
    print(f"current_player: {env.current_player}")
print()

print("=== 7. render ===")
if hasattr(env, 'render'):
    try:
        render_result = env.render(mode='text')
        print(f"render(mode='text') -> type: {type(render_result)} | value: {render_result}")
    except Exception as e:
        try:
            render_result = env.render()
            print(f"render() -> type: {type(render_result)} | value: {render_result}")
        except Exception as e2:
            print(f"render 报错: {e2}")
print()

print("=== 8. config / state ===")
if hasattr(env, 'config'):
    print(f"config: {env.config}")
if hasattr(env, 'state'):
    print(f"state type: {type(env.state)} | value: {env.state}")
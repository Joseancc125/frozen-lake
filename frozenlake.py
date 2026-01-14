import gymnasium as gym
import numpy as np
import random

enviroment = gym.make("FrozenLake-v1", render_mode="rgb_array")
enviroment.reset()
enviroment.render()


qtable = np.zeros((16,4))
nb_states = enviroment.observation_space.n
nb_actions = enviroment.action_space.n
qtable = np.zeros((nb_states,nb_actions))

print('Q_Table =')
print(qtable)

random.choice(["LEFT", "DOWN","RIGHT","UP"])
action = enviroment.action_space.sample()

enviroment.step(2)
enviroment.render()

reward = enviroment.step(action)

enviroment.render()
print(f'Reward = {reward}')

import matplotlib.pyplot as plt
plt.rcParams['figure.dpi'] = 300
plt.rcParams.update({'font.size': 17})

qtable = np.zeros((enviroment.observation_space.n, enviroment.action_space.n))

episodes = 1000        # Total number of episodes
alpha = 0.5            # Learning rate
gamma = 0.9            # Discount factor

# List of outcomes to plot
outcomes = []

print('Q-table before training:')
print(qtable)

# Training
for _ in range(episodes):
    state, info = enviroment.reset()
    done = False

    # By default, we consider our outcome to be a failure
    outcomes.append("Failure")

    # Until the agent gets stuck in a hole or reaches the goal, keep training it
    while not done :
        # Choose the action with the highest value in the current state
        if np.max(qtable[state]) > 0:
          action = np.argmax(qtable[state])

        # If there's no best action (only zeros), take a random one
        else:
          action = enviroment.action_space.sample()
             
        # Implement this action and move the agent in the desired direction
        new_state, reward, done, truncated, info = enviroment.step(action)

        # Update Q(s,a)
        qtable[state, action] = qtable[state, action] + \
                                alpha * (reward + gamma * np.max(qtable[new_state]) - qtable[state, action])
        
        # Update our current state
        state = new_state

        # If we have a reward, it means that our outcome is a success
        if reward:
          outcomes[-1] = "Success"

print()
print('Q-table after training:')
print(qtable)

# Plot outcomes
plt.figure(figsize=(12, 5))
plt.xlabel("Run number")
plt.ylabel("Outcome")
ax = plt.gca()
plt.bar(range(len(outcomes)), outcomes, width=1.0)
plt.show()
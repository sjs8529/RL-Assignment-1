import random
import numpy as np
from collections import deque
import gymnasium as gym
from tensorflow.keras.models import Sequential, clone_model
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam

class DDQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=2000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001

        # Main and target networks
        self.model = self._build_model()
        self.target_model = clone_model(self.model)
        self.target_model.set_weights(self.model.get_weights())
        self.update_target_freq = 10  # update every 10 episodes

    def _build_model(self):
        model = Sequential()
        model.add(Input(shape=(self.state_size,)))
        model.add(Dense(24, activation="relu"))
        model.add(Dense(24, activation="relu"))
        model.add(Dense(self.action_size, activation="linear"))
        model.compile(loss="mse", optimizer=Adam(learning_rate=self.learning_rate))
        return model

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        act_values = self.model.predict(state, verbose=0)
        return np.argmax(act_values[0])

    def replay(self, batch_size):
        minibatch = random.sample(self.memory, batch_size)
        for state, action, reward, next_state, done in minibatch:
            target = self.model.predict(state, verbose=0)

            if done:
                target[0][action] = reward
            else:
                # DDQN update: use main net to select action, target net to evaluate
                best_action = np.argmax(self.model.predict(next_state, verbose=0)[0])
                target_val = self.target_model.predict(next_state, verbose=0)[0][best_action]
                target[0][action] = reward + self.gamma * target_val

            self.model.fit(state, target, epochs=1, verbose=0)

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def update_target_network(self):
        self.target_model.set_weights(self.model.get_weights())


if __name__ == "__main__":
    env = gym.make("CartPole-v1")
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    agent = DDQNAgent(state_size, action_size)

    episodes = 200
    batch_size = 16
    max_steps = 200

    with open("training_log_ddqn.txt", "w") as f:
        for e in range(episodes):
            state, _ = env.reset()
            state = np.reshape(state, [1, state_size])
            score = 0

            for time_t in range(max_steps):
                action = agent.act(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                score += reward
                next_state = np.reshape(next_state, [1, state_size])
                agent.remember(state, action, reward, next_state, done)
                state = next_state

                if done:
                    log = f"episode: {e+1}/{episodes}, score: {score}, epsilon: {agent.epsilon:.2f}"
                    print(log)
                    f.write(log + "\n")
                    break

            if done and len(agent.memory) > batch_size:
                agent.replay(batch_size)

            if e % agent.update_target_freq == 0:
                agent.update_target_network()

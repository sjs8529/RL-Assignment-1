import random
import numpy as np
from collections import deque
import gymnasium as gym
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=2000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.model = self._build_model()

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

    # act(self, state)
    # This function decides which action the agent should take in a given state.
    # It follows an epsilon-greedy strategy:
    #   (1)With probability epsilon, the agent chooses a random action (exploration).
    #   (2)Otherwise, the agent uses the neural network to predict Q-values for
    #   all possible actions and selects the action with the highest value (exploitation).
    def act(self, state):
        # Decide whether to explore or exploit
        if np.random.rand() <= self.epsilon:
            # With probability epsilon, pick a random action
            return random.randrange(self.action_size)  
        # Otherwise, use the neural network to estimate Q-values
        act_values = self.model.predict(state, verbose=0) 
        # Select the action with the highest Q-value
        return np.argmax(act_values[0]) 

    # replay(self, batch_size)
    # This function updates the agent's neural network using experience replay.
    # It samples a random minibatch of past experiences from memory and 
    # applies the Bellman equation to update Q-values:
    #   Q(s, a) ← reward + gamma * max(Q(s’, a’))   (if not done)
    #   Q(s, a) ← reward                            (if done)
    # The updated Q-values are then used to train the network so that predictions
    # move closer to the true expected returns. After training, epsilon is decayed
    # gradually to reduce exploration over time and favor exploitation.

    def replay(self, batch_size):
        # Sample a random batch of experiences from memory
        minibatch = random.sample(self.memory, batch_size)
        # Loop over each experience in the batch
        for state, action, reward, next_state, done in minibatch:
            # Initialize the target Q-value with the immediate reward
            target = reward
            if not done:
                # If the episode has not ended, add future reward
                # Use the current network to estimate the best future Q-value
                target = reward + self.gamma * np.amax(self.model.predict(next_state, verbose=0)[0])
            # Get the current Q-value predictions for this state
            target_f = self.model.predict(state, verbose=0) 
            # Update the Q-value for the action taken with the new target
            target_f[0][action] = target
            # Train the network to fit the updated target Q-values
            self.model.fit(state, target_f, epochs=1, verbose=0)

        # Gradually reduce epsilon (exploration rate) after each training iteration
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


if __name__ == "__main__":
    env = gym.make("CartPole-v1")
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    agent = DQNAgent(state_size, action_size)

    episodes = 200        # shorter run
    batch_size = 16
    max_steps = 200

    with open("training_log_base.txt", "w") as f:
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

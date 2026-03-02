"""
Actor and Critic network definitions for the PPO agent.

The actor takes a state vector and an action mask as input and outputs a
masked probability distribution over the 200 possible actions.  The critic
takes only the state vector and outputs a scalar value estimate.
"""

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Input, Dense, Lambda
import tensorflow.keras.backend as K


def build_actor_network(state_size: int, action_size: int, hidden_units: int = 256) -> Model:
    """Build the stochastic Actor network with action masking.

    The raw logits are masked (invalid actions receive -1e9) before the
    softmax so that the resulting probability distribution is always
    supported only on legal moves.
    """
    state_input = Input(shape=(state_size,), name="state")
    mask_input  = Input(shape=(action_size,), name="action_mask")

    x = Dense(hidden_units, activation="relu")(state_input)
    x = Dense(hidden_units, activation="relu")(x)
    logits = Dense(action_size, activation="linear", name="logits")(x)

    # Mask illegal actions by adding a large negative number to their logits
    masked_logits = Lambda(
        lambda inputs: inputs[0] + (1.0 - inputs[1]) * (-1e9),
        name="masked_logits"
    )([logits, mask_input])

    probs = tf.keras.layers.Softmax(name="action_probs")(masked_logits)

    return Model(inputs=[state_input, mask_input], outputs=probs, name="actor")


def build_critic_network(state_size: int, hidden_units: int = 256) -> Model:
    """Build the Critic (value) network.

    Returns a scalar state-value estimate V(s).
    """
    state_input = Input(shape=(state_size,), name="state")

    x = Dense(hidden_units, activation="relu")(state_input)
    x = Dense(hidden_units, activation="relu")(x)
    value = Dense(1, activation="linear", name="value")(x)

    return Model(inputs=state_input, outputs=value, name="critic")

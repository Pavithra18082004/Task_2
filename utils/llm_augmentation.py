"""
Generative AI Augmentation utility — Variant 6.

This module queries an OpenAI-compatible LLM to obtain a soft prior over
legal actions given the current game state.  The prior is then blended with
the PPO actor's probability distribution before sampling, biasing the agent
towards moves that the language model considers strategically sound.

Design rationale
----------------
Large language models have been pre-trained on vast corpora that include
card-game strategy text.  Rather than replacing the RL policy, the LLM is
used as a *knowledge prior* that regularises exploration — a form of
knowledge-augmented RL analogous to the approach explored in [1].

[1] Carta et al. (2023). "Grounding Large Language Models in Interactive
    Environments with Online Reinforcement Learning." ICML 2023.
"""

import os
import json
import numpy as np

try:
    from openai import OpenAI
    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_llm_action_prior(
    state: np.ndarray,
    action_mask: np.ndarray,
    all_actions: list,
    api_key: str,
    model: str = "gpt-4.1-mini",
    blend_alpha: float = 0.3,
) -> np.ndarray:
    """Return a blended probability vector combining LLM prior with uniform.

    Parameters
    ----------
    state        : normalised state vector (length 28)
    action_mask  : binary mask of legal actions (length 200)
    all_actions  : list mapping index → action string
    api_key      : OpenAI API key
    model        : model identifier
    blend_alpha  : weight given to the LLM prior (0 = ignore LLM, 1 = use LLM only)

    Returns
    -------
    prior : np.ndarray of shape (200,) summing to 1 over legal actions.
    """
    legal_indices = np.where(action_mask == 1)[0].tolist()
    n_legal = len(legal_indices)
    uniform = np.zeros(len(action_mask), dtype=np.float32)
    uniform[legal_indices] = 1.0 / n_legal  # fallback: uniform over legal moves

    if not _OPENAI_AVAILABLE or not api_key or api_key == "YOUR_OPENAI_API_KEY":
        return uniform

    legal_action_strings = [all_actions[i] for i in legal_indices]
    hand_raw  = (state[:17] * 13).astype(int).tolist()
    board_raw = (state[17:] * 13).astype(int).tolist()

    system_msg = (
        "You are an expert Chef's Hat card-game strategist. "
        "Chef's Hat is a trick-taking game where players try to empty their hand. "
        "Lower-ranked cards beat higher-ranked ones. "
        "Respond ONLY with a JSON object mapping each legal action string to a "
        "relative preference score (float, higher = better). "
        "Do not include any explanation."
    )
    user_msg = (
        f"Hand (card values, 0=empty slot): {hand_raw}\n"
        f"Board (current trick): {board_raw}\n"
        f"Legal actions: {legal_action_strings}\n"
        "Provide preference scores."
    )

    try:
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user",   "content": user_msg},
            ],
            max_tokens=256,
            temperature=0.2,
        )
        raw = response.choices[0].message.content.strip()
        scores_dict = json.loads(raw)

        llm_prior = np.zeros(len(action_mask), dtype=np.float32)
        for idx, act in zip(legal_indices, legal_action_strings):
            llm_prior[idx] = float(scores_dict.get(act, 1.0))

        # Normalise to a probability distribution
        total = llm_prior.sum()
        if total > 0:
            llm_prior /= total
        else:
            return uniform

        # Blend: alpha * LLM + (1-alpha) * uniform
        blended = blend_alpha * llm_prior + (1.0 - blend_alpha) * uniform
        blended /= blended.sum()
        return blended

    except Exception as exc:
        # Graceful degradation: if the LLM call fails for any reason,
        # fall back to a uniform prior over legal moves.
        print(f"[LLM Augmentation] API call failed ({exc}); using uniform prior.")
        return uniform
